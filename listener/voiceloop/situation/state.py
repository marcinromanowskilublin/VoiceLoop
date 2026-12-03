"""SituationState V1 — ledger zdarzeń i redukcja read-only.

Planer nie czyta tego stanu jako źródła akcji.
LLM nie zapisuje stanu. StateProposal idzie przez lokalną politykę
i reducer; aktor zapisu pozostaje local_code.
Bez ścieżki ledger jest procesowy. Ze ścieżką ten sam append-only zapis
ląduje w SQLite (`situation_events`, `situation_claim_events`). To nie jest
mutowalna tabela faktów i nie jest wpięte w routing.
"""

from __future__ import annotations

import hashlib
import threading
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from voiceloop.models import utc_now
from voiceloop.situation.claims import (
    ClaimCandidate,
    ClaimRevisionEvent,
    ClaimStatus,
    RevisionOutcome,
    TemporalClaimV1,
    assess_claim,
    claim_idempotency_key,
    fold_claim_events,
    revision_event_from_decision,
)
from voiceloop.situation.evidence import EvidenceItemV1, EvidenceTrustClass
from voiceloop.situation.verification import evidence_is_current, require_aware, to_utc_iso

_FACT_TRUST = {
    EvidenceTrustClass.AUTHORITATIVE,
    EvidenceTrustClass.USER_ASSERTED,
    EvidenceTrustClass.OBSERVED,
}


class SituationKind(StrEnum):
    FACT = "fact"
    HYPOTHESIS = "hypothesis"
    REQUEST = "request"
    COMMITMENT = "commitment"
    INTENTION = "intention"
    DECISION = "decision"


class SituationActor(StrEnum):
    LOCAL_CODE = "local_code"


class SituationEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=120)
    occurred_at: datetime
    kind: SituationKind
    summary: str = Field(min_length=1, max_length=1000)
    evidence: EvidenceItemV1
    actor: SituationActor = SituationActor.LOCAL_CODE

    @field_validator("occurred_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _kind_requires_provenance(self) -> SituationEvent:
        if self.actor is not SituationActor.LOCAL_CODE:
            raise ValueError("only local_code may append situation events")
        if self.kind is SituationKind.FACT and self.evidence.trust_class not in _FACT_TRUST:
            raise ValueError("FACT requires authoritative, user_asserted, or observed evidence")
        if (
            self.kind is SituationKind.COMMITMENT
            and self.evidence.trust_class is EvidenceTrustClass.UNTRUSTED_EXTERNAL
        ):
            raise ValueError("untrusted evidence cannot become COMMITMENT")
        return self


class SituationItemV1(BaseModel):
    item_id: str
    kind: SituationKind
    summary: str
    evidence_id: str
    created_at: datetime


class SituationStateV1(BaseModel):
    schema_version: Literal[1] = 1
    generated_at: datetime
    items: tuple[SituationItemV1, ...] = ()
    event_count: int = 0


def reduce_events(events: tuple[SituationEvent, ...] | list[SituationEvent]) -> SituationStateV1:
    """Czysta redukcja: jedno zdarzenie → jeden item. Bez UPDATE fact."""

    items = tuple(
        SituationItemV1(
            item_id=event.event_id,
            kind=event.kind,
            summary=event.summary,
            evidence_id=event.evidence.evidence_id,
            created_at=event.occurred_at,
        )
        for event in events
    )
    return SituationStateV1(
        generated_at=utc_now(),
        items=items,
        event_count=len(items),
    )


def situation_action_ids(state: SituationStateV1) -> list[str]:
    """Stan nie jest planem. Zero action_id."""

    del state
    return []


def event_idempotency_key(event: SituationEvent) -> str:
    """Ten sam zapis, włącznie z czasem zdarzenia, nie tworzy drugiego wiersza.

    Inny `occurred_at` zostaje osobnym zdarzeniem. Powtórka nie jest „nowszą prawdą”.
    """

    evidence = event.evidence
    raw = "\n".join(
        [
            event.kind.value,
            event.summary,
            to_utc_iso(event.occurred_at),
            evidence.source_type.value,
            evidence.source_id,
            evidence.content_hash,
            evidence.trust_class.value,
            evidence.scope,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SituationStore:
    """Append-only ledger. Brak CRUD UPDATE. Brak zapisu z aktorem llm."""

    def __init__(self, path: str | Path | None = None) -> None:
        from voiceloop.situation.persistence import MemoryLedger, SqliteLedger

        self._lock = threading.Lock()
        if path is None:
            self._ledger = MemoryLedger()
        else:
            self._ledger = SqliteLedger(Path(path))

    @property
    def path(self) -> Path | None:
        return getattr(self._ledger, "path", None)

    def append_event(self, event: SituationEvent) -> SituationEvent:
        if event.actor is not SituationActor.LOCAL_CODE:
            raise ValueError("LLM cannot write SituationState")
        key = event_idempotency_key(event)
        with self._lock:
            stored, _created = self._ledger.append_event(event, key)
            return stored

    def snapshot(self, *, now: datetime | None = None) -> SituationStateV1:
        moment = now or utc_now()
        require_aware(moment)
        with self._lock:
            active = [
                event
                for event in self._ledger.events()
                if evidence_is_current(event.evidence, moment)
            ]
        return reduce_events(active)

    @property
    def events(self) -> tuple[SituationEvent, ...]:
        with self._lock:
            return self._ledger.events()

    def prune_expired(self, *, now: datetime) -> int:
        require_aware(now)
        with self._lock:
            return self._ledger.prune_expired(now)

    def claim_events(self) -> tuple[ClaimRevisionEvent, ...]:
        with self._lock:
            return self._ledger.claim_events()

    def claims(self, *, now: datetime | None = None) -> tuple[TemporalClaimV1, ...]:
        moment = now or utc_now()
        require_aware(moment)
        with self._lock:
            return fold_claim_events(self._ledger.claim_events(), now=moment)

    def active_claims(self, *, now: datetime | None = None) -> tuple[TemporalClaimV1, ...]:
        moment = now or utc_now()
        return tuple(
            claim for claim in self.claims(now=moment) if claim.status is ClaimStatus.ACTIVE
        )

    def revise_claim(
        self,
        candidate: ClaimCandidate,
        *,
        now: datetime | None = None,
    ) -> RevisionOutcome:
        moment = now or utc_now()
        require_aware(moment)
        with self._lock:
            key = claim_idempotency_key(candidate)
            existing = self._ledger.claim_by_key(key)
            idempotent = existing is not None
            if existing is None:
                decision = assess_claim(
                    candidate,
                    fold_claim_events(self._ledger.claim_events(), now=moment),
                    now=moment,
                )
                existing, _created = self._ledger.append_claim(
                    revision_event_from_decision(
                        candidate,
                        decision,
                        recorded_at=moment,
                    )
                )
            return self._outcome(existing, idempotent=idempotent, now=moment)

    def _outcome(
        self,
        event: ClaimRevisionEvent,
        *,
        idempotent: bool,
        now: datetime,
    ) -> RevisionOutcome:
        folded = fold_claim_events(self._ledger.claim_events(), now=now)
        claim = next((item for item in folded if item.claim_id == event.claim_id), None)
        return RevisionOutcome(
            verdict=event.verdict,
            reason=event.reason,
            idempotent=idempotent,
            claim=claim,
            previous_claim_id=event.previous_claim_id,
            confidence=None if claim is None else claim.confidence,
        )
