"""Temporalne twierdzenia i deterministyczna rewizja przekonań.

Czas zdarzenia (`valid_from` / `valid_until`) jest osobny od czasu wiedzy
(`learned_at`) i od czasu zapisu rewizji (`recorded_at`). Historia zostaje.
Nowszy zapis nie wygrywa tylko dlatego, że jest nowszy. Kolejne zgłoszenie
z tego samego źródła wiarygodności nie podnosi pewności.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voiceloop.situation.evidence import (
    EvidenceItemV1,
    EvidenceSourceType,
    EvidenceTrustClass,
)
from voiceloop.situation.verification import (
    EvidencePurpose,
    evidence_is_current,
    normalize_claim_text,
    require_aware,
    to_utc_iso,
    verify_evidence,
)

REASON_NEW = "new information"
REASON_CONFIRM = "confirmed by a distinct source"
REASON_CORRECTION_INTERVAL = "corrected by a later non-overlapping interval"
REASON_CORRECTION_TRUST = "corrected by strictly stronger evidence"
REASON_CONTRADICTION = "contradiction retained; recency does not replace history"
REASON_DUPLICATE = "duplicate source; confidence unchanged"
REASON_STALE = "stale evidence does not replace a later interval"

_TRUST_RANK = {
    EvidenceTrustClass.UNTRUSTED_EXTERNAL: 0,
    EvidenceTrustClass.MODEL_INFERENCE: 1,
    EvidenceTrustClass.DERIVED: 2,
    EvidenceTrustClass.OBSERVED: 3,
    EvidenceTrustClass.USER_ASSERTED: 4,
    EvidenceTrustClass.AUTHORITATIVE: 5,
}
class ClaimStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    CONTRADICTED = "contradicted"


class RevisionVerdict(StrEnum):
    NEW_INFORMATION = "new_information"
    CONFIRMATION = "confirmation"
    CORRECTION = "correction"
    CONTRADICTION = "contradiction"
    DUPLICATE = "duplicate"
    STALE = "stale"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ClaimCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=1000)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    learned_at: datetime
    evidence: EvidenceItemV1

    @field_validator("valid_from", "valid_until", "learned_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return require_aware(value)

    @model_validator(mode="after")
    def _interval(self) -> ClaimCandidate:
        if (
            self.valid_from is not None
            and self.valid_until is not None
            and self.valid_until < self.valid_from
        ):
            raise ValueError("valid_until precedes valid_from")
        if not normalize_claim_text(self.subject) or not normalize_claim_text(self.content):
            raise ValueError("claim subject and content must contain text")
        return self


class ClaimSupport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    source_id: str
    source_key: str
    source_type: EvidenceSourceType
    trust_class: EvidenceTrustClass
    confidence: float = Field(ge=0.0, le=1.0)
    learned_at: datetime
    content_hash: str
    expires_at: datetime | None = None

    @field_validator("learned_at", "expires_at")
    @classmethod
    def _aware_support_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return require_aware(value)


class TemporalClaimV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    claim_id: str
    subject: str
    content: str
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    learned_at: datetime
    evidence_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    previous_claim_id: str | None = None
    status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    supports: tuple[ClaimSupport, ...] = ()
    conflict_ids: tuple[str, ...] = ()

    @field_validator("valid_from", "valid_until", "learned_at")
    @classmethod
    def _aware_claim_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return require_aware(value)


class ClaimRevisionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    idempotency_key: str
    verdict: RevisionVerdict
    reason: str = Field(min_length=1, max_length=300)
    recorded_at: datetime
    claim_id: str
    previous_claim_id: str | None = None
    conflicts_with: tuple[str, ...] = ()
    subject: str
    content: str
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    learned_at: datetime
    evidence: EvidenceItemV1

    @field_validator("recorded_at", "valid_from", "valid_until", "learned_at")
    @classmethod
    def _aware_revision_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return require_aware(value)


class RevisionOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: RevisionVerdict
    reason: str
    idempotent: bool
    claim: TemporalClaimV1 | None = None
    previous_claim_id: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class RevisionDecision:
    verdict: RevisionVerdict
    reason: str
    claim_id: str
    previous_claim_id: str | None
    conflicts_with: tuple[str, ...]
    valid_from: datetime | None
    valid_until: datetime | None


def credibility_key(evidence: EvidenceItemV1) -> str:
    """Jedno źródło wiarygodności.

    Mówca, gdy jest, liczy się raz. Samo `source_id` wypowiedzi nie jest nowym
    źródłem, jeśli mówi ta sama osoba. Bez mówcy zostaje identyfikator źródła.
    """

    speaker = (evidence.speaker or "").strip()
    if speaker:
        return f"speaker:{speaker}"
    return f"source:{evidence.source_type.value}:{evidence.source_id}"


def claim_idempotency_key(candidate: ClaimCandidate) -> str:
    evidence = candidate.evidence
    raw = "\n".join(
        [
            normalize_claim_text(candidate.subject),
            normalize_claim_text(candidate.content),
            _stamp(candidate.valid_from),
            _stamp(candidate.valid_until),
            _stamp(candidate.learned_at),
            evidence.source_type.value,
            evidence.source_id,
            (evidence.speaker or "").strip(),
            evidence.content_hash,
            evidence.trust_class.value,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_claim_id(
    subject: str,
    content: str,
    valid_from: datetime | None,
    valid_until: datetime | None,
) -> str:
    raw = "|".join(
        [
            normalize_claim_text(subject),
            normalize_claim_text(content),
            _stamp(valid_from),
            _stamp(valid_until),
        ]
    )
    return str(uuid5(NAMESPACE_URL, f"voiceloop-claim:v1:{raw}"))


def revision_event_from_decision(
    candidate: ClaimCandidate,
    decision: RevisionDecision,
    *,
    recorded_at: datetime,
) -> ClaimRevisionEvent:
    key = claim_idempotency_key(candidate)
    return ClaimRevisionEvent(
        event_id=str(uuid5(NAMESPACE_URL, f"voiceloop-claim-revision:v1:{key}")),
        idempotency_key=key,
        verdict=decision.verdict,
        reason=decision.reason,
        recorded_at=require_aware(recorded_at),
        claim_id=decision.claim_id,
        previous_claim_id=decision.previous_claim_id,
        conflicts_with=decision.conflicts_with,
        subject=candidate.subject,
        content=candidate.content,
        valid_from=decision.valid_from,
        valid_until=decision.valid_until,
        learned_at=candidate.learned_at,
        evidence=candidate.evidence,
    )


def assess_claim(
    candidate: ClaimCandidate,
    claims: Sequence[TemporalClaimV1],
    *,
    now: datetime,
) -> RevisionDecision:
    moment = require_aware(now)
    verification = verify_evidence(
        candidate.evidence,
        purpose=EvidencePurpose.FACT,
        now=moment,
        subject=candidate.subject,
        claim_content=candidate.content,
    )
    provisional = make_claim_id(
        candidate.subject,
        candidate.content,
        candidate.valid_from,
        candidate.valid_until,
    )
    if not verification.accepted:
        return _decision(
            RevisionVerdict.INSUFFICIENT_EVIDENCE,
            verification.reason,
            claim_id=provisional,
            valid_from=candidate.valid_from,
            valid_until=candidate.valid_until,
        )

    subject = normalize_claim_text(candidate.subject)
    content = normalize_claim_text(candidate.content)
    related = [claim for claim in claims if normalize_claim_text(claim.subject) == subject]
    live = [claim for claim in related if claim.status is not ClaimStatus.SUPERSEDED]
    same = [
        claim
        for claim in live
        if normalize_claim_text(claim.content) == content
        and _overlaps(
            claim.valid_from,
            claim.valid_until,
            candidate.valid_from,
            candidate.valid_until,
        )
    ]
    if same:
        chosen = sorted(same, key=_sort_key)[0]
        source = credibility_key(candidate.evidence)
        if any(support.source_key == source for support in chosen.supports):
            return _decision(
                RevisionVerdict.DUPLICATE,
                REASON_DUPLICATE,
                claim_id=chosen.claim_id,
                previous_claim_id=chosen.previous_claim_id,
                conflicts_with=chosen.conflict_ids,
                valid_from=chosen.valid_from,
                valid_until=chosen.valid_until,
            )
        return _decision(
            RevisionVerdict.CONFIRMATION,
            REASON_CONFIRM,
            claim_id=chosen.claim_id,
            previous_claim_id=chosen.previous_claim_id,
            conflicts_with=chosen.conflict_ids,
            valid_from=chosen.valid_from,
            valid_until=chosen.valid_until,
        )

    if live and all(
        _ends_before(candidate.valid_from, candidate.valid_until, claim.valid_from)
        for claim in live
    ):
        anchor = sorted(live, key=_sort_key)[0]
        return _decision(
            RevisionVerdict.STALE,
            REASON_STALE,
            claim_id=anchor.claim_id,
            previous_claim_id=anchor.previous_claim_id,
            conflicts_with=anchor.conflict_ids,
            valid_from=candidate.valid_from,
            valid_until=candidate.valid_until,
        )

    differing = [claim for claim in live if normalize_claim_text(claim.content) != content]
    if differing:
        overlapping = [
            claim
            for claim in differing
            if _overlaps(
                claim.valid_from,
                claim.valid_until,
                candidate.valid_from,
                candidate.valid_until,
            )
        ]
        if not overlapping and all(
            _starts_after(candidate.valid_from, claim.valid_from, claim.valid_until)
            for claim in differing
        ):
            previous = _latest(differing)
            return _decision(
                RevisionVerdict.CORRECTION,
                REASON_CORRECTION_INTERVAL,
                claim_id=provisional,
                previous_claim_id=previous.claim_id,
                valid_from=candidate.valid_from,
                valid_until=candidate.valid_until,
            )
        if overlapping and all(
            _trust_rank(candidate.evidence.trust_class) > _claim_rank(claim)
            for claim in overlapping
        ):
            previous = _latest(overlapping)
            return _decision(
                RevisionVerdict.CORRECTION,
                REASON_CORRECTION_TRUST,
                claim_id=provisional,
                previous_claim_id=previous.claim_id,
                valid_from=candidate.valid_from,
                valid_until=candidate.valid_until,
            )
        if overlapping:
            ordered = tuple(claim.claim_id for claim in sorted(overlapping, key=_sort_key))
            return _decision(
                RevisionVerdict.CONTRADICTION,
                REASON_CONTRADICTION,
                claim_id=provisional,
                conflicts_with=ordered,
                valid_from=candidate.valid_from,
                valid_until=candidate.valid_until,
            )

    previous = _latest(related) if related else None
    return _decision(
        RevisionVerdict.NEW_INFORMATION,
        REASON_NEW,
        claim_id=provisional,
        previous_claim_id=None if previous is None else previous.claim_id,
        valid_from=candidate.valid_from,
        valid_until=candidate.valid_until,
    )


def fold_claim_events(
    events: Sequence[ClaimRevisionEvent],
    *,
    now: datetime,
) -> tuple[TemporalClaimV1, ...]:
    moment = require_aware(now)
    state: dict[str, TemporalClaimV1] = {}
    for event in events:
        if event.verdict in {
            RevisionVerdict.DUPLICATE,
            RevisionVerdict.STALE,
            RevisionVerdict.INSUFFICIENT_EVIDENCE,
        }:
            continue
        if not evidence_is_current(event.evidence, moment):
            continue
        _apply(state, event)
    published: list[TemporalClaimV1] = []
    for claim in state.values():
        live = tuple(
            support
            for support in claim.supports
            if support.expires_at is None or support.expires_at > moment
        )
        if not live:
            continue
        published.append(_with_supports(claim, live, status=claim.status))
    return tuple(published)


def _apply(state: dict[str, TemporalClaimV1], event: ClaimRevisionEvent) -> None:
    if event.verdict is RevisionVerdict.NEW_INFORMATION:
        _insert_new(state, event, ClaimStatus.ACTIVE)
        return
    if event.verdict is RevisionVerdict.CONFIRMATION:
        _confirm(state, event)
        return
    if event.verdict is RevisionVerdict.CORRECTION:
        replaced = _replaced_by(state, event)
        for claim_id in replaced:
            state[claim_id] = state[claim_id].model_copy(
                update={"status": ClaimStatus.SUPERSEDED}
            )
        if replaced:
            _prune_superseded_conflicts(state)
        _insert_new(state, event, ClaimStatus.ACTIVE)
        return
    if event.verdict is RevisionVerdict.CONTRADICTION:
        _contradict(state, event)


def _replaced_by(
    state: dict[str, TemporalClaimV1],
    event: ClaimRevisionEvent,
) -> list[str]:
    """Korekta zastępuje każde żywe twierdzenie o podmiocie, które unieważnia.

    Zdarzenie zapisuje tylko jednego poprzednika, więc resztę wyznacza replay.
    """

    subject = normalize_claim_text(event.subject)
    content = normalize_claim_text(event.content)
    rank = _trust_rank(event.evidence.trust_class)
    replaced: list[str] = []
    if event.previous_claim_id and event.previous_claim_id in state:
        replaced.append(event.previous_claim_id)
    for claim in state.values():
        if (
            claim.claim_id in replaced
            or claim.status is ClaimStatus.SUPERSEDED
            or normalize_claim_text(claim.subject) != subject
            or normalize_claim_text(claim.content) == content
        ):
            continue
        if _overlaps(claim.valid_from, claim.valid_until, event.valid_from, event.valid_until):
            if _claim_rank(claim) < rank:
                replaced.append(claim.claim_id)
        elif _starts_after(event.valid_from, claim.valid_from, claim.valid_until):
            replaced.append(claim.claim_id)
    return replaced


def _insert_new(
    state: dict[str, TemporalClaimV1],
    event: ClaimRevisionEvent,
    status: ClaimStatus,
) -> None:
    support = _support(event)
    current = state.get(event.claim_id)
    if current is None:
        state[event.claim_id] = _fresh(event, status=status, supports=(support,))
        return
    if current.status is not ClaimStatus.SUPERSEDED:
        merged = _merge_support(current.supports, support)
        if merged is not current.supports:
            state[event.claim_id] = _with_supports(
                current,
                merged,
                status=current.status,
            )
        return
    lineage = (
        event.previous_claim_id
        if event.previous_claim_id not in (None, event.claim_id)
        else current.previous_claim_id
    )
    state[event.claim_id] = _with_supports(
        current.model_copy(
            update={"previous_claim_id": lineage, "conflict_ids": event.conflicts_with}
        ),
        _merge_support(current.supports, support),
        status=status,
    )


def _confirm(state: dict[str, TemporalClaimV1], event: ClaimRevisionEvent) -> None:
    support = _support(event)
    current = state.get(event.claim_id)
    if current is None:
        state[event.claim_id] = _fresh(event, status=ClaimStatus.ACTIVE, supports=(support,))
        return
    if any(item.source_key == support.source_key for item in current.supports):
        return
    state[event.claim_id] = _with_supports(
        current,
        (*current.supports, support),
        status=current.status,
    )


def _is_live(state: dict[str, TemporalClaimV1], claim_id: str) -> bool:
    claim = state.get(claim_id)
    return claim is not None and claim.status is not ClaimStatus.SUPERSEDED


def _prune_superseded_conflicts(state: dict[str, TemporalClaimV1]) -> None:
    for claim_id, claim in list(state.items()):
        if claim.status is ClaimStatus.SUPERSEDED or not claim.conflict_ids:
            continue
        live_conflicts = tuple(
            other_id
            for other_id in claim.conflict_ids
            if other_id != claim_id and _is_live(state, other_id)
        )
        if live_conflicts == claim.conflict_ids:
            continue
        next_status = (
            ClaimStatus.ACTIVE
            if claim.status is ClaimStatus.CONTRADICTED and not live_conflicts
            else claim.status
        )
        state[claim_id] = claim.model_copy(
            update={"status": next_status, "conflict_ids": live_conflicts}
        )


def _contradict(state: dict[str, TemporalClaimV1], event: ClaimRevisionEvent) -> None:
    support = _support(event)
    current = state.get(event.claim_id)
    if current is None:
        current = _fresh(event, status=ClaimStatus.CONTRADICTED, supports=(support,))
    else:
        current = _with_supports(
            current,
            _merge_support(current.supports, support),
            status=current.status,
        )
    live_conflicts = tuple(
        other_id
        for other_id in event.conflicts_with
        if other_id != event.claim_id and _is_live(state, other_id)
    )
    conflicts = tuple(
        dict.fromkeys(
            claim_id
            for claim_id in (*current.conflict_ids, *live_conflicts)
            if claim_id != event.claim_id and _is_live(state, claim_id)
        )
    )
    state[event.claim_id] = current.model_copy(
        update={
            "status": ClaimStatus.CONTRADICTED if conflicts else ClaimStatus.ACTIVE,
            "conflict_ids": conflicts,
        }
    )
    for other_id in live_conflicts:
        other = state[other_id]
        merged = tuple(
            dict.fromkeys(
                claim_id
                for claim_id in (*other.conflict_ids, event.claim_id)
                if claim_id != other_id and _is_live(state, claim_id)
            )
        )
        state[other_id] = other.model_copy(
            update={"status": ClaimStatus.CONTRADICTED, "conflict_ids": merged}
        )


def _fresh(
    event: ClaimRevisionEvent,
    *,
    status: ClaimStatus,
    supports: tuple[ClaimSupport, ...],
) -> TemporalClaimV1:
    claim = TemporalClaimV1(
        claim_id=event.claim_id,
        subject=event.subject,
        content=event.content,
        valid_from=event.valid_from,
        valid_until=event.valid_until,
        learned_at=event.learned_at,
        previous_claim_id=event.previous_claim_id,
        status=status,
        confidence=0.0,
        supports=(),
        conflict_ids=event.conflicts_with,
    )
    return _with_supports(claim, supports, status=status)


def _merge_support(
    supports: tuple[ClaimSupport, ...],
    support: ClaimSupport,
) -> tuple[ClaimSupport, ...]:
    """Źródło liczy się raz; jego mocniejszy dowód zastępuje słabszy."""

    for index, item in enumerate(supports):
        if item.source_key != support.source_key:
            continue
        if _trust_rank(support.trust_class) <= _trust_rank(item.trust_class):
            return supports
        return (*supports[:index], support, *supports[index + 1 :])
    return (*supports, support)


def _support(event: ClaimRevisionEvent) -> ClaimSupport:
    evidence = event.evidence
    return ClaimSupport(
        evidence_id=evidence.evidence_id,
        source_id=evidence.source_id,
        source_key=credibility_key(evidence),
        source_type=evidence.source_type,
        trust_class=evidence.trust_class,
        confidence=evidence.confidence,
        learned_at=event.learned_at,
        content_hash=evidence.content_hash,
        expires_at=evidence.expires_at,
    )


def _with_supports(
    claim: TemporalClaimV1,
    supports: tuple[ClaimSupport, ...],
    *,
    status: ClaimStatus,
) -> TemporalClaimV1:
    learned = min(support.learned_at for support in supports)
    return claim.model_copy(
        update={
            "status": status,
            "supports": supports,
            "learned_at": learned,
            "confidence": _confidence(supports),
            "evidence_ids": tuple(support.evidence_id for support in supports),
            "source_ids": tuple(support.source_id for support in supports),
        }
    )


def _confidence(supports: tuple[ClaimSupport, ...]) -> float:
    best: dict[str, float] = {}
    for support in supports:
        current = best.get(support.source_key)
        if current is None or support.confidence > current:
            best[support.source_key] = support.confidence
    if not best:
        return 0.0
    remaining = 1.0
    for value in best.values():
        remaining *= 1.0 - min(1.0, max(0.0, value))
    return min(1.0, round(1.0 - remaining, 6))


def _decision(
    verdict: RevisionVerdict,
    reason: str,
    *,
    claim_id: str,
    previous_claim_id: str | None = None,
    conflicts_with: tuple[str, ...] = (),
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
) -> RevisionDecision:
    return RevisionDecision(
        verdict=verdict,
        reason=reason,
        claim_id=claim_id,
        previous_claim_id=previous_claim_id,
        conflicts_with=conflicts_with,
        valid_from=valid_from,
        valid_until=valid_until,
    )


def _trust_rank(trust: EvidenceTrustClass) -> int:
    return _TRUST_RANK[trust]


def _claim_rank(claim: TemporalClaimV1) -> int:
    if not claim.supports:
        return 0
    return max(_TRUST_RANK[support.trust_class] for support in claim.supports)


def _is_point(start: datetime | None, end: datetime | None) -> bool:
    return start is not None and end is not None and start == end


def _precedes(
    earlier_from: datetime | None,
    earlier_until: datetime | None,
    later_from: datetime | None,
) -> bool:
    if earlier_until is None or later_from is None:
        return False
    if _is_point(earlier_from, earlier_until):
        return earlier_until < later_from
    return earlier_until <= later_from


def _overlaps(
    left_from: datetime | None,
    left_until: datetime | None,
    right_from: datetime | None,
    right_until: datetime | None,
) -> bool:
    if _precedes(left_from, left_until, right_from):
        return False
    if _precedes(right_from, right_until, left_from):
        return False
    return True


def _ends_before(
    candidate_from: datetime | None,
    candidate_until: datetime | None,
    other_from: datetime | None,
) -> bool:
    return _precedes(candidate_from, candidate_until, other_from)


def _starts_after(
    candidate_from: datetime | None,
    other_from: datetime | None,
    other_until: datetime | None,
) -> bool:
    return _precedes(other_from, other_until, candidate_from)


def _latest(claims: Sequence[TemporalClaimV1]) -> TemporalClaimV1:
    return sorted(claims, key=_sort_key)[-1]


def _sort_key(claim: TemporalClaimV1) -> tuple[str, str, str]:
    start = _stamp(claim.valid_from)
    end = _stamp(claim.valid_until) or "9999-99-99T99:99:99.999999+00:00"
    return (end, start, claim.claim_id)


def _stamp(value: datetime | None) -> str:
    if value is None:
        return ""
    return to_utc_iso(value)
