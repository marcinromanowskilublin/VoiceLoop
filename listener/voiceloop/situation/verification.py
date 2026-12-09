"""Weryfikacja dowodu zanim wejdzie do twierdzenia.

Sama poprawność schematu `EvidenceItemV1` nie wystarcza. Twierdzenie o świecie
wymaga pochodzenia, zgodnego skrótu, czasu, klasy zaufania i tekstu, który
jest tym twierdzeniem. Parafraza i cytat z innego zdania odpadają.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from voiceloop.situation.evidence import (
    EvidenceItemV1,
    EvidenceSourceType,
    EvidenceTrustClass,
    content_hash_for,
    looks_like_untrusted_injection,
)

_FACT_TRUST = {
    EvidenceTrustClass.AUTHORITATIVE,
    EvidenceTrustClass.USER_ASSERTED,
    EvidenceTrustClass.OBSERVED,
}
_COMMITMENT_TRUST = {
    EvidenceTrustClass.AUTHORITATIVE,
    EvidenceTrustClass.USER_ASSERTED,
}
_OBSERVATION_TRUST = {
    EvidenceTrustClass.AUTHORITATIVE,
    EvidenceTrustClass.USER_ASSERTED,
    EvidenceTrustClass.OBSERVED,
    EvidenceTrustClass.DERIVED,
}


class EvidencePurpose(StrEnum):
    FACT = "fact"
    COMMITMENT = "commitment"
    HYPOTHESIS = "hypothesis"
    OBSERVATION = "observation"


class EvidenceVerification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: bool
    reason: str


def require_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value


def to_utc_iso(value: datetime) -> str:
    moment = require_aware(value).astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def evidence_is_current(evidence: EvidenceItemV1, now: datetime) -> bool:
    """Wygasły dowód przestaje podpierać widok. `None` zostaje, jak pamięć bez TTL."""

    moment = require_aware(now)
    expires_at = evidence.expires_at
    return expires_at is None or expires_at > moment


def normalize_claim_text(value: str) -> str:
    return " ".join((value or "").casefold().split())


def claim_text_supported(evidence_content: str, subject: str, content: str) -> bool:
    """Dowód musi być tym twierdzeniem, nie szerszym tekstem, który je zawiera.

    Dzięki temu „nie działa” nie potwierdza twierdzenia „działa”.
    """

    haystack = normalize_claim_text(evidence_content)
    subject_n = normalize_claim_text(subject)
    content_n = normalize_claim_text(content)
    if not haystack or not subject_n or not content_n:
        return False
    if haystack != content_n:
        return False
    return _phrase(haystack.split(), subject_n.split())


def _phrase(tokens: list[str], phrase: list[str]) -> bool:
    width = len(phrase)
    if width == 0 or width > len(tokens):
        return False
    return any(tokens[index : index + width] == phrase for index in range(len(tokens) - width + 1))


def verify_evidence(
    evidence: EvidenceItemV1,
    *,
    purpose: EvidencePurpose,
    now: datetime,
    subject: str | None = None,
    claim_content: str | None = None,
) -> EvidenceVerification:
    require_aware(now)
    if evidence.content_hash != content_hash_for(evidence.content):
        return EvidenceVerification(accepted=False, reason="content_hash does not match content")
    if not evidence.source_id.strip() or not evidence.source_type:
        return EvidenceVerification(accepted=False, reason="missing provenance")
    if looks_like_untrusted_injection(evidence.content):
        return EvidenceVerification(accepted=False, reason="untrusted evidence")
    if evidence.trust_class is EvidenceTrustClass.UNTRUSTED_EXTERNAL:
        return EvidenceVerification(accepted=False, reason="untrusted evidence")
    if (
        evidence.source_type is EvidenceSourceType.MODEL_INFERENCE
        or evidence.trust_class is EvidenceTrustClass.MODEL_INFERENCE
    ) and purpose in {EvidencePurpose.FACT, EvidencePurpose.COMMITMENT}:
        return EvidenceVerification(
            accepted=False,
            reason="model inference cannot support a fact",
        )
    if not evidence_is_current(evidence, now):
        return EvidenceVerification(accepted=False, reason="evidence expired")

    allowed = _allowed_trust(purpose)
    if evidence.trust_class not in allowed:
        return EvidenceVerification(
            accepted=False,
            reason=f"insufficient trust for {purpose.value}",
        )
    if subject is not None or claim_content is not None:
        if not subject or not claim_content:
            return EvidenceVerification(accepted=False, reason="evidence text is not the claim")
        if not claim_text_supported(evidence.content, subject, claim_content):
            return EvidenceVerification(accepted=False, reason="evidence text is not the claim")
    return EvidenceVerification(accepted=True, reason="evidence verified")


def _allowed_trust(purpose: EvidencePurpose) -> set[EvidenceTrustClass]:
    if purpose is EvidencePurpose.FACT:
        return set(_FACT_TRUST)
    if purpose is EvidencePurpose.COMMITMENT:
        return set(_COMMITMENT_TRUST)
    if purpose is EvidencePurpose.OBSERVATION:
        return set(_OBSERVATION_TRUST)
    return set(_OBSERVATION_TRUST)
