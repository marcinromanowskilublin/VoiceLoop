"""Eksperymentalny adapter grafu rozmowy → dowód sytuacji.

Nie utożsamia mówców między spotkaniami. Nie zapisuje krawędzi tonu ani
emocji jako faktów. Nie woła planera i nie tworzy `FACT` / `DECISION`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

from voiceloop.conversation_graph import EdgeView, GraphSnapshot, NodeView
from voiceloop.situation.evidence import (
    EvidenceItemV1,
    EvidenceSourceType,
    EvidenceTrustClass,
    content_hash_for,
)
from voiceloop.situation.state import SituationActor, SituationEvent, SituationKind, SituationStore
from voiceloop.situation.verification import EvidencePurpose, require_aware, verify_evidence

_TRANSCRIPT_RETENTION_DAYS = 30
_FORBIDDEN = {
    SituationKind.FACT,
    SituationKind.DECISION,
    SituationKind.COMMITMENT,
}


@dataclass(frozen=True)
class GraphObservation:
    meeting_id: str
    utterance_id: str | None
    speaker_key: str | None
    source_id: str | None
    included: bool
    skip_reason: str | None
    suggested_kind: SituationKind | None
    evidence: EvidenceItemV1 | None


@dataclass(frozen=True)
class GraphIngestResult:
    appended: int
    replayed: int
    skipped: int
    observations: tuple[GraphObservation, ...]


def meeting_speaker_key(meeting_id: str, speaker_id: str) -> str:
    meeting = meeting_id.strip()
    speaker = speaker_id.strip()
    if not meeting or not speaker:
        raise ValueError("meeting-scoped speaker requires both ids")
    return f"{meeting}:{speaker}"


def observe_graph(
    snapshot: GraphSnapshot,
    *,
    captured_at: datetime,
    retention_days: int = _TRANSCRIPT_RETENTION_DAYS,
) -> tuple[GraphObservation, ...]:
    moment = require_aware(captured_at)
    nodes = {node.id: node for node in snapshot.nodes}
    observations: list[GraphObservation] = []
    for edge in snapshot.edges:
        observations.append(
            _edge_observation(
                snapshot,
                edge,
                nodes,
                captured_at=moment,
                retention_days=retention_days,
            )
        )
    for node in snapshot.nodes:
        observations.append(
            _node_observation(
                snapshot,
                node,
                captured_at=moment,
                retention_days=retention_days,
            )
        )
    return tuple(observations)


def apply_graph_observations(
    store: SituationStore,
    snapshot: GraphSnapshot,
    *,
    captured_at: datetime,
    retention_days: int = _TRANSCRIPT_RETENTION_DAYS,
) -> GraphIngestResult:
    observations = observe_graph(
        snapshot,
        captured_at=captured_at,
        retention_days=retention_days,
    )
    appended = 0
    replayed = 0
    skipped = 0
    for observation in observations:
        evidence = observation.evidence
        kind = observation.suggested_kind
        if not observation.included or evidence is None or kind is None:
            skipped += 1
            continue
        if kind in _FORBIDDEN:
            raise RuntimeError("graph adapter must not mint facts, decisions, or commitments")
        known = {event.event_id for event in store.events}
        if _already_observed(store, observation):
            replayed += 1
            continue
        event = SituationEvent(
            event_id=_stable_id(
                "voiceloop-situation-event:v1:",
                kind.value,
                evidence.source_id,
                evidence.content_hash,
            ),
            occurred_at=captured_at,
            kind=kind,
            summary=evidence.content[:1000],
            evidence=evidence,
            actor=SituationActor.LOCAL_CODE,
        )
        stored = store.append_event(event)
        if stored.event_id in known:
            replayed += 1
        else:
            appended += 1
    return GraphIngestResult(
        appended=appended,
        replayed=replayed,
        skipped=skipped,
        observations=observations,
    )


def _edge_observation(
    snapshot: GraphSnapshot,
    edge: EdgeView,
    nodes: dict[str, NodeView],
    *,
    captured_at: datetime,
    retention_days: int,
) -> GraphObservation:
    if edge.kind == "tone" or (edge.emotion or "").strip():
        return _skip(snapshot.meeting_id, edge.utterance_id, None, "emotion_not_fact")
    label = (edge.label or "").strip()
    if not label:
        return _skip(snapshot.meeting_id, edge.utterance_id, None, "empty_observation")
    if edge.kind == "intends":
        kind = SituationKind.INTENTION
    elif edge.kind in {"says", "relates"}:
        kind = SituationKind.HYPOTHESIS
    else:
        return _skip(snapshot.meeting_id, edge.utterance_id, None, "unsupported_edge")
    speaker_id = edge.speaker_id
    if not speaker_id:
        source = nodes.get(edge.source)
        speaker_id = None if source is None else source.speaker_id
    return _observation(
        snapshot.meeting_id,
        edge.utterance_id,
        speaker_id,
        source_suffix=f"edge:{edge.id}",
        label=label,
        kind=kind,
        captured_at=captured_at,
        retention_days=retention_days,
    )


def _node_observation(
    snapshot: GraphSnapshot,
    node: NodeView,
    *,
    captured_at: datetime,
    retention_days: int,
) -> GraphObservation:
    if node.kind == "speaker":
        return _skip(snapshot.meeting_id, node.utterance_id, None, "speaker_not_unified")
    label = (node.label or "").strip()
    if not label:
        return _skip(snapshot.meeting_id, node.utterance_id, None, "empty_observation")
    if node.kind == "intention":
        kind = SituationKind.INTENTION
    elif node.kind == "concept":
        kind = SituationKind.HYPOTHESIS
    else:
        return _skip(snapshot.meeting_id, node.utterance_id, None, "unsupported_node")
    label_revision = next(
        (entry for entry in reversed(node.history) if entry.field == "label"),
        None,
    )
    if label_revision is not None and label_revision.after != node.label:
        return _skip(snapshot.meeting_id, None, None, "inconsistent_label_history")
    utterance_id = node.utterance_id if label_revision is None else label_revision.utterance_id
    return _observation(
        snapshot.meeting_id,
        utterance_id,
        None,
        source_suffix=f"node:{node.id}",
        label=label,
        kind=kind,
        captured_at=captured_at,
        retention_days=retention_days,
    )


def _observation(
    meeting_id: str,
    utterance_id: str,
    speaker_id: str | None,
    *,
    source_suffix: str,
    label: str,
    kind: SituationKind,
    captured_at: datetime,
    retention_days: int,
) -> GraphObservation:
    speaker_key = meeting_speaker_key(meeting_id, speaker_id) if speaker_id else None
    source_id = f"meeting:{meeting_id}:utterance:{utterance_id}:{source_suffix}"
    content = f"meeting={meeting_id} utterance={utterance_id} {label}"
    days = max(1, min(int(retention_days), 3650))
    evidence = EvidenceItemV1(
        evidence_id=_stable_id(
            "voiceloop-evidence:v1:",
            kind.value,
            source_id,
            content_hash_for(content),
        ),
        source_type=EvidenceSourceType.TRANSCRIPT,
        source_id=source_id,
        captured_at=captured_at,
        content=content,
        speaker=speaker_key,
        confidence=0.6,
        # A graph label is a projection, not a direct observation of fact.
        trust_class=EvidenceTrustClass.DERIVED,
        scope=f"meeting:{meeting_id}",
        expires_at=captured_at + timedelta(days=days),
    )
    checked = verify_evidence(
        evidence,
        purpose=EvidencePurpose.OBSERVATION,
        now=captured_at,
    )
    if not checked.accepted:
        return _skip(meeting_id, utterance_id, speaker_key, checked.reason, source_id=source_id)
    return GraphObservation(
        meeting_id=meeting_id,
        utterance_id=utterance_id,
        speaker_key=speaker_key,
        source_id=source_id,
        included=True,
        skip_reason=None,
        suggested_kind=kind,
        evidence=evidence,
    )


def _skip(
    meeting_id: str,
    utterance_id: str | None,
    speaker_key: str | None,
    reason: str,
    *,
    source_id: str | None = None,
) -> GraphObservation:
    return GraphObservation(
        meeting_id=meeting_id,
        utterance_id=utterance_id,
        speaker_key=speaker_key,
        source_id=source_id,
        included=False,
        skip_reason=reason,
        suggested_kind=None,
        evidence=None,
    )


def _already_observed(store: SituationStore, observation: GraphObservation) -> bool:
    evidence = observation.evidence
    if evidence is None or observation.suggested_kind is None:
        return False
    for event in store.events:
        if (
            event.kind is observation.suggested_kind
            and event.evidence.source_id == evidence.source_id
            and event.evidence.content_hash == evidence.content_hash
        ):
            return True
    return False


def _stable_id(prefix: str, *parts: str) -> str:
    return str(uuid5(NAMESPACE_URL, prefix + "|".join(parts)))
