"""Trwały, append-only ledger sytuacji. Nie jest wpięty w routing."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from voiceloop.situation import (
    EvidenceItemV1,
    EvidenceSourceType,
    EvidenceTrustClass,
    SituationActor,
    SituationEvent,
    SituationKind,
    SituationStore,
)

WHEN = datetime(2026, 9, 7, 3, 56, tzinfo=UTC)
LATER = WHEN + timedelta(days=2)


def _evidence(
    *,
    source_id: str = "user:1",
    content: str = "Użytkownik woli ciemny motyw.",
    speaker: str | None = "jan",
    expires_at: datetime | None = None,
) -> EvidenceItemV1:
    return EvidenceItemV1(
        source_type=EvidenceSourceType.USER_EXPLICIT,
        source_id=source_id,
        captured_at=WHEN,
        content=content,
        speaker=speaker,
        confidence=0.8,
        trust_class=EvidenceTrustClass.USER_ASSERTED,
        scope="test",
        expires_at=expires_at,
    )


def _event(
    evidence: EvidenceItemV1 | None = None,
    *,
    summary: str = "Lokalny fakt",
    occurred_at: datetime = WHEN,
    event_id: str | None = None,
) -> SituationEvent:
    payload = evidence if evidence is not None else _evidence()
    fields: dict[str, object] = {
        "occurred_at": occurred_at,
        "kind": SituationKind.FACT,
        "summary": summary,
        "evidence": payload,
        "actor": SituationActor.LOCAL_CODE,
    }
    if event_id is not None:
        fields["event_id"] = event_id
    return SituationEvent(**fields)  # type: ignore[arg-type]


def _store(tmp_path, persistent: bool) -> SituationStore:
    if not persistent:
        return SituationStore()
    return SituationStore(tmp_path / "situation.sqlite")


@pytest.mark.parametrize("persistent", [False, True])
def test_replay_is_idempotent_and_a_later_time_stays(tmp_path, persistent: bool) -> None:
    store = _store(tmp_path, persistent)
    first = store.append_event(_event())
    replay = store.append_event(_event(event_id=str(uuid4())))
    later = store.append_event(_event(occurred_at=LATER, summary="Ten sam fakt później"))
    assert replay.event_id == first.event_id
    assert later.event_id != first.event_id
    assert len(store.events) == 2
    assert store.snapshot(now=WHEN).event_count == 2
    assert not hasattr(store, "update_item")
    assert not hasattr(store, "update_claim")


@pytest.mark.parametrize("persistent", [False, True])
def test_same_event_id_cannot_change_content(tmp_path, persistent: bool) -> None:
    store = _store(tmp_path, persistent)
    first = store.append_event(_event())
    changed = _event(summary="Inna treść", event_id=first.event_id)
    with pytest.raises(ValueError, match="different content"):
        store.append_event(changed)
    assert len(store.events) == 1
    assert store.events[0].summary == "Lokalny fakt"


def test_sqlite_roundtrip_keeps_provenance_and_rejects_mutation(tmp_path) -> None:
    path = tmp_path / "nested" / "situation.sqlite"
    store = SituationStore(path)
    store.append_event(_event())
    reopened = SituationStore(path)
    restored = reopened.events[0]
    assert restored.evidence.source_id == "user:1"
    assert restored.evidence.speaker == "jan"
    assert restored.evidence.content_hash == store.events[0].evidence.content_hash
    assert restored.evidence.trust_class is EvidenceTrustClass.USER_ASSERTED
    assert restored.kind is SituationKind.FACT
    assert restored.occurred_at == WHEN
    assert reopened.snapshot(now=WHEN).items[0].evidence_id == restored.evidence.evidence_id

    conn = sqlite3.connect(path)
    try:
        version = conn.execute(
            "SELECT value FROM situation_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert version == ("1",)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE situation_events SET summary = 'podmieniony'")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM situation_events")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO situation_events(
                    event_id, idempotency_key, occurred_at, recorded_at, kind,
                    summary, actor, evidence_id, source_type, source_id,
                    content_hash, trust_class, scope, expires_at, event_json
                ) VALUES ('x', 'y', 't', 't', 'fact', 'z', 'llm', 'e', 'user_explicit',
                          's', 'h', 'user_asserted', 'test', NULL, '{}')
                """
            )
    finally:
        conn.close()

    untouched = SituationStore(path)
    assert untouched.events[0].summary == "Lokalny fakt"
    assert untouched.events[0].actor is SituationActor.LOCAL_CODE


@pytest.mark.parametrize("persistent", [False, True])
def test_retention_drops_only_expired_rows(tmp_path, persistent: bool) -> None:
    store = _store(tmp_path, persistent)
    store.append_event(_event(summary="trwa"))
    store.append_event(
        _event(
            _evidence(source_id="note:expired", content="Notatka wygasa.", expires_at=WHEN),
            summary="wygasa",
            occurred_at=WHEN + timedelta(minutes=1),
        )
    )
    assert len(store.events) == 2
    assert store.snapshot(now=WHEN).event_count == 1
    assert store.snapshot(now=WHEN).items[0].summary == "trwa"
    removed = store.prune_expired(now=WHEN)
    assert removed == 1
    assert [event.summary for event in store.events] == ["trwa"]
    if persistent:
        assert [event.summary for event in SituationStore(store.path).events] == ["trwa"]
        conn = sqlite3.connect(store.path)
        try:
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute("DELETE FROM situation_events")
        finally:
            conn.close()
