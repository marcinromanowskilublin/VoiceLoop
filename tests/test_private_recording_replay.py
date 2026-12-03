from __future__ import annotations

import os
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from voiceloop import conversation_graph
from voiceloop.conversation_graph import ConversationGraphStore, GraphRejected, Utterance
from voiceloop.situation import EvidencePurpose, SituationKind, SituationStore, verify_evidence
from voiceloop.situation.graph_adapter import apply_graph_observations

PRIVATE_DB_ENV = "VOICELOOP_PRIVATE_RECORDINGS_DB"


def _private_db() -> Path:
    raw = os.environ.get(PRIVATE_DB_ENV, "").strip()
    if not raw:
        pytest.skip(f"{PRIVATE_DB_ENV} not set")
    path = Path(raw)
    if not path.is_file():
        pytest.skip(f"{PRIVATE_DB_ENV} does not point to a file")
    return path


def _safe_speaker(value: object, fallback: str) -> str:
    candidate = re.sub(r"[^\w.:-]+", "_", str(value or "").strip(), flags=re.UNICODE)
    return (candidate.strip("._:-") or fallback)[:40]


def _parsed_time(value: str | None) -> datetime:
    if not value:
        return datetime.now(UTC)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@pytest.mark.private_data
def test_private_recording_segments_replay_without_authorizing_facts(
    tmp_path,
    monkeypatch,
) -> None:
    """Opt-in local check: real transcript text is processed only in tmp_path.

    This test intentionally prints no transcript text, labels, paths, or session
    identifiers. It is skipped unless the operator points it at a local database.
    """

    path = _private_db()
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        session = conn.execute(
            """
            SELECT session_id, COUNT(*) AS n, MAX(created_at) AS last_created
            FROM meeting_transcript_segments
            WHERE length(trim(text)) > 0
            GROUP BY session_id
            HAVING n >= 20
            ORDER BY n DESC
            LIMIT 1
            """
        ).fetchone()
        if session is None:
            pytest.skip("local database has no meeting with at least 20 transcript segments")
        rows = conn.execute(
            """
            SELECT id, channel, speaker_label, speaker_id, text, created_at
            FROM meeting_transcript_segments
            WHERE session_id = ? AND length(trim(text)) > 0
            ORDER BY start_time, id
            LIMIT 120
            """,
            (session["session_id"],),
        ).fetchall()

    captured_at = _parsed_time(session["last_created"])
    monkeypatch.setattr(conversation_graph, "_now", lambda: captured_at.isoformat())
    meeting_id = "private-real"
    graph = ConversationGraphStore(tmp_path / "private-graph.sqlite")
    accepted = 0
    for row in rows:
        speaker = _safe_speaker(
            row["speaker_id"] if row["speaker_id"] is not None else row["speaker_label"],
            str(row["channel"] or "speaker"),
        )
        try:
            graph.apply_utterance(
                Utterance(
                    meeting_id=meeting_id,
                    utterance_id=f"seg-{row['id']}",
                    speaker_id=speaker,
                    text=str(row["text"]),
                )
            )
        except GraphRejected:
            continue
        accepted += 1

    assert accepted >= 20
    snapshot = graph.snapshot(meeting_id)
    assert snapshot.event_count > 0
    assert snapshot.nodes

    situation = SituationStore(tmp_path / "private-situation.sqlite")
    result = apply_graph_observations(situation, snapshot, captured_at=captured_at)
    assert result.appended > 0
    assert situation.claim_events() == ()
    assert situation.active_claims(now=captured_at) == ()
    assert {event.kind for event in situation.events} <= {
        SituationKind.HYPOTHESIS,
        SituationKind.INTENTION,
    }
    assert all(
        not verify_evidence(
            event.evidence,
            purpose=EvidencePurpose.FACT,
            now=captured_at,
            subject=event.summary,
            claim_content=event.evidence.content,
        ).accepted
        for event in situation.events
    )

    expiry = captured_at + timedelta(days=31)
    preview = graph.prune_expired_meetings(
        now=expiry,
        retention_days=30,
        eligible_from=captured_at,
    )
    assert preview.dry_run is True
    assert preview.meetings == 1
    assert graph.snapshot(meeting_id).event_count == snapshot.event_count
    applied = graph.prune_expired_meetings(
        now=expiry,
        retention_days=30,
        eligible_from=captured_at,
        dry_run=False,
    )
    assert applied.meetings == 1
    assert graph.snapshot(meeting_id).event_count == 0
    assert situation.prune_expired(now=expiry) == result.appended
