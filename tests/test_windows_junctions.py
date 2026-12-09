from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from voiceloop.context.documents import DocumentAccessError, DocumentTimelineIngestor
from voiceloop.context.schema import ContextEventV1
from voiceloop.meeting_recorder import _secure_copy_audio_file
from voiceloop.memory import MemoryStore
from voiceloop.settings import Settings

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")


def _junction(link: Path, target: Path) -> None:
    import _winapi

    try:
        _winapi.CreateJunction(str(target), str(link))
    except OSError as exc:
        pytest.skip(f"Junction nie jest dostępny: {exc}")


async def test_audio_prune_rejects_junctioned_session_directory(tmp_path) -> None:
    audio_root = tmp_path / "meetings"
    audio_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    target = outside_dir / "chunk.wav"
    target.write_bytes(b"do not delete")
    linked_session = audio_root / "session"
    _junction(linked_session, outside_dir)
    linked_path = linked_session / "chunk.wav"
    store = MemoryStore(tmp_path / "voice.db")
    await store.initialize()
    now = datetime.now(UTC)
    session = await store.create_meeting_session(
        session_id="junction",
        started_at=now,
        audio_dir=linked_session,
    )
    await store.save_meeting_audio_file(
        session_id=session.session_id,
        chunk_id="chunk",
        channel="input",
        device_name="mic",
        start_time=now,
        end_time=now + timedelta(seconds=1),
        source_path=linked_path,
        archived_path=linked_path,
    )
    with store._connect() as connection:
        connection.execute(
            "UPDATE meeting_audio_files SET expires_at = ?",
            ((now - timedelta(seconds=1)).isoformat(),),
        )

    report = await store.prune_expired_private_data(
        managed_audio_root=audio_root,
        now=now,
    )

    assert target.read_bytes() == b"do not delete"
    assert report["audio_files_removed"] == 0
    assert report["audio_files_failed"] == 1


async def test_orphan_reconciliation_never_deletes_through_junction(tmp_path) -> None:
    audio_root = tmp_path / "meetings"
    audio_dir = audio_root / "session" / "audio"
    audio_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "old.wav"
    outside_file.write_bytes(b"private outside")
    orphan = audio_dir / "orphan.wav"
    orphan.write_bytes(b"orphan")
    _junction(audio_dir / "linked", outside_dir)
    moment = datetime.now(UTC)
    old_timestamp = (moment - timedelta(minutes=5)).timestamp()
    for path in (orphan, outside_file):
        os.utime(path, (old_timestamp, old_timestamp))
    store = MemoryStore(tmp_path / "voice.db")
    await store.initialize()

    report = await store.reconcile_orphaned_meeting_audio(
        managed_audio_root=audio_root,
        grace_seconds=60,
        now=moment,
        eligible_after=moment - timedelta(seconds=10),
    )

    assert report["orphan_removed"] == 1
    assert orphan.exists() is False
    assert outside_file.read_bytes() == b"private outside"


def test_audio_archive_copy_refuses_junctioned_target_directory(tmp_path) -> None:
    source_root = tmp_path / "screenpipe"
    source_root.mkdir()
    source = source_root / "chunk.wav"
    source.write_bytes(b"safe audio")
    target_root = tmp_path / "meetings"
    target_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    _junction(target_root / "session", outside_dir)

    with pytest.raises(OSError):
        _secure_copy_audio_file(
            source,
            source_root=source_root,
            target=target_root / "session" / "archive.wav",
            target_root=target_root,
        )

    assert list(outside_dir.iterdir()) == []


def test_audio_archive_copy_refuses_junctioned_source_directory(tmp_path) -> None:
    source_root = tmp_path / "screenpipe"
    source_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "chunk.wav").write_bytes(b"private outside")
    _junction(source_root / "linked", outside_dir)
    target_dir = tmp_path / "meetings" / "session"
    target_dir.mkdir(parents=True)
    target = target_dir / "archive.wav"

    with pytest.raises(OSError):
        _secure_copy_audio_file(
            source_root / "linked" / "chunk.wav",
            source_root=source_root,
            target=target,
            target_root=tmp_path / "meetings",
        )

    assert target.exists() is False


async def test_document_ingest_refuses_junction_escape(tmp_path) -> None:
    root = tmp_path / "docs"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "private.md").write_text("Treść spoza korzenia.", encoding="utf-8")
    _junction(root / "linked", outside)
    store = MemoryStore(tmp_path / "voice.db")
    await store.initialize()

    report = await DocumentTimelineIngestor(memory=store, roots=[root]).ingest(
        observed_at=datetime(2026, 9, 21, tzinfo=UTC)
    )

    assert report.stored_events == 0


async def test_full_read_refuses_junction_escape(tmp_path) -> None:
    root = tmp_path / "docs"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "private.md").write_text("Treść spoza korzenia.", encoding="utf-8")
    _junction(root / "linked", outside)
    store = MemoryStore(tmp_path / "voice.db")
    await store.initialize()
    ingestor = DocumentTimelineIngestor(memory=store, roots=[root])
    event = ContextEventV1.from_observation(
        source="local_document",
        source_id="junction",
        started_at=datetime(2026, 9, 21, tzinfo=UTC),
        event_type="document",
        text="bezpieczny digest",
        metadata={"document_path": str(root / "linked" / "private.md")},
    )

    with pytest.raises(DocumentAccessError):
        await ingestor.load_full_text(event)


def test_local_token_reuse_rejects_junction(tmp_path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _junction(data_dir / "voiceloop.token", outside)

    with pytest.raises(RuntimeError, match="non-reparse"):
        Settings(voiceloop_data_dir=str(data_dir)).ensure_local_token()

    assert list(outside.iterdir()) == []
