"""Append-only SQLite ledger sytuacji.

Nie ma tu UPDATE faktu. Usunięcie przechodzi tylko przez otwarty tor retencji
i tylko dla wierszy z `expires_at` w przeszłości. Wiersz bez terminu zostaje.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from voiceloop.models import utc_now
from voiceloop.situation.claims import ClaimRevisionEvent
from voiceloop.situation.state import SituationEvent
from voiceloop.situation.verification import to_utc_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS situation_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO situation_meta(key, value) VALUES ('schema_version', '1');

CREATE TABLE IF NOT EXISTS situation_retention_guard (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    open INTEGER NOT NULL DEFAULT 0 CHECK (open IN (0, 1))
);
INSERT OR IGNORE INTO situation_retention_guard(id, open) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS situation_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    idempotency_key TEXT NOT NULL UNIQUE,
    occurred_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    summary TEXT NOT NULL,
    actor TEXT NOT NULL CHECK (actor = 'local_code'),
    evidence_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    trust_class TEXT NOT NULL,
    scope TEXT NOT NULL,
    expires_at TEXT,
    event_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS situation_claim_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    idempotency_key TEXT NOT NULL UNIQUE,
    verdict TEXT NOT NULL,
    reason TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    previous_claim_id TEXT,
    evidence_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    learned_at TEXT NOT NULL,
    valid_from TEXT,
    valid_until TEXT,
    expires_at TEXT,
    event_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_situation_events_expires
    ON situation_events(expires_at);
CREATE INDEX IF NOT EXISTS idx_situation_claim_events_expires
    ON situation_claim_events(expires_at);

CREATE TRIGGER IF NOT EXISTS situation_events_no_update
BEFORE UPDATE ON situation_events
BEGIN
    SELECT RAISE(ABORT, 'situation_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS situation_events_no_delete
BEFORE DELETE ON situation_events
WHEN (SELECT open FROM situation_retention_guard WHERE id = 1) IS NOT 1
BEGIN
    SELECT RAISE(ABORT, 'situation_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS situation_claim_events_no_update
BEFORE UPDATE ON situation_claim_events
BEGIN
    SELECT RAISE(ABORT, 'situation_claim_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS situation_claim_events_no_delete
BEFORE DELETE ON situation_claim_events
WHEN (SELECT open FROM situation_retention_guard WHERE id = 1) IS NOT 1
BEGIN
    SELECT RAISE(ABORT, 'situation_claim_events is append-only');
END;
"""


def lookup_stored(items: list, keys: dict[str, str], event_id: str, key: str):
    found_id = None
    found_key = None
    for item in items:
        item_key = keys[item.event_id]
        if item.event_id == event_id:
            if item_key != key:
                raise ValueError("event_id already recorded with different content")
            found_id = item
        elif item_key == key and found_key is None:
            found_key = item
    return found_id or found_key


class MemoryLedger:
    """Ten sam kontrakt co SQLite, bez pliku. Domyślna ścieżka procesu."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self._events: list[SituationEvent] = []
        self._event_keys: dict[str, str] = {}
        self._claims: list[ClaimRevisionEvent] = []

    def events(self) -> tuple[SituationEvent, ...]:
        return tuple(self._events)

    def claim_events(self) -> tuple[ClaimRevisionEvent, ...]:
        return tuple(self._claims)

    def claim_by_key(self, key: str) -> ClaimRevisionEvent | None:
        for event in self._claims:
            if event.idempotency_key == key:
                return event
        return None

    def append_event(self, event: SituationEvent, key: str) -> tuple[SituationEvent, bool]:
        existing = lookup_stored(self._events, self._event_keys, event.event_id, key)
        if existing is not None:
            return existing, False
        self._events.append(event)
        self._event_keys[event.event_id] = key
        return event, True

    def append_claim(self, event: ClaimRevisionEvent) -> tuple[ClaimRevisionEvent, bool]:
        existing = self.claim_by_key(event.idempotency_key)
        if existing is not None:
            if existing.event_id == event.event_id:
                return existing, False
            raise ValueError("idempotency key already recorded with a different revision")
        self._claims.append(event)
        return event, True

    def prune_expired(self, now: datetime) -> int:
        removed = 0
        events: list[SituationEvent] = []
        for event in self._events:
            expires_at = event.evidence.expires_at
            if expires_at is not None and expires_at <= now:
                removed += 1
                self._event_keys.pop(event.event_id, None)
                continue
            events.append(event)
        claims: list[ClaimRevisionEvent] = []
        for event in self._claims:
            expires_at = event.evidence.expires_at
            if expires_at is not None and expires_at <= now:
                removed += 1
                continue
            claims.append(event)
        self._events = events
        self._claims = claims
        return removed


class SqliteLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not str(self.path).strip():
            raise ValueError("situation ledger path is empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._events: list[SituationEvent] = []
        self._event_keys: dict[str, str] = {}
        self._claims: list[ClaimRevisionEvent] = []
        self._init_schema()
        self._reload()

    def events(self) -> tuple[SituationEvent, ...]:
        return tuple(self._events)

    def claim_events(self) -> tuple[ClaimRevisionEvent, ...]:
        return tuple(self._claims)

    def claim_by_key(self, key: str) -> ClaimRevisionEvent | None:
        for event in self._claims:
            if event.idempotency_key == key:
                return event
        return None

    def append_event(self, event: SituationEvent, key: str) -> tuple[SituationEvent, bool]:
        with self._lock:
            existing = lookup_stored(self._events, self._event_keys, event.event_id, key)
            if existing is not None:
                return existing, False
            evidence = event.evidence
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO situation_events(
                        event_id, idempotency_key, occurred_at, recorded_at, kind,
                        summary, actor, evidence_id, source_type, source_id,
                        content_hash, trust_class, scope, expires_at, event_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        key,
                        to_utc_iso(event.occurred_at),
                        to_utc_iso(utc_now()),
                        event.kind.value,
                        event.summary,
                        event.actor.value,
                        evidence.evidence_id,
                        evidence.source_type.value,
                        evidence.source_id,
                        evidence.content_hash,
                        evidence.trust_class.value,
                        evidence.scope,
                        None if evidence.expires_at is None else to_utc_iso(evidence.expires_at),
                        event.model_dump_json(),
                    ),
                )
            self._events.append(event)
            self._event_keys[event.event_id] = key
            return event, True

    def append_claim(self, event: ClaimRevisionEvent) -> tuple[ClaimRevisionEvent, bool]:
        with self._lock:
            existing = self.claim_by_key(event.idempotency_key)
            if existing is not None:
                if existing.event_id != event.event_id:
                    raise ValueError("idempotency key already recorded with a different revision")
                return existing, False
            evidence = event.evidence
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO situation_claim_events(
                        event_id, idempotency_key, verdict, reason, recorded_at,
                        claim_id, previous_claim_id, evidence_id, source_id,
                        content_hash, learned_at, valid_from, valid_until,
                        expires_at, event_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.idempotency_key,
                        event.verdict.value,
                        event.reason,
                        to_utc_iso(event.recorded_at),
                        event.claim_id,
                        event.previous_claim_id,
                        evidence.evidence_id,
                        evidence.source_id,
                        evidence.content_hash,
                        to_utc_iso(event.learned_at),
                        None if event.valid_from is None else to_utc_iso(event.valid_from),
                        None if event.valid_until is None else to_utc_iso(event.valid_until),
                        None if evidence.expires_at is None else to_utc_iso(evidence.expires_at),
                        event.model_dump_json(),
                    ),
                )
            self._claims.append(event)
            return event, True

    def prune_expired(self, now: datetime) -> int:
        stamp = to_utc_iso(now)
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE situation_retention_guard SET open = 1 WHERE id = 1")
            removed = _count_expired(conn, "situation_events", stamp)
            removed += _count_expired(conn, "situation_claim_events", stamp)
            conn.execute(
                """
                DELETE FROM situation_events
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                """,
                (stamp,),
            )
            conn.execute(
                """
                DELETE FROM situation_claim_events
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                """,
                (stamp,),
            )
            conn.execute("UPDATE situation_retention_guard SET open = 0 WHERE id = 1")
        self._reload()
        return removed

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("UPDATE situation_retention_guard SET open = 0 WHERE id = 1")

    def _reload(self) -> None:
        with self._connect() as conn:
            event_rows = conn.execute(
                """
                SELECT idempotency_key, event_json
                FROM situation_events
                ORDER BY seq
                """
            ).fetchall()
            claim_rows = conn.execute(
                """
                SELECT event_json
                FROM situation_claim_events
                ORDER BY seq
                """
            ).fetchall()
        events: list[SituationEvent] = []
        keys: dict[str, str] = {}
        for row in event_rows:
            event = SituationEvent.model_validate_json(row["event_json"])
            events.append(event)
            keys[event.event_id] = str(row["idempotency_key"])
        self._events = events
        self._event_keys = keys
        self._claims = [
            ClaimRevisionEvent.model_validate_json(row["event_json"]) for row in claim_rows
        ]

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _count_expired(conn: sqlite3.Connection, table: str, stamp: str) -> int:
    if table not in {"situation_events", "situation_claim_events"}:
        raise ValueError("unknown situation table")
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM {table} WHERE expires_at IS NOT NULL AND expires_at <= ?",
        (stamp,),
    ).fetchone()
    return int(row["n"])
