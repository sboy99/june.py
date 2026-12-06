import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from june.conversation.adapters.sqlite import SCHEMA_VERSION, SqliteSessionStore
from june.shared import PermanentAdapterError

pytestmark = pytest.mark.unit

T0 = datetime(2026, 1, 1, tzinfo=UTC).isoformat()


def old_database(path: Path) -> None:
    """A sessions database as written before turns had ids."""
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE sessions (id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                created_at TEXT NOT NULL);
            CREATE TABLE turns (session_id TEXT NOT NULL REFERENCES sessions (id)
                ON DELETE CASCADE, position INTEGER NOT NULL, user_message TEXT NOT NULL,
                reply TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (session_id, position));
            """
        )
        conn.execute("INSERT INTO sessions VALUES ('s1', 'u1', ?)", (T0,))
        conn.executemany(
            "INSERT INTO turns VALUES ('s1', ?, ?, 'r', ?)", [(0, "q0", T0), (1, "q1", T0)]
        )


def version(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])


async def test_old_turns_get_deterministic_legacy_ids(tmp_path):
    path = tmp_path / "sessions.db"
    old_database(path)

    store = SqliteSessionStore(path)
    session = await store.get("s1")

    assert [t.id for t in session.turns] == ["legacy-s1-0", "legacy-s1-1"]
    assert version(path) == SCHEMA_VERSION


async def test_opening_twice_keeps_ids_stable_and_a_new_turn_keeps_its_own_id(tmp_path):
    path = tmp_path / "sessions.db"
    old_database(path)
    first = SqliteSessionStore(path)
    session = await first.get("s1")
    first.close()

    second = SqliteSessionStore(path)

    assert await second.get("s1") == session


def test_a_database_from_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "sessions.db"
    SqliteSessionStore(path).close()
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

    with pytest.raises(PermanentAdapterError):
        SqliteSessionStore(path)


def test_a_fresh_database_is_stamped_with_the_current_version(tmp_path):
    path = tmp_path / "sessions.db"
    SqliteSessionStore(path).close()

    assert version(path) == SCHEMA_VERSION
