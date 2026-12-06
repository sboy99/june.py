"""In-place migration of an old-format index database to schema v2."""

import json
import shutil
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from june.memory import EmbedderInfo
from june.memory.adapters.sqlite_index import SqliteVectorIndex
from june.memory.adapters.sqlite_migration import CURRENT_VERSION, upgrade_item_to_v2
from june.memory.domain import Episode, EpisodeStatus, Fact, MemoryType
from june.shared import PermanentAdapterError

pytestmark = pytest.mark.unit

CREATED = datetime(2026, 1, 1, 9, 30, tzinfo=UTC)
EMB = EmbedderInfo("emb", "1", 3)
OLD_TABLE = """
CREATE TABLE entries (
    user_id TEXT NOT NULL, id TEXT NOT NULL, kind TEXT NOT NULL, created_at TEXT NOT NULL,
    superseded_by TEXT, status TEXT, item_json TEXT NOT NULL, vector_json TEXT NOT NULL,
    embedder_name TEXT NOT NULL, embedder_version TEXT NOT NULL,
    embedder_dimensions INTEGER NOT NULL, PRIMARY KEY (user_id, id)
);
CREATE VIEW facts AS SELECT id, json_extract(item_json, '$.text') AS text FROM entries;
"""
OLD_FACT = {
    "id": "f1",
    "user_id": "u1",
    "created_at": CREATED.isoformat(),
    "text": "likes tea",
    "source": "chat",
    "profile_key": "drink",
    "superseded_by": "f2",
}
OLD_EPISODE = {
    "id": "e1",
    "user_id": "u1",
    "created_at": CREATED.isoformat(),
    "summary": "talked",
    "status": "consolidated",
}


def _insert(conn: sqlite3.Connection, kind: str, item: dict, **columns) -> None:
    conn.execute(
        "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            item["user_id"],
            item["id"],
            kind,
            item["created_at"],
            columns.get("superseded_by"),
            columns.get("status"),
            json.dumps(item),
            json.dumps([1.0, 0.0, 0.0]),
            EMB.name,
            EMB.version,
            EMB.dimensions,
        ),
    )


@pytest.fixture
def old_db(tmp_path: Path) -> Path:
    """A database as the pre-v2 code wrote it: no user_version, items without v2 fields."""
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_TABLE)
        _insert(conn, "fact", OLD_FACT, superseded_by="f2")
        _insert(conn, "episode", OLD_EPISODE, status="consolidated")
    return path


def _dump(path: Path) -> list[tuple]:
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT * FROM entries ORDER BY user_id, id").fetchall()


def _user_version(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])


async def test_old_rows_gain_the_v2_defaults_and_keep_their_data(old_db):
    index = SqliteVectorIndex(old_db)

    fact = (await index.get("u1", "f1")).item
    episode = (await index.get("u1", "e1")).item
    index.close()

    assert isinstance(fact, Fact) and isinstance(episode, Episode)
    assert (fact.text, fact.source, fact.profile_key, fact.superseded_by) == (
        "likes tea",
        "chat",
        "drink",
        "f2",
    )
    assert (episode.summary, episode.status) == ("talked", EpisodeStatus.CONSOLIDATED)
    for record in (fact, episode):
        assert record.session_id == "legacy"
        assert (record.type, record.importance, record.confidence) == (MemoryType.FACT, 0.5, 1.0)
        assert (record.affect, record.supersedes, record.source_episode) == (None, None, None)
        assert record.last_accessed == record.created_at == CREATED


async def test_migration_keeps_vectors_and_embedder_identity(old_db):
    before = [row[7:11] for row in _dump(old_db)]

    SqliteVectorIndex(old_db).close()

    assert [row[7:11] for row in _dump(old_db)] == before
    assert _user_version(old_db) == CURRENT_VERSION


async def test_running_the_migration_twice_changes_nothing(old_db, tmp_path):
    SqliteVectorIndex(old_db).close()
    once = tmp_path / "once.db"
    shutil.copy(old_db, once)

    SqliteVectorIndex(old_db).close()

    assert _dump(old_db) == _dump(once)
    assert _user_version(old_db) == CURRENT_VERSION


async def test_a_second_open_of_a_migrated_database_keeps_stored_v2_values(old_db):
    first = SqliteVectorIndex(old_db)
    entry = await first.get("u1", "f1")
    first.close()
    edited = replace(entry.item, session_id="real", importance=0.9)
    again = SqliteVectorIndex(old_db)
    await again.upsert([replace(entry, item=edited)])
    again.close()

    third = SqliteVectorIndex(old_db)
    stored = (await third.get("u1", "f1")).item
    third.close()

    assert (stored.session_id, stored.importance) == ("real", 0.9)


async def test_views_expose_the_new_columns_after_migration(old_db):
    SqliteVectorIndex(old_db).close()

    with sqlite3.connect(old_db) as conn:
        fact = conn.execute(
            "SELECT session_id, type, importance, confidence, supersedes, source_episode, "
            "last_accessed FROM facts"
        ).fetchone()
        episode = conn.execute("SELECT session_id, type, last_accessed FROM episodes").fetchone()

    assert fact == ("legacy", "fact", 0.5, 1.0, None, None, CREATED.isoformat())
    assert episode == ("legacy", "fact", CREATED.isoformat())


async def test_a_new_database_is_stamped_with_the_current_version(tmp_path):
    path = tmp_path / "new.db"

    SqliteVectorIndex(path).close()

    assert _user_version(path) == CURRENT_VERSION


async def test_a_database_from_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "future.db"
    SqliteVectorIndex(path).close()
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {CURRENT_VERSION + 1}")

    with pytest.raises(PermanentAdapterError):
        SqliteVectorIndex(path)


async def test_a_failed_migration_leaves_the_database_untouched(old_db):
    with sqlite3.connect(old_db) as conn:
        conn.execute("UPDATE entries SET item_json = 'not json' WHERE id = 'e1'")
    before = _dump(old_db)

    with pytest.raises(PermanentAdapterError):
        SqliteVectorIndex(old_db)

    assert _dump(old_db) == before
    assert _user_version(old_db) == 0


def test_upgrading_an_item_keeps_fields_it_already_has():
    raw = json.dumps({**OLD_EPISODE, "session_id": "s9", "importance": 0.2})

    upgraded = json.loads(upgrade_item_to_v2(raw))

    assert (upgraded["session_id"], upgraded["importance"]) == ("s9", 0.2)
    assert upgraded["confidence"] == 1.0


@pytest.mark.parametrize("raw", ["null", "[1, 2]", '"text"'])
def test_upgrading_a_non_object_item_is_a_permanent_adapter_error(raw):
    with pytest.raises(PermanentAdapterError):
        upgrade_item_to_v2(raw)


def test_opening_a_database_with_a_non_object_item_fails_and_changes_nothing(old_db):
    with sqlite3.connect(old_db) as conn:
        conn.execute("UPDATE entries SET item_json = 'null' WHERE id = 'e1'")
    before = _dump(old_db)

    with pytest.raises(PermanentAdapterError):
        SqliteVectorIndex(old_db)

    assert _dump(old_db) == before
    assert _user_version(old_db) == 0


_BROAD_UPDATE_TRIGGER = """
CREATE TRIGGER entries_fts_update AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, content, tags)
    VALUES ('delete', old.rowid, old.content, old.tags);
    INSERT INTO entries_fts(rowid, content, tags) VALUES (new.rowid, new.content, new.tags);
END
"""


def _update_trigger_sql(path: Path) -> str:
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'entries_fts_update'"
        ).fetchone()
    return row[0]


def test_a_v3_database_gets_the_narrow_fts_update_trigger_at_v4(tmp_path):
    path = tmp_path / "v3.db"
    SqliteVectorIndex(path).close()
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER entries_fts_update")
        conn.execute(_BROAD_UPDATE_TRIGGER)
        conn.execute("PRAGMA user_version = 3")
    assert "UPDATE OF" not in _update_trigger_sql(path)

    SqliteVectorIndex(path).close()

    assert "UPDATE OF content, tags" in _update_trigger_sql(path)
    assert _user_version(path) == CURRENT_VERSION
