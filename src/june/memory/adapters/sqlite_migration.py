"""Versioned in-place migration of the SQLite index, tracked by `PRAGMA user_version`.

Version 0 and 1 are the original format (no version was stored); version 2 is the
memory record schema v2; version 3 adds the `content` and `tags` columns and the FTS5
index over them; version 4 limits the FTS update trigger to changes of `content` or `tags`, so
refreshing `last_accessed` (ADR 0028) does not rewrite FTS rows; version 5 adds the
`feedback_signals` and `skill_stats` tables (ADR 0034); version 6 scopes `skill_stats` by
`user_id` (an older table is dropped, its counts belong to no user). Each step is safe to repeat.
"""

import json
import sqlite3

from june.memory.adapters.sqlite_feedback_schema import ensure_feedback_tables
from june.memory.adapters.sqlite_fts import ENTRIES_FTS_STATEMENTS
from june.memory.domain import DEFAULT_CONFIDENCE, DEFAULT_IMPORTANCE, LEGACY_SESSION_ID, MemoryType
from june.shared import PermanentAdapterError

ORIGINAL_VERSION = 1
CURRENT_VERSION = 6
_USER_VERSION = "PRAGMA user_version"


def upgrade_item_to_v2(raw: str) -> str:
    """Add the schema v2 fields an old item lacks; fields already present are kept."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise PermanentAdapterError("index database holds a corrupt entry")
    data.setdefault("session_id", LEGACY_SESSION_ID)
    data.setdefault("type", MemoryType.FACT.value)
    data.setdefault("importance", DEFAULT_IMPORTANCE)
    data.setdefault("confidence", DEFAULT_CONFIDENCE)
    data.setdefault("affect", None)
    data.setdefault("supersedes", None)
    data.setdefault("source_episode", None)
    data.setdefault("last_accessed", data["created_at"])
    return json.dumps(data, ensure_ascii=False)


def _stored_version(conn: sqlite3.Connection) -> int:
    version = int(conn.execute(_USER_VERSION).fetchone()[0])
    if version > CURRENT_VERSION:
        raise PermanentAdapterError("index database was written by a newer version")
    return max(version, ORIGINAL_VERSION)


def _rewrite_items(conn: sqlite3.Connection) -> None:
    rows = conn.execute("SELECT user_id, id, item_json FROM entries").fetchall()
    conn.executemany(
        "UPDATE entries SET item_json = ? WHERE user_id = ? AND id = ?",
        [(upgrade_item_to_v2(raw), user_id, entry_id) for user_id, entry_id, raw in rows],
    )


def _add_search_text(conn: sqlite3.Connection) -> None:
    """Version 3: add `content` and `tags`, fill them from `item_json`, build the FTS5 index."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(entries)")}
    for column in ("content", "tags"):
        if column not in columns:
            conn.execute(f"ALTER TABLE entries ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
    conn.execute(
        "UPDATE entries SET "
        "content = COALESCE(json_extract(item_json, '$.text'), "
        "json_extract(item_json, '$.summary'), ''), "
        "tags = TRIM(COALESCE(json_extract(item_json, '$.type'), 'fact') || ' ' || "
        "COALESCE(json_extract(item_json, '$.profile_key'), ''))"
    )
    for statement in ENTRIES_FTS_STATEMENTS:
        conn.execute(statement)
    conn.execute("INSERT INTO entries_fts(entries_fts) VALUES ('rebuild')")


def _narrow_fts_update_trigger(conn: sqlite3.Connection) -> None:
    """Version 4: the update trigger fires only when `content` or `tags` is assigned."""
    conn.execute("DROP TRIGGER IF EXISTS entries_fts_update")
    for statement in ENTRIES_FTS_STATEMENTS:
        if "entries_fts_update" in statement:
            conn.execute(statement)


def migrate(conn: sqlite3.Connection) -> None:
    """Bring the database to `CURRENT_VERSION`; a database already there is not touched."""
    if _stored_version(conn) == CURRENT_VERSION:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if _stored_version(conn) < CURRENT_VERSION:
            if _stored_version(conn) < 2:
                _rewrite_items(conn)
            if _stored_version(conn) < 3:
                _add_search_text(conn)
            _narrow_fts_update_trigger(conn)
            ensure_feedback_tables(conn)
            conn.execute(f"{_USER_VERSION} = {CURRENT_VERSION}")
        conn.commit()
    except (ValueError, KeyError, TypeError) as exc:
        conn.rollback()
        raise PermanentAdapterError("index database holds a corrupt entry", cause=exc) from exc
    except BaseException:
        conn.rollback()
        raise
