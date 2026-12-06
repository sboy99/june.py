"""FTS5 and vec0 parts of the SQLite index: migration v3, sync, fallback, startup, fusion."""

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from june.memory import EmbedderInfo, IndexEntry, SearchFilter
from june.memory.adapters import sqlite_startup
from june.memory.adapters.sqlite_fts import MAX_QUERY_WORDS, clean_query
from june.memory.adapters.sqlite_index import SqliteVectorIndex
from june.memory.adapters.sqlite_migration import CURRENT_VERSION
from june.memory.adapters.sqlite_vec import VecStore
from june.memory.domain import Fact, reciprocal_rank_fusion
from june.shared import PermanentAdapterError

pytestmark = pytest.mark.unit

T0 = datetime(2026, 1, 1, tzinfo=UTC)
EMB = EmbedderInfo("emb", "1", 3)


def fact(fid: str, text: str, **extra) -> IndexEntry:
    item = Fact(
        id=fid, user_id="u1", text=text, source="chat", created_at=T0, session_id="s", **extra
    )
    return IndexEntry(item=item, vector=(1.0, 0.0, 0.0), embedder=EMB)


def test_rrf_scores_sum_over_lists_and_break_ties_by_id():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])

    assert [i for i, _ in fused] == ["b", "a", "c"]
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert reciprocal_rank_fusion([]) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello world", '"hello" OR "world"'),
        ('say "hi" NOT you', '"say" OR "hi" OR "NOT"'),
        ("what is the status of PRJ-4821", '"status" OR "PRJ-4821"'),
        ("the a of", ""),
        ("SHIP-530", '"SHIP-530"'),
        ("- * ^", ""),
        ("", ""),
        ("a\x00b", '"ab"'),
    ],
)
def test_clean_query_quotes_every_word(text, expected):
    assert clean_query(text) == expected


def test_clean_query_caps_the_word_count():
    assert clean_query("w " * 500).count("OR") == MAX_QUERY_WORDS - 1


async def test_database_at_v4_has_fts_triggers_and_wal_settings(tmp_path):
    path = tmp_path / "m.db"
    SqliteVectorIndex(path).close()

    with sqlite3.connect(path) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_VERSION == 6
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert {
        "entries_fts",
        "entries_fts_insert",
        "entries_fts_update",
        "entries_fts_delete",
    } <= names


async def test_v2_database_is_filled_and_indexed_by_the_v3_step(tmp_path):
    path = tmp_path / "v2.db"
    index = SqliteVectorIndex(path)
    await index.upsert([fact("f1", "likes pineapple", profile_key="food")])
    index.close()
    with sqlite3.connect(path) as conn:  # rewind to a v2 database
        for trigger in ("insert", "update", "delete"):
            conn.execute(f"DROP TRIGGER entries_fts_{trigger}")
        conn.execute("DROP TABLE entries_fts")
        conn.execute("UPDATE entries SET content = '', tags = ''")
        conn.execute("PRAGMA user_version = 2")

    index = SqliteVectorIndex(path)
    hits = await index.hybrid_search("u1", "pineapple", (0.0, 1.0, 0.0), limit=3, embedder=EMB)
    index.close()

    assert [h.fts_rank for h in hits] == [1]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT content, tags FROM entries").fetchone() == (
            "likes pineapple",
            "fact food",
        )


async def test_fallback_scan_matches_the_vec_search(tmp_path):
    entries = [fact(f"f{i}", f"w{i}") for i in range(4)]
    vecs = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.5, 0.0, 1.0)]
    entries = [IndexEntry(e.item, v, EMB) for e, v in zip(entries, vecs, strict=True)]
    fast = SqliteVectorIndex(tmp_path / "a.db")
    slow = SqliteVectorIndex(tmp_path / "b.db", use_sqlite_vec=False)
    for index in (fast, slow):
        await index.upsert(entries)

    ask = {"vector": (1.0, 0.2, 0.0), "limit": 3, "embedder": EMB}
    a = await fast.search("u1", **ask)
    b = await slow.search("u1", **ask)

    assert [h.entry.id for h in a] == [h.entry.id for h in b]
    assert [h.score for h in a] == pytest.approx([h.score for h in b], abs=1e-5)
    fast.close()
    slow.close()


async def test_vectors_written_without_the_extension_are_rebuilt_on_next_open(tmp_path):
    path = tmp_path / "m.db"
    slow = SqliteVectorIndex(path, use_sqlite_vec=False)
    await slow.upsert([fact("f1", "a"), fact("f2", "b")])
    await slow.delete("u1", ["f2"])
    slow.close()

    fast = SqliteVectorIndex(path)
    hits = await fast.search("u1", (1.0, 0.0, 0.0), limit=5, embedder=EMB)
    fast.close()

    assert [h.entry.id for h in hits] == ["f1"]


async def test_missing_sqlite_vec_logs_a_warning_and_still_works(tmp_path, monkeypatch, caplog):
    def broken_load(conn):
        raise sqlite3.OperationalError("no extension")

    monkeypatch.setattr("sqlite_vec.load", broken_load)

    with caplog.at_level("WARNING"):
        index = SqliteVectorIndex(tmp_path / "m.db")
    await index.upsert([fact("f1", "pineapple")])
    hits = await index.hybrid_search("u1", "pineapple", (1.0, 0.0, 0.0), limit=2, embedder=EMB)
    index.close()

    assert "sqlite-vec unavailable" in caplog.text
    assert [h.entry.id for h in hits] == ["f1"]


async def test_vector_json_stays_the_source_of_truth(tmp_path):
    index = SqliteVectorIndex(tmp_path / "m.db")
    await index.upsert([fact("f1", "a")])
    index.close()

    with sqlite3.connect(tmp_path / "m.db") as conn:
        assert json.loads(conn.execute("SELECT vector_json FROM entries").fetchone()[0]) == [
            1.0,
            0.0,
            0.0,
        ]


def test_missing_fts5_is_a_hard_startup_error():
    class Conn:
        def execute(self, sql):
            return [("ENABLE_FTS3",)]

    with pytest.raises(PermanentAdapterError, match="FTS5"):
        sqlite_startup.require_fts5(Conn())  # type: ignore[arg-type]


def test_refused_wal_mode_is_a_warning(caplog):
    class Cursor:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

        def __iter__(self):
            return iter([("ENABLE_FTS5",)])

    class Conn:
        def execute(self, sql):
            if "journal_mode" in sql:
                return Cursor(("delete",))
            if sql.startswith("PRAGMA busy_timeout ="):
                return Cursor(None)
            if sql == "PRAGMA busy_timeout":
                return Cursor((sqlite_startup.BUSY_TIMEOUT_MS,))
            return Cursor(None)

    with caplog.at_level("WARNING"):
        sqlite_startup.configure_connection(Conn())  # type: ignore[arg-type]

    assert "WAL mode unavailable" in caplog.text


def test_a_rolled_back_first_write_at_a_new_dimension_can_be_retried(tmp_path):
    SqliteVectorIndex(tmp_path / "m.db").close()  # a database with the `entries` table
    conn = sqlite3.connect(tmp_path / "m.db", isolation_level=None)
    store = VecStore(conn)
    args = (1, 4, "u1", "fact", True, "[1.0, 0.0, 0.0, 0.0]")

    conn.execute("BEGIN")
    store.write(conn, *args)
    conn.execute("ROLLBACK")  # the table created in that transaction is gone too
    conn.execute("BEGIN")
    store.write(conn, *args)
    conn.execute("COMMIT")

    assert store.knn(conn, 4, args[-1], "u1", SearchFilter(), 3)[0][0] == 1
    conn.close()


async def test_only_every_word_keyword_hits_are_strict(tmp_path):
    index = SqliteVectorIndex(tmp_path / "m.db")
    await index.upsert([fact("f1", "likes green tea")])
    ask = {"limit": 3, "embedder": EMB}

    both = await index.hybrid_search("u1", "green tea", (0.0, 1.0, 0.0), **ask)
    one = await index.hybrid_search("u1", "green coffee", (0.0, 1.0, 0.0), **ask)
    index.close()

    assert [(h.fts_rank, h.fts_strict) for h in both] == [(1, True)]
    assert [(h.fts_rank, h.fts_strict) for h in one] == [(1, False)]


async def test_v3_database_gets_the_narrow_update_trigger_and_touch_skips_fts(tmp_path):
    path = tmp_path / "v3.db"
    index = SqliteVectorIndex(path)
    await index.upsert([fact("f1", "likes pineapple")])
    index.close()
    with sqlite3.connect(path) as conn:  # rewind to v3: the update trigger fired on any update
        conn.execute("DROP TRIGGER entries_fts_update")
        conn.execute(
            "CREATE TRIGGER entries_fts_update AFTER UPDATE ON entries BEGIN "
            "INSERT INTO entries_fts(entries_fts, rowid, content, tags) "
            "VALUES ('delete', old.rowid, old.content, old.tags); "
            "INSERT INTO entries_fts(rowid, content, tags) "
            "VALUES (new.rowid, new.content, new.tags); END"
        )
        conn.execute("PRAGMA user_version = 3")

    index = SqliteVectorIndex(path)
    await index.touch("u1", ["f1"], datetime(2026, 2, 1, tzinfo=UTC))
    hits = await index.hybrid_search("u1", "pineapple", (1.0, 0.0, 0.0), limit=3, embedder=EMB)
    index.close()

    with sqlite3.connect(path) as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'entries_fts_update'")
        assert "UPDATE OF content, tags" in sql.fetchone()[0]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_VERSION
    assert [h.entry.id for h in hits] == ["f1"]
