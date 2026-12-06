"""SQLite `FeedbackRecorder` and `SkillStatsStore` in the memory database (ADR 0026, ADR 0034).

The tables are created by the index migration (version 6) and, idempotently, here, so either
side may open the file first. One connection with a lock, work in a worker thread.
"""

import asyncio
import sqlite3
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from june.memory.adapters.sqlite_feedback_schema import ensure_feedback_tables
from june.memory.adapters.sqlite_startup import configure_connection
from june.memory.domain import FeedbackKind, FeedbackSignal, SkillStats
from june.shared import (
    AdapterError,
    DomainError,
    PermanentAdapterError,
    TransientAdapterError,
)
from june.shared.helpers import require_adapter_text

_BUSY_MARKERS = ("locked", "busy")
_COLUMNS = "id, user_id, session_id, turn_id, episode_id, kind, note, created_at"
_ORDER = "ORDER BY created_at, id"


def _translate(exc: sqlite3.Error) -> AdapterError:
    text = f"sqlite feedback store failed: {type(exc).__name__}"
    if isinstance(exc, sqlite3.OperationalError) and any(
        marker in str(exc).lower() for marker in _BUSY_MARKERS
    ):
        return TransientAdapterError(text, cause=exc)
    return PermanentAdapterError(text, cause=exc)


def _signal(row: sqlite3.Row) -> FeedbackSignal:
    try:
        return FeedbackSignal(
            id=row["id"],
            kind=FeedbackKind(row["kind"]),
            user_id=row["user_id"],
            session_id=row["session_id"],
            turn_id=row["turn_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            episode_id=row["episode_id"],
            note=row["note"],
        )
    except (ValueError, DomainError) as exc:
        raise PermanentAdapterError("stored feedback signal is corrupt", cause=exc) from exc


class _SqliteBase:
    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            configure_connection(self._conn)
            ensure_feedback_tables(self._conn)
        except sqlite3.Error as exc:
            raise _translate(exc) from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    async def _run[T](self, work: Callable[[sqlite3.Connection], T]) -> T:
        return await asyncio.to_thread(self._run_locked, work)

    def _run_locked[T](self, work: Callable[[sqlite3.Connection], T]) -> T:
        with self._lock:
            try:
                with self._conn:
                    return work(self._conn)
            except sqlite3.Error as exc:
                raise _translate(exc) from exc


class SqliteFeedbackRecorder(_SqliteBase):
    async def record(self, signal: FeedbackSignal) -> None:
        params = (
            signal.id,
            signal.user_id,
            signal.session_id,
            signal.turn_id,
            signal.episode_id,
            signal.kind.value,
            signal.note,
            signal.created_at.isoformat(),
        )
        await self._run(
            lambda conn: conn.execute(
                f"INSERT OR REPLACE INTO feedback_signals ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?)",
                params,
            )
        )

    async def list_for_turn(
        self, user_id: str, session_id: str, turn_id: str
    ) -> list[FeedbackSignal]:
        for value, label in (
            (user_id, "user id"),
            (session_id, "session id"),
            (turn_id, "turn id"),
        ):
            require_adapter_text(value, label)
        query = (
            f"SELECT {_COLUMNS} FROM feedback_signals "
            f"WHERE user_id = ? AND session_id = ? AND turn_id = ? {_ORDER}"
        )
        return await self._run(
            lambda conn: [_signal(r) for r in conn.execute(query, (user_id, session_id, turn_id))]
        )

    async def list_for_session(self, user_id: str, session_id: str) -> list[FeedbackSignal]:
        require_adapter_text(user_id, "user id")
        require_adapter_text(session_id, "session id")
        query = (
            f"SELECT {_COLUMNS} FROM feedback_signals WHERE user_id = ? AND session_id = ? {_ORDER}"
        )
        return await self._run(
            lambda conn: [_signal(r) for r in conn.execute(query, (user_id, session_id))]
        )


class SqliteSkillStatsStore(_SqliteBase):
    async def record_outcome(self, user_id: str, skill_name: str, success: bool) -> None:
        _require_names(user_id, skill_name)
        await self._run(
            lambda conn: conn.execute(
                "INSERT INTO skill_stats (user_id, skill_name, uses, successes) "
                "VALUES (?, ?, 1, ?) ON CONFLICT (user_id, skill_name) DO UPDATE SET "
                "uses = uses + 1, successes = successes + excluded.successes",
                (user_id, skill_name, int(success)),
            )
        )

    async def revert_outcome(self, user_id: str, skill_name: str, success: bool) -> None:
        _require_names(user_id, skill_name)
        await self._run(
            lambda conn: conn.execute(
                "UPDATE skill_stats SET uses = MAX(0, uses - 1), "
                "successes = MAX(0, successes - ?) WHERE user_id = ? AND skill_name = ?",
                (int(success), user_id, skill_name),
            )
        )

    async def get(self, user_id: str, skill_name: str) -> SkillStats:
        _require_names(user_id, skill_name)

        def read(conn: sqlite3.Connection) -> SkillStats:
            row = conn.execute(
                "SELECT uses, successes FROM skill_stats WHERE user_id = ? AND skill_name = ?",
                (user_id, skill_name),
            ).fetchone()
            return SkillStats() if row is None else SkillStats(row["uses"], row["successes"])

        return await self._run(read)


def _require_names(user_id: str, skill_name: str) -> None:
    require_adapter_text(user_id, "user id")
    require_adapter_text(skill_name, "skill name")
