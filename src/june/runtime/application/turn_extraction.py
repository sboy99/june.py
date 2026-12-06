"""Background memory extraction after an answered Turn, off the reply path.

`schedule` creates a task and returns at once. Tasks of one user run one after another, so
two Turns never extract concurrently for the same user. A failure is logged and never
reaches the caller. Only the user message and the reply are passed on, never tool results.
At most `MAX_QUEUED_PER_USER` tasks of one user wait; beyond that the oldest waiting one is
dropped and logged. Per-user locks are removed when the user has no task left.
"""

import asyncio
from collections.abc import Sequence
from typing import Protocol

from june.memory import ExtractionResult, FeedbackRecorder, FeedbackSignal
from june.observability import ensure_trace, get_logger
from june.shared import AgentError, IdGenerator

MAX_QUEUED_PER_USER = 3
_log = get_logger(__name__)


class TurnExtracting(Protocol):
    """Matches `MemoryExtractor`: decide what to remember from one exchange."""

    async def execute(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        reply: str,
        signals: Sequence[FeedbackSignal] = (),
    ) -> ExtractionResult: ...


class TurnExtraction:
    """Runs a `TurnExtracting` in the background, one task per user at a time."""

    def __init__(
        self,
        extractor: TurnExtracting,
        ids: IdGenerator | None = None,
        feedback: FeedbackRecorder | None = None,
    ) -> None:
        self._extractor = extractor
        self._ids = ids
        self._feedback = feedback
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._waiting: dict[str, list[asyncio.Task[None]]] = {}
        self._pending: dict[str, int] = {}

    def schedule(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        reply: str,
        turn_id: str | None = None,
    ) -> None:
        """Start the extraction for one answered Turn and return immediately.

        With a `turn_id` and a feedback recorder, the Turn's Feedback signals are passed on.
        """
        task = asyncio.get_running_loop().create_task(
            self._run(user_id, session_id, user_message, reply, turn_id)
        )
        self._tasks.add(task)
        self._pending[user_id] = self._pending.get(user_id, 0) + 1
        waiting = self._waiting.setdefault(user_id, [])
        waiting.append(task)
        if len(waiting) > MAX_QUEUED_PER_USER:
            waiting.pop(0).cancel()
            _log.warning(
                "turn extraction dropped the oldest queued task",
                extra={"limit": MAX_QUEUED_PER_USER},
            )
        task.add_done_callback(lambda done: self._finish(user_id, done))

    def _finish(self, user_id: str, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        waiting = self._waiting.get(user_id, [])
        if task in waiting:
            waiting.remove(task)
        self._pending[user_id] -= 1
        if self._pending[user_id] == 0:
            del self._pending[user_id], self._waiting[user_id]
            self._locks.pop(user_id, None)

    def _started(self, user_id: str) -> None:
        current = asyncio.current_task()
        waiting = self._waiting.get(user_id, [])
        if current in waiting:
            waiting.remove(current)

    async def drain(self) -> None:
        """Wait for all scheduled extractions to finish."""
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _signals(
        self, user_id: str, session_id: str, turn_id: str | None
    ) -> list[FeedbackSignal]:
        """The Turn's signals; a failed lookup is logged and gives none."""
        if turn_id is None or self._feedback is None:
            return []
        try:
            return await self._feedback.list_for_turn(user_id, session_id, turn_id)
        except Exception:
            _log.exception("feedback lookup for extraction failed")
            return []

    async def _run(
        self, user_id: str, session_id: str, user_message: str, reply: str, turn_id: str | None
    ) -> None:
        lock = self._locks.setdefault(user_id, asyncio.Lock())
        with ensure_trace(self._ids):
            async with lock:
                self._started(user_id)
                try:
                    signals = await self._signals(user_id, session_id, turn_id)
                    await self._extractor.execute(
                        user_id, session_id, user_message, reply, signals=signals
                    )
                except AgentError as exc:
                    _log.warning("turn extraction failed: %s", exc.code)
                except Exception:
                    _log.exception("turn extraction raised an unexpected exception")
