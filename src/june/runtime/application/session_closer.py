"""Session closer: memory work when a Session ends, off the reply path.

`end_session` schedules a background task and returns at once. The task stores
the transcript as a pending Episode and, once a user has at least N pending
Episodes, runs Reflection outside the per-user lock (storing the next Episode
never waits for a model call; one Reflection runs per user at a time). The
count is read from the index, so it survives restarts. A failed Reflection is
retried only after a per-user cooldown that doubles with each consecutive failure
(a permanent adapter error waits the longest), so a broken model endpoint is not
called on every ended Session.
Failures are logged and never reach the caller.
"""

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from june.conversation import Session
from june.memory import Episode, ReflectionResult, TranscriptTurn
from june.observability import ensure_trace, get_logger
from june.shared import AgentError, DomainError, IdGenerator, PermanentAdapterError

DEFAULT_EVERY_N_EPISODES = 3
TRANSIENT_BACKOFF_BASE_SECONDS = 30.0
BACKOFF_MAX_SECONDS = 3600.0
MAX_DOUBLINGS = 20

_log = get_logger(__name__)


class ConversationRemembering(Protocol):
    """Matches `RememberConversation`: store a transcript as a pending Episode."""

    async def execute(
        self, user_id: str, turns: Sequence[TranscriptTurn], *, session_id: str
    ) -> Episode: ...


class Reflecting(Protocol):
    """Matches `Reflect`: reflect on a user's pending Episodes."""

    async def execute(self, user_id: str) -> ReflectionResult: ...

    async def pending_count(self, user_id: str) -> int: ...


def _transcript(session: Session) -> list[TranscriptTurn]:
    return [
        part
        for turn in session.turns
        for part in (
            TranscriptTurn("user", turn.user_message),
            TranscriptTurn("assistant", turn.reply),
        )
    ]


class SessionCloser:
    """Stores ended Sessions as Episodes and triggers Reflection at N pending Episodes."""

    def __init__(
        self,
        remember_conversation: ConversationRemembering,
        reflect: Reflecting,
        every_n_episodes: int = DEFAULT_EVERY_N_EPISODES,
        clock: Callable[[], float] = time.monotonic,
        ids: IdGenerator | None = None,
    ) -> None:
        if every_n_episodes < 1:
            raise DomainError("every_n_episodes must be at least 1")
        self._remember = remember_conversation
        self._reflect = reflect
        self._every_n = every_n_episodes
        self._clock = clock
        self._ids = ids
        self._reflecting: set[str] = set()
        self._failures: dict[str, int] = {}
        self._retry_at: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def end_session(self, session: Session) -> None:
        """Schedule the memory work for `session` and return immediately."""
        if not session.turns:
            return
        task = asyncio.get_running_loop().create_task(self._close_traced(session))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for all scheduled work to finish."""
        while self._tasks:
            await asyncio.gather(*self._tasks)

    async def _close_traced(self, session: Session) -> None:
        with ensure_trace(self._ids):
            await self._close(session)

    async def _close(self, session: Session) -> None:
        lock = self._locks.setdefault(session.user_id, asyncio.Lock())
        async with lock:
            stored = await self._store_episode(session)
        if stored:
            await self._reflect_if_due(session.user_id)

    async def _store_episode(self, session: Session) -> bool:
        try:
            await self._remember.execute(
                session.user_id, _transcript(session), session_id=session.id
            )
        except AgentError as exc:
            _log.warning("session close failed: %s", exc.code)
            return False
        except Exception:
            _log.exception("session close raised an unexpected exception")
            return False
        return True

    async def _reflect_if_due(self, user_id: str) -> None:
        if user_id in self._reflecting or self._clock() < self._retry_at.get(user_id, 0.0):
            return
        self._reflecting.add(user_id)
        try:
            if await self._reflect.pending_count(user_id) < self._every_n:
                return
            await self._reflect.execute(user_id)
        except AgentError as exc:
            _log.warning("reflection failed: %s", exc.code)
            self._back_off(user_id, permanent=isinstance(exc, PermanentAdapterError))
        except Exception:
            _log.exception("reflection raised an unexpected exception")
            self._back_off(user_id, permanent=False)
        else:
            self._failures.pop(user_id, None)
            self._retry_at.pop(user_id, None)
        finally:
            self._reflecting.discard(user_id)

    def _back_off(self, user_id: str, *, permanent: bool) -> None:
        failures = self._failures.get(user_id, 0) + 1
        self._failures[user_id] = failures
        delay = BACKOFF_MAX_SECONDS
        if not permanent:
            doublings = min(failures - 1, MAX_DOUBLINGS)
            delay = min(TRANSIENT_BACKOFF_BASE_SECONDS * 2**doublings, BACKOFF_MAX_SECONDS)
        self._retry_at[user_id] = self._clock() + delay
