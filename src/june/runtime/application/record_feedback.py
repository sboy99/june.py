"""Records Feedback signals for Turns and applies their effects (SHIP-522, ADR 0034).

One signal row per reaction. Effects are best effort: thumbs move the importance of the
records recalled for the Turn, every kind but thumbs-up counts as a failure of the Skill
loaded for it (per user), and a correction or thumbs-down schedules a fresh extraction so the
Extractor sees it. A thumb is idempotent per Turn: repeating the same kind changes nothing,
the opposite kind reverts the earlier effects first. A failing effect is logged and never
reaches the caller.
"""

import asyncio
from collections.abc import Awaitable
from dataclasses import replace

from june.conversation import Session, SessionStore, Turn
from june.memory import (
    FeedbackKind,
    FeedbackRecorder,
    FeedbackSignal,
    IndexEntry,
    SkillStatsStore,
    VectorIndex,
)
from june.memory.domain import (
    EXPLICIT_KINDS,
    EXTRACTION_KINDS,
    IMPORTANCE_STEP,
    THUMBS_KINDS,
    bound_note,
    clamp_importance,
    detect_implicit,
    is_correction,
    is_unresolved,
)
from june.observability import get_logger
from june.runtime.application.turn_extraction import TurnExtraction
from june.runtime.domain import TurnContext
from june.runtime.ports import TurnContextStore
from june.shared import Clock, DomainError, IdGenerator

UNKNOWN_SESSION_MESSAGE = "unknown session"
UNKNOWN_TURN_MESSAGE = "unknown turn"
NO_TURN_MESSAGE = "no answered turn to give feedback on"
NOT_EXPLICIT_MESSAGE = "only explicit feedback can be recorded"
MAX_EXTRACTED_KEYS = 10_000
_log = get_logger(__name__)


class RecordFeedback:
    """Validates, stores and applies Feedback signals; the entry point for every interface."""

    def __init__(
        self,
        *,
        sessions: SessionStore,
        recorder: FeedbackRecorder,
        contexts: TurnContextStore,
        index: VectorIndex,
        stats: SkillStatsStore,
        clock: Clock,
        ids: IdGenerator,
        extraction: TurnExtraction | None = None,
    ) -> None:
        self._sessions = sessions
        self._recorder = recorder
        self._contexts = contexts
        self._index = index
        self._stats = stats
        self._clock = clock
        self._ids = ids
        self._extraction = extraction
        self._tasks: set[asyncio.Task[None]] = set()
        self._thumbs_lock = asyncio.Lock()
        self._extracted: set[tuple[str, str, FeedbackKind]] = set()

    async def record(
        self,
        user_id: str,
        session_id: str,
        kind: FeedbackKind,
        turn_id: str | None = None,
        note: str | None = None,
    ) -> FeedbackSignal:
        """Store an explicit signal for `turn_id` (default: the last Turn of the Session).

        A repeated thumb of the same kind returns the stored signal and does nothing else.
        Raises `DomainError` for an implicit kind, a Session that is not the user's or a Turn
        it does not hold.
        """
        if kind not in EXPLICIT_KINDS:
            raise DomainError(NOT_EXPLICIT_MESSAGE)
        session = await self._sessions.get(session_id)
        if session is None or session.user_id != user_id:
            raise DomainError(UNKNOWN_SESSION_MESSAGE)
        turn = _find_turn(session, turn_id)
        if kind in THUMBS_KINDS:
            async with self._thumbs_lock:
                repeated = await self._replace_thumb(session, turn, kind)
                if repeated is not None:
                    return repeated
                signal = await self._store(session, turn, kind, note)
        else:
            signal = await self._store(session, turn, kind, note)
        self._schedule_extraction(session, turn, kind)
        return signal

    async def _replace_thumb(
        self, session: Session, turn: Turn, kind: FeedbackKind
    ) -> FeedbackSignal | None:
        """The stored thumb when it already has `kind`; else revert the opposite one."""
        stored = await self._recorder.list_for_turn(session.user_id, session.id, turn.id)
        thumbs = [s for s in stored if s.kind in THUMBS_KINDS]
        if not thumbs:
            return None
        latest = thumbs[-1]
        if latest.kind is kind:
            return latest
        await self._revert_effects(latest)
        return None

    def _schedule_extraction(self, session: Session, turn: Turn, kind: FeedbackKind) -> None:
        key = (session.id, turn.id, kind)
        if self._extraction is None or kind not in EXTRACTION_KINDS or key in self._extracted:
            return
        self._extraction.schedule(
            session.user_id, session.id, turn.user_message, turn.reply, turn_id=turn.id
        )
        if len(self._extracted) >= MAX_EXTRACTED_KEYS:
            self._extracted.clear()
        self._extracted.add(key)

    async def observe(self, before: Session, new_turn: Turn) -> None:
        """Record the implicit signals the new Turn shows; `before` lacks `new_turn`.

        Re-ask and rephrase attach to the earlier Turn that was answered badly; a correction
        attaches to the new Turn, whose extraction then sees it.
        """
        try:
            await self._observe(before, new_turn)
        except Exception:
            _log.exception("implicit feedback detection failed")

    async def _observe(self, before: Session, new_turn: Turn) -> None:
        detected = detect_implicit([t.user_message for t in before.turns], new_turn.user_message)
        if detected is not None:
            kind, position = detected
            await self._store(before, before.turns[position], kind, None)
        if before.turns and is_correction(new_turn.user_message):
            note = bound_note(new_turn.user_message)
            await self._store(before.with_turn(new_turn), new_turn, FeedbackKind.CORRECTION, note)

    def schedule_abandon(self, session: Session) -> None:
        """Record `abandon` in the background when the Session ends on an unresolved Turn."""
        if not session.turns or not is_unresolved(session.turns[-1].user_message):
            return
        task = asyncio.get_running_loop().create_task(self._abandon(session, session.turns[-1]))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _abandon(self, session: Session, turn: Turn) -> None:
        try:
            existing = await self._recorder.list_for_turn(session.user_id, session.id, turn.id)
            if any(s.kind in EXPLICIT_KINDS for s in existing):
                return
            await self._store(session, turn, FeedbackKind.ABANDON, None)
        except Exception:
            _log.exception("abandon feedback failed")

    async def _store(
        self, session: Session, turn: Turn, kind: FeedbackKind, note: str | None
    ) -> FeedbackSignal:
        signal = FeedbackSignal(
            id=self._ids.new_id(),
            kind=kind,
            user_id=session.user_id,
            session_id=session.id,
            turn_id=turn.id,
            created_at=self._clock.now(),
            note=None if note is None else bound_note(note),
        )
        await self._recorder.record(signal)
        await self._apply_effects(signal)
        return signal

    async def _apply_effects(self, signal: FeedbackSignal) -> None:
        context = self._contexts.get(signal.session_id, signal.turn_id)
        if context is None:
            return
        await self._guarded("skill stats", self._count_skill(signal, context))
        if signal.kind in THUMBS_KINDS:
            await self._guarded("importance", self._move_importance(signal, context))

    async def _revert_effects(self, signal: FeedbackSignal) -> None:
        context = self._contexts.get(signal.session_id, signal.turn_id)
        if context is None:
            return
        await self._guarded("skill stats", self._uncount_skill(signal, context))
        await self._guarded("importance", self._move_importance(signal, context, undo=True))

    async def _guarded(self, label: str, work: Awaitable[None]) -> None:
        try:
            await work
        except Exception:
            _log.exception("feedback effect failed: %s", label)

    async def _count_skill(self, signal: FeedbackSignal, context: TurnContext) -> None:
        if context.loaded_skill is not None:
            await self._stats.record_outcome(
                signal.user_id, context.loaded_skill, signal.kind is FeedbackKind.THUMBS_UP
            )

    async def _uncount_skill(self, signal: FeedbackSignal, context: TurnContext) -> None:
        if context.loaded_skill is not None:
            await self._stats.revert_outcome(
                signal.user_id, context.loaded_skill, signal.kind is FeedbackKind.THUMBS_UP
            )

    async def _move_importance(
        self, signal: FeedbackSignal, context: TurnContext, *, undo: bool = False
    ) -> None:
        delta = IMPORTANCE_STEP if signal.kind is FeedbackKind.THUMBS_UP else -IMPORTANCE_STEP
        delta = -delta if undo else delta
        for record_id in context.recalled_ids:
            await self._guarded("importance", self._move_one(signal.user_id, record_id, delta))

    async def _move_one(self, user_id: str, record_id: str, delta: float) -> None:
        entry = await self._index.get(user_id, record_id)
        if entry is None:
            return
        item = replace(entry.item, importance=clamp_importance(entry.item.importance, delta))
        await self._index.upsert([IndexEntry(item, entry.vector, entry.embedder)])


def _find_turn(session: Session, turn_id: str | None) -> Turn:
    if turn_id is None:
        if not session.turns:
            raise DomainError(NO_TURN_MESSAGE)
        return session.turns[-1]
    for turn in session.turns:
        if turn.id == turn_id:
            return turn
    raise DomainError(UNKNOWN_TURN_MESSAGE)
