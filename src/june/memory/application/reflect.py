"""Use case that reflects on a user's pending Episodes (ADR 0035, replaces Consolidate).

One `Reflector` call per batch proposes Facts, Lessons, user model updates and trajectory
candidates. The output is untrusted: secrets are skipped, every record goes through Gate 3
(`RememberFact` checks, `MemoryRouter` sanitizes) with the batch's newest Episode as its
`source_episode`, and trajectory candidates (secrets dropped, summaries sanitized) only go to the
`TrajectorySink`, never to skills.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace

from june.memory.application.remember import RememberFact
from june.memory.application.route import MemoryRouter
from june.memory.domain import (
    DEFAULT_IMPORTANCE,
    USER_MODEL_KEYS,
    Episode,
    EpisodeStatus,
    Fact,
    FactCandidate,
    FeedbackSignal,
    LessonCandidate,
    MemoryCandidate,
    MemoryType,
    Reflection,
    TrajectoryCandidate,
    UserModelCandidate,
    normalize_text,
)
from june.memory.ports import (
    FeedbackRecorder,
    IndexEntry,
    Reflector,
    SearchFilter,
    TrajectorySink,
    VectorIndex,
    WriteGuard,
)
from june.observability import get_logger
from june.observability.redaction import redact_text
from june.shared import AdapterError, DomainError, SafetyDenied
from june.shared.helpers import require_text

REFLECTION_SOURCE = "reflection"
LESSON_IMPORTANCE = 0.7
USER_MODEL_IMPORTANCE = 0.7
_PENDING_EPISODES = SearchFilter(kind="episode", episode_status=EpisodeStatus.PENDING)
_ACTIVE_FACTS = SearchFilter(kind="fact", active_only=True)
MAX_KNOWN_RECORDS = 100
MAX_LESSON_WINDOW = 200
MAX_SIGNALS = 50
MAX_BATCH_CHARS = 8000
# Per-episode formatting a reflector adds around each summary (bullet and newline).
EPISODE_OVERHEAD_CHARS = 3
_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ReflectionResult:
    """What one reflection run did; candidates that were secret, denied or known are skipped.

    `facts_skipped` counts the skipped candidates of every kind.
    """

    episodes_consolidated: int
    facts_stored: int
    facts_skipped: int
    lessons_stored: int = 0
    user_model_updates: int = 0
    trajectories_offered: int = 0

    def plus(self, other: "ReflectionResult") -> "ReflectionResult":
        return ReflectionResult(
            self.episodes_consolidated + other.episodes_consolidated,
            self.facts_stored + other.facts_stored,
            self.facts_skipped + other.facts_skipped,
            self.lessons_stored + other.lessons_stored,
            self.user_model_updates + other.user_model_updates,
            self.trajectories_offered + other.trajectories_offered,
        )


EMPTY_RESULT = ReflectionResult(0, 0, 0)


def contains_secret(text: str) -> bool:
    """Whether the text holds a secret-shaped substring (same patterns as log redaction)."""
    return redact_text(text) != text


@dataclass(frozen=True, slots=True)
class _Batch:
    """What one batch needs while its outputs are stored; `fact_ids` are the active Facts."""

    user_id: str
    origin: Episode
    fact_ids: set[str]
    lesson_texts: set[str]


class Reflect:
    """Reflect on a user's pending Episodes, then mark them consolidated.

    Runs are serialized per user by an in-process lock; a second concurrent call for the same
    user returns an empty result at once. Pending Episodes are split into batches whose
    summaries fit `max_batch_chars`. Each batch is marked consolidated only after all its
    outputs are stored: a failure leaves that batch and every later one pending, keeps earlier
    batches, and a rerun dedupes by fact text, Profile key, normalized lesson text and trajectory.
    Lesson Episodes are the output of reflection and are never reflected on again.
    """

    def __init__(
        self,
        index: VectorIndex,
        reflector: Reflector,
        remember_fact: RememberFact,
        router: MemoryRouter,
        sink: TrajectorySink,
        feedback: FeedbackRecorder,
        guard: WriteGuard,
        max_batch_chars: int = MAX_BATCH_CHARS,
    ) -> None:
        if max_batch_chars < 1:
            raise DomainError("max_batch_chars must be at least 1")
        self._index = index
        self._reflector = reflector
        self._remember_fact = remember_fact
        self._router = router
        self._sink = sink
        self._feedback = feedback
        self._guard = guard
        self._max_batch_chars = max_batch_chars
        self._locks: dict[str, asyncio.Lock] = {}

    async def pending_count(self, user_id: str) -> int:
        """How many of the user's Episodes still wait for reflection."""
        require_text(user_id, "user id")
        return len(_reflectable(await self._index.list(user_id, _PENDING_EPISODES)))

    async def execute(self, user_id: str) -> ReflectionResult:
        require_text(user_id, "user id")
        lock = self._locks.setdefault(user_id, asyncio.Lock())
        if lock.locked():
            return EMPTY_RESULT
        async with lock:
            return await self._reflect(user_id)

    async def _reflect(self, user_id: str) -> ReflectionResult:
        pending = await self._index.list(user_id, _PENDING_EPISODES)
        lesson_episodes = _newest_lessons(pending)
        lesson_texts = {normalize_text(episode.summary) for episode in lesson_episodes}
        result = EMPTY_RESULT
        for batch in _batches(_reflectable(pending), self._max_batch_chars):
            result = result.plus(
                await self._reflect_batch(user_id, batch, lesson_episodes, lesson_texts)
            )
        return result

    async def _reflect_batch(
        self,
        user_id: str,
        batch: Sequence[IndexEntry],
        lesson_episodes: Sequence[Episode],
        lesson_texts: set[str],
    ) -> ReflectionResult:
        episodes = [entry.item for entry in batch if isinstance(entry.item, Episode)]
        active = await self._index.list(user_id, _ACTIVE_FACTS)
        known = _newest_records(active, lesson_episodes)
        signals = await self._signals(user_id, episodes)
        reflection = await self._reflector.reflect(episodes, known, signals)
        state = _Batch(
            user_id, _newest_episode(episodes), {entry.id for entry in active}, lesson_texts
        )
        result = await self._store(state, reflection)
        offered = await self._offer(user_id, reflection.trajectories, episodes)
        await self._index.upsert([_consolidated(entry) for entry in batch])
        return replace(result, episodes_consolidated=len(batch), trajectories_offered=offered)

    async def _signals(self, user_id: str, episodes: Sequence[Episode]) -> list[FeedbackSignal]:
        """Feedback signals of the batch's Sessions; a store failure only loses the context."""
        signals: list[FeedbackSignal] = []
        for session_id in sorted({episode.session_id for episode in episodes}):
            try:
                signals.extend(await self._feedback.list_for_session(user_id, session_id))
            except AdapterError as exc:
                _log.warning("reflect could not read feedback signals: %s", exc.code)
        return signals[-MAX_SIGNALS:]

    async def _store(self, state: _Batch, reflection: Reflection) -> ReflectionResult:
        facts = await _tally(self._store_fact, state, reflection.facts)
        lessons = await _tally(self._store_lesson, state, reflection.lessons)
        updates = await _tally(self._store_user_model, state, reflection.user_model)
        skipped = facts[1] + lessons[1] + updates[1]
        return ReflectionResult(0, facts[0], skipped, lessons[0], updates[0])

    async def _store_fact(self, state: _Batch, candidate: FactCandidate) -> bool:
        key = None if candidate.profile_key in USER_MODEL_KEYS else candidate.profile_key
        return await self._remember(state, candidate.text, key, MemoryType.FACT, DEFAULT_IMPORTANCE)

    async def _store_user_model(self, state: _Batch, candidate: UserModelCandidate) -> bool:
        return await self._remember(
            state, candidate.text, candidate.key, MemoryType.PREFERENCE, USER_MODEL_IMPORTANCE
        )

    async def _remember(
        self,
        state: _Batch,
        text: str,
        profile_key: str | None,
        memory_type: MemoryType,
        importance: float,
    ) -> bool:
        """Store a Fact through `RememberFact`; True when it is new, False when skipped."""
        if contains_secret(text):
            return False
        try:
            fact = await self._remember_fact.execute(
                state.user_id,
                text,
                REFLECTION_SOURCE,
                profile_key,
                session_id=state.origin.session_id,
                type=memory_type,
                importance=importance,
                source_episode=state.origin.id,
            )
        except SafetyDenied:
            return False
        if fact.id in state.fact_ids:
            return False
        state.fact_ids.add(fact.id)
        return True

    async def _store_lesson(self, state: _Batch, candidate: LessonCandidate) -> bool:
        normalized = normalize_text(candidate.text)
        if contains_secret(candidate.text) or normalized in state.lesson_texts:
            return False
        try:
            await self._router.execute(
                MemoryCandidate(
                    state.user_id,
                    candidate.text,
                    MemoryType.LESSON,
                    state.origin.session_id,
                    importance=LESSON_IMPORTANCE,
                    source=REFLECTION_SOURCE,
                    source_episode=state.origin.id,
                )
            )
        except SafetyDenied:
            return False
        state.lesson_texts.add(normalized)
        return True

    async def _offer(
        self, user_id: str, candidates: Sequence[TrajectoryCandidate], episodes: Sequence[Episode]
    ) -> int:
        sources = tuple(episode.id for episode in episodes)
        clean: list[TrajectoryCandidate] = []
        for candidate in candidates:
            summary = await self._clean_summary(candidate.summary)
            if summary is not None:
                clean.append(replace(candidate, summary=summary, source_episodes=sources))
        if clean:
            await self._sink.offer(user_id, clean)
        return len(clean)

    async def _clean_summary(self, summary: str) -> str | None:
        """The summary through Gate 3, or None when it holds a secret or is denied."""
        if contains_secret(summary):
            return None
        try:
            return await self._guard.sanitize(summary)
        except SafetyDenied:
            return None


async def _tally[T](
    store: Callable[[_Batch, T], Awaitable[bool]], state: _Batch, items: Sequence[T]
) -> tuple[int, int]:
    """(stored, skipped) counts after storing each item."""
    stored = 0
    for item in items:
        stored += await store(state, item)
    return stored, len(items) - stored


def _reflectable(entries: Sequence[IndexEntry]) -> list[IndexEntry]:
    """Pending entries to reflect on: Lesson Episodes are reflection output, not input."""
    return [
        entry
        for entry in entries
        if isinstance(entry.item, Episode) and entry.item.type is not MemoryType.LESSON
    ]


def _newest_lessons(entries: Sequence[IndexEntry]) -> list[Episode]:
    """The newest `MAX_LESSON_WINDOW` pending Lesson Episodes, newest first."""
    lessons = [
        entry.item
        for entry in entries
        if isinstance(entry.item, Episode) and entry.item.type is MemoryType.LESSON
    ]
    lessons.sort(key=lambda episode: (episode.created_at, episode.id), reverse=True)
    return lessons[:MAX_LESSON_WINDOW]


def _batches(entries: Sequence[IndexEntry], limit: int) -> list[list[IndexEntry]]:
    """Group entries in order; a batch holds up to `limit` chars, and at least one entry."""
    batches: list[list[IndexEntry]] = []
    size = 0
    for entry in entries:
        item = entry.item
        length = len(item.summary) + EPISODE_OVERHEAD_CHARS if isinstance(item, Episode) else 0
        if batches and size + length <= limit:
            batches[-1].append(entry)
            size += length
        else:
            batches.append([entry])
            size = length
    return batches


def _newest_episode(episodes: Sequence[Episode]) -> Episode:
    """The newest Episode of a batch: the records made from it belong to its Session."""
    return max(episodes, key=lambda episode: (episode.created_at, episode.id))


def _newest_records(
    entries: Sequence[IndexEntry], lessons: Sequence[Episode]
) -> list[Fact | Episode]:
    records: list[Fact | Episode] = [
        entry.item for entry in entries if isinstance(entry.item, Fact)
    ]
    records.extend(lessons)
    records.sort(key=lambda record: record.created_at, reverse=True)
    return records[:MAX_KNOWN_RECORDS]


def _consolidated(entry: IndexEntry) -> IndexEntry:
    episode = entry.item
    assert isinstance(episode, Episode)
    return replace(entry, item=episode.mark_consolidated())
