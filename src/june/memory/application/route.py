"""Use case that sanitizes a candidate and sends it to a store by its Memory type."""

from june.memory.application.remember import RememberEpisode, RememberFact
from june.memory.domain import EventKind, MemoryCandidate, MemoryType, RoutedMemory, StoreName
from june.memory.domain.record import UNIT_MAX, UNIT_MIN, require_range
from june.memory.ports import AffectStore, WriteGuard
from june.observability import content_digest, get_logger

_log = get_logger(__name__)
_SEMANTIC_TYPES = frozenset({MemoryType.FACT, MemoryType.PREFERENCE})


class MemoryRouter:
    """Gate 3 routing: redact secrets (denying poisoning), then store by Memory type.

    event and lesson go to episodic; fact and preference go to semantic at or above the
    Importance threshold and to episodic below it. A relationship_event is saved as a pending
    Episode first, then recorded in the affect store with that Episode as its source; one
    without a valid event kind is dropped and logged.
    """

    def __init__(
        self,
        guard: WriteGuard,
        remember_fact: RememberFact,
        remember_episode: RememberEpisode,
        affect: AffectStore,
        *,
        importance_threshold: float,
    ) -> None:
        require_range(importance_threshold, "importance threshold", UNIT_MIN, UNIT_MAX)
        self._guard = guard
        self._remember_fact = remember_fact
        self._remember_episode = remember_episode
        self._affect = affect
        self._threshold = importance_threshold

    async def execute(self, candidate: MemoryCandidate) -> RoutedMemory:
        text = await self._guard.sanitize(candidate.text)
        store = self._choose_store(candidate)
        if store == "dropped":
            return self._dropped(candidate)
        record_id = await self._store(store, candidate, text)
        routed = RoutedMemory(store, candidate.type, candidate.importance, record_id)
        _log.info(
            "memory.route",
            extra={
                "memory_type": routed.type.value,
                "store": routed.store,
                "importance": routed.importance,
                **content_digest("text", text),
            },
        )
        return routed

    def _dropped(self, candidate: MemoryCandidate) -> RoutedMemory:
        _log.warning(
            "memory.route dropped a relationship event without a valid event kind",
            extra={"memory_type": candidate.type.value, "store": "dropped"},
        )
        return RoutedMemory("dropped", candidate.type, candidate.importance, None)

    def _choose_store(self, candidate: MemoryCandidate) -> StoreName:
        if candidate.type is MemoryType.RELATIONSHIP_EVENT:
            return "affect" if candidate.event_kind is not None else "dropped"
        if candidate.type in _SEMANTIC_TYPES and candidate.importance >= self._threshold:
            return "semantic"
        return "episodic"

    async def _store(self, store: StoreName, candidate: MemoryCandidate, text: str) -> str | None:
        if store == "affect" and candidate.event_kind is not None:
            return await self._record_relationship_event(candidate, candidate.event_kind, text)
        if store == "semantic":
            fact = await self._remember_fact.execute(
                candidate.user_id,
                text,
                candidate.source,
                candidate.profile_key,
                session_id=candidate.session_id,
                type=candidate.type,
                importance=candidate.importance,
                source_episode=candidate.source_episode,
            )
            return fact.id
        episode = await self._remember_episode.execute(
            candidate.user_id,
            text,
            session_id=candidate.session_id,
            type=candidate.type,
            importance=candidate.importance,
            source_episode=candidate.source_episode,
        )
        return episode.id

    async def _record_relationship_event(
        self, candidate: MemoryCandidate, kind: EventKind, text: str
    ) -> str:
        episode = await self._remember_episode.execute(
            candidate.user_id,
            text,
            session_id=candidate.session_id,
            type=candidate.type,
            importance=candidate.importance,
            source_episode=candidate.source_episode,
        )
        await self._affect.record(
            candidate.user_id,
            kind,
            session_id=candidate.session_id,
            source_episodes=(episode.id,),
        )
        return episode.id
