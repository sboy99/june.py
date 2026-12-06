"""Use cases that store facts and episodes."""

from dataclasses import replace

from june.memory.domain import (
    DEFAULT_IMPORTANCE,
    Episode,
    Fact,
    MemoryType,
    find_duplicate,
    link_supersession,
    supersede,
)
from june.memory.ports import Embedder, IndexEntry, SearchFilter, VectorIndex, WriteGuard
from june.shared import Clock, IdGenerator

_ACTIVE_FACTS = SearchFilter(kind="fact", active_only=True)


def _active_fact(facts: list[Fact], fact_id: str | None) -> Fact | None:
    return next((fact for fact in facts if fact.id == fact_id and fact.is_active), None)


def _key_held_by_other_source(existing: list[Fact], fact: Fact, source: str) -> bool:
    return fact.profile_key is not None and any(
        old.profile_key == fact.profile_key and old.source != source for old in existing
    )


class RememberFact:
    """Store a fact, skipping duplicates and superseding facts with the same profile key.

    `supersede_id` also supersedes the active fact with that id; an unknown id is ignored.
    With `key_supersedes_source`, the profile key is dropped (plain add) when an active fact
    holding it has another source, so the key never overwrites that fact.
    """

    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        clock: Clock,
        ids: IdGenerator,
        guard: WriteGuard | None = None,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._clock = clock
        self._ids = ids
        self._guard = guard

    async def execute(
        self,
        user_id: str,
        text: str,
        source: str,
        profile_key: str | None = None,
        *,
        session_id: str,
        type: MemoryType = MemoryType.FACT,
        importance: float = DEFAULT_IMPORTANCE,
        supersede_id: str | None = None,
        key_supersedes_source: str | None = None,
        source_episode: str | None = None,
    ) -> Fact:
        if self._guard is not None:
            await self._guard.check(text)
        fact = Fact(
            id=self._ids.new_id(),
            user_id=user_id,
            text=text,
            source=source,
            created_at=self._clock.now(),
            session_id=session_id,
            profile_key=profile_key,
            type=type,
            importance=importance,
            source_episode=source_episode,
        )
        existing_entries = await self._index.list(user_id, _ACTIVE_FACTS)
        existing = [entry.item for entry in existing_entries if isinstance(entry.item, Fact)]
        if key_supersedes_source is not None and _key_held_by_other_source(
            existing, fact, key_supersedes_source
        ):
            fact = replace(fact, profile_key=None)
        duplicate = find_duplicate(existing, fact)
        if duplicate is not None:
            return duplicate
        [vector] = await self._embedder.embed([fact.text], role="document")
        superseded = {old.id: old for old in supersede(existing, fact)}
        target = _active_fact(existing, supersede_id)
        if target is not None and target.id not in superseded:
            superseded[target.id] = target.mark_superseded(fact.id)
        fact = link_supersession(fact, superseded.values())
        updated = [
            replace(entry, item=superseded[entry.id])
            for entry in existing_entries
            if entry.id in superseded
        ]
        new_entry = IndexEntry(item=fact, vector=vector, embedder=self._embedder.info)
        await self._index.upsert([new_entry, *updated])
        return fact


class RememberEpisode:
    """Store an episode summary as a pending episode."""

    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        clock: Clock,
        ids: IdGenerator,
        guard: WriteGuard | None = None,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._clock = clock
        self._ids = ids
        self._guard = guard

    async def execute(
        self,
        user_id: str,
        summary: str,
        *,
        session_id: str,
        type: MemoryType = MemoryType.FACT,
        importance: float = DEFAULT_IMPORTANCE,
        source_episode: str | None = None,
    ) -> Episode:
        if self._guard is not None:
            await self._guard.check(summary)
        episode = Episode(
            id=self._ids.new_id(),
            user_id=user_id,
            summary=summary,
            created_at=self._clock.now(),
            session_id=session_id,
            type=type,
            importance=importance,
            source_episode=source_episode,
        )
        [vector] = await self._embedder.embed([episode.summary], role="document")
        await self._index.upsert(
            [IndexEntry(item=episode, vector=vector, embedder=self._embedder.info)]
        )
        return episode
