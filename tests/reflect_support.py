"""Fakes and builders shared by the reflection tests."""

import asyncio
from datetime import UTC, datetime

from june.memory import MemoryRouter, Reflect, RememberEpisode, RememberFact
from june.memory.adapters.hashing_embedder import HashingEmbedder
from june.memory.adapters.in_memory_feedback import InMemoryFeedbackRecorder
from june.memory.adapters.in_memory_trajectory_sink import InMemoryTrajectorySink
from june.memory.domain import Reflection
from june.safety import MemoryWriteGate, memory_write_classifier
from june.shared import FixedClock, PermanentAdapterError

NOW = datetime(2026, 6, 1, tzinfo=UTC)
ROUTE_THRESHOLD = 0.7


class CountingIds:
    def __init__(self):
        self.count = 0

    def new_id(self):
        self.count += 1
        return f"id{self.count}"


class FakeReflector:
    """Returns the same `Reflection` for every batch and records what it was given."""

    def __init__(self, reflection=None, error=None, delay=0.0):
        self.reflection = reflection or Reflection()
        self.error = error
        self.delay = delay
        self.calls = 0
        self.batches = []
        self.known_seen = []
        self.signals_seen = []
        self.fail_on_call: int | None = None

    async def reflect(self, episodes, known_records, signals=()):
        self.calls += 1
        self.known_seen = list(known_records)
        self.signals_seen = list(signals)
        self.batches.append([episode.summary for episode in episodes])
        if self.fail_on_call == self.calls:
            raise PermanentAdapterError("second batch fails")
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.reflection


class NoAffect:
    async def record(self, user_id, kind, *, session_id, source_episodes):
        return None


class ReflectKit:
    """A `Reflect` over a real index with fakes for the model, sink and feedback."""

    def __init__(self, index, reflector, remember_fact_class=RememberFact, **options):
        self.guard = MemoryWriteGate(memory_write_classifier())
        self.embedder = HashingEmbedder()
        self.ids = CountingIds()
        args = (index, self.embedder, FixedClock(NOW), self.ids)
        self.remember_fact = remember_fact_class(*args, guard=self.guard)
        self.remember_episode = RememberEpisode(*args, guard=self.guard)
        router = MemoryRouter(
            self.guard,
            self.remember_fact,
            self.remember_episode,
            NoAffect(),
            importance_threshold=ROUTE_THRESHOLD,
        )
        self.sink = InMemoryTrajectorySink()
        self.feedback = InMemoryFeedbackRecorder()
        self.reflect = Reflect(
            index,
            reflector,
            self.remember_fact,
            router,
            self.sink,
            self.feedback,
            self.guard,
            **options,
        )
