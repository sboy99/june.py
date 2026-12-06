"""Offline default `Reflector`: proposes nothing, so reflection only marks Episodes consolidated."""

from collections.abc import Sequence

from june.memory.domain import Episode, Fact, FeedbackSignal, Reflection


class NoOpReflector:
    async def reflect(
        self,
        episodes: Sequence[Episode],
        known_records: Sequence[Fact | Episode],
        signals: Sequence[FeedbackSignal] = (),
    ) -> Reflection:
        return Reflection()
