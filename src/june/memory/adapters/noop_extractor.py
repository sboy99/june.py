"""Offline default `Extractor`: proposes nothing, so no memory is written automatically."""

from collections.abc import Sequence

from june.memory.domain import Episode, ExtractedCandidate, Fact, FeedbackSignal
from june.memory.ports import Exchange


class NoOpExtractor:
    async def propose(
        self,
        exchange: Exchange,
        similar: Sequence[Fact | Episode],
        signals: Sequence[FeedbackSignal] = (),
    ) -> list[ExtractedCandidate]:
        return []
