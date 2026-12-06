"""Builds the Feedback signal stores and the `RecordFeedback` use case (ADR 0025, ADR 0034)."""

from dataclasses import dataclass
from pathlib import Path

from june.conversation import SessionStore
from june.memory import FeedbackRecorder, SkillStatsStore, VectorIndex
from june.memory.adapters.sqlite_feedback import SqliteFeedbackRecorder, SqliteSkillStatsStore
from june.runtime import RecordFeedback, TurnContextStore, TurnExtraction
from june.runtime.adapters.in_memory_turn_contexts import InMemoryTurnContextStore
from june.shared import Clock, IdGenerator


@dataclass(frozen=True)
class FeedbackStores:
    """Where Feedback signals live; signals and Skill stats share the memory database."""

    recorder: FeedbackRecorder
    stats: SkillStatsStore
    contexts: TurnContextStore


def build_feedback_stores(memory_db: Path) -> FeedbackStores:
    return FeedbackStores(
        SqliteFeedbackRecorder(memory_db),
        SqliteSkillStatsStore(memory_db),
        InMemoryTurnContextStore(),
    )


def build_record_feedback(
    stores: FeedbackStores,
    *,
    sessions: SessionStore,
    index: VectorIndex,
    clock: Clock,
    ids: IdGenerator,
    extraction: TurnExtraction | None,
) -> RecordFeedback:
    return RecordFeedback(
        sessions=sessions,
        recorder=stores.recorder,
        contexts=stores.contexts,
        index=index,
        stats=stores.stats,
        clock=clock,
        ids=ids,
        extraction=extraction,
    )
