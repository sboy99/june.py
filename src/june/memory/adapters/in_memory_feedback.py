"""In-memory `FeedbackRecorder` and `SkillStatsStore`, for tests and offline runs."""

from june.memory.domain import FeedbackSignal, SkillStats
from june.shared.helpers import require_adapter_text


def _ordered(signals: list[FeedbackSignal]) -> list[FeedbackSignal]:
    return sorted(signals, key=lambda s: (s.created_at, s.id))


class InMemoryFeedbackRecorder:
    def __init__(self) -> None:
        self._signals: dict[str, FeedbackSignal] = {}

    async def record(self, signal: FeedbackSignal) -> None:
        self._signals[signal.id] = signal

    async def list_for_turn(
        self, user_id: str, session_id: str, turn_id: str
    ) -> list[FeedbackSignal]:
        for value, label in (
            (user_id, "user id"),
            (session_id, "session id"),
            (turn_id, "turn id"),
        ):
            require_adapter_text(value, label)
        return _ordered(
            [
                s
                for s in self._signals.values()
                if (s.user_id, s.session_id, s.turn_id) == (user_id, session_id, turn_id)
            ]
        )

    async def list_for_session(self, user_id: str, session_id: str) -> list[FeedbackSignal]:
        require_adapter_text(user_id, "user id")
        require_adapter_text(session_id, "session id")
        return _ordered(
            [
                s
                for s in self._signals.values()
                if (s.user_id, s.session_id) == (user_id, session_id)
            ]
        )


class InMemorySkillStatsStore:
    def __init__(self) -> None:
        self._stats: dict[tuple[str, str], SkillStats] = {}

    async def record_outcome(self, user_id: str, skill_name: str, success: bool) -> None:
        key = _key(user_id, skill_name)
        current = self._stats.get(key, SkillStats())
        self._stats[key] = SkillStats(current.uses + 1, current.successes + int(success))

    async def revert_outcome(self, user_id: str, skill_name: str, success: bool) -> None:
        key = _key(user_id, skill_name)
        current = self._stats.get(key, SkillStats())
        self._stats[key] = SkillStats(
            max(0, current.uses - 1), max(0, current.successes - int(success))
        )

    async def get(self, user_id: str, skill_name: str) -> SkillStats:
        return self._stats.get(_key(user_id, skill_name), SkillStats())


def _key(user_id: str, skill_name: str) -> tuple[str, str]:
    require_adapter_text(user_id, "user id")
    require_adapter_text(skill_name, "skill name")
    return user_id, skill_name
