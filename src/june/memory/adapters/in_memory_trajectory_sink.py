"""Bounded in-memory `TrajectorySink`: the newest candidates per user until R1.10 reads them."""

from collections import deque
from collections.abc import Sequence
from dataclasses import replace

from june.memory.domain import TrajectoryCandidate, normalize_text
from june.shared import PermanentAdapterError

MAX_CANDIDATES_PER_USER = 200


def _identity(candidate: TrajectoryCandidate) -> tuple[str, tuple[str, ...]]:
    return normalize_text(candidate.summary), candidate.tool_names


class InMemoryTrajectorySink:
    def __init__(self, max_per_user: int = MAX_CANDIDATES_PER_USER) -> None:
        if max_per_user < 1:
            raise ValueError("max_per_user must be at least 1")
        self._max = max_per_user
        self._held: dict[str, deque[TrajectoryCandidate]] = {}

    async def offer(self, user_id: str, candidates: Sequence[TrajectoryCandidate]) -> None:
        _require_user(user_id)
        held = self._held.setdefault(user_id, deque(maxlen=self._max))
        known = {_identity(candidate) for candidate in held}
        for candidate in candidates:
            if _identity(candidate) in known:
                continue
            known.add(_identity(candidate))
            held.append(replace(candidate))

    async def pending(self, user_id: str) -> list[TrajectoryCandidate]:
        _require_user(user_id)
        return list(self._held.get(user_id, ()))


def _require_user(user_id: str) -> None:
    if not user_id.strip():
        raise PermanentAdapterError("user id must not be blank")
