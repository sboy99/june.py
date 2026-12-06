"""Session and Turn: the immutable values of a conversation."""

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Self

from june.shared import DomainError
from june.shared.helpers import require_text, require_utc


@dataclass(frozen=True, slots=True)
class Turn:
    """One user message and the agent's complete reply; `id` names it for feedback."""

    user_message: str
    reply: str
    created_at: datetime
    id: str

    def __post_init__(self) -> None:
        require_text(self.id, "turn id")
        require_text(self.user_message, "user message")
        require_text(self.reply, "reply")
        require_utc(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class Session:
    """One continuous interaction between a user and the agent."""

    id: str
    user_id: str
    created_at: datetime
    turns: tuple[Turn, ...] = ()

    def __post_init__(self) -> None:
        require_text(self.id, "session id")
        require_text(self.user_id, "user id")
        require_utc(self.created_at, "created_at")
        if not isinstance(self.turns, tuple) or not all(isinstance(t, Turn) for t in self.turns):
            raise DomainError("session turns must be a tuple of Turn")

    @classmethod
    def start(cls, user_id: str, session_id: str, now: datetime) -> Self:
        """Return a new, empty session."""
        return cls(id=session_id, user_id=user_id, created_at=now)

    def with_turn(self, turn: Turn) -> Self:
        """Return a copy of this session with `turn` appended."""
        return replace(self, turns=(*self.turns, turn))
