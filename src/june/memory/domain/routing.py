"""Value types of Gate 3 routing: a candidate to store and where it went."""

from dataclasses import dataclass
from typing import Literal

from june.memory.domain.affect import EventKind
from june.memory.domain.record import (
    DEFAULT_IMPORTANCE,
    UNIT_MAX,
    UNIT_MIN,
    Affect,
    MemoryType,
    require_range,
)
from june.shared import DomainError
from june.shared.helpers import require_text

StoreName = Literal["semantic", "episodic", "affect", "dropped"]
DEFAULT_CANDIDATE_SOURCE = "extractor"


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    """Text proposed for storage, with the Memory type and Importance chosen for it."""

    user_id: str
    text: str
    type: MemoryType
    session_id: str
    importance: float = DEFAULT_IMPORTANCE
    source: str = DEFAULT_CANDIDATE_SOURCE
    profile_key: str | None = None
    affect: Affect | None = None
    source_episode: str | None = None
    event_kind: EventKind | None = None

    def __post_init__(self) -> None:
        require_text(self.user_id, "candidate user id")
        require_text(self.text, "candidate text")
        require_text(self.session_id, "candidate session id")
        require_text(self.source, "candidate source")
        if not isinstance(self.type, MemoryType):
            raise DomainError(f"invalid memory type: {self.type!r}")
        require_range(self.importance, "importance", UNIT_MIN, UNIT_MAX)
        if self.event_kind is not None and not isinstance(self.event_kind, EventKind):
            raise DomainError(f"invalid event kind: {self.event_kind!r}")


@dataclass(frozen=True, slots=True)
class RoutedMemory:
    """Where a candidate went.

    A relationship event is stored as an Episode (`record_id`) and recorded in the affect store.
    `dropped` means nothing was written (a relationship event without a valid event kind).
    """

    store: StoreName
    type: MemoryType
    importance: float
    record_id: str | None
