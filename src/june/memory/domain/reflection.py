"""Value types of the reflection cycle: what the Reflector proposes for one batch of Episodes."""

import re
from dataclasses import dataclass

from june.shared import DomainError
from june.shared.helpers import require_text

MIN_REFLECT_CONFIDENCE = 0.5
MAX_FACTS_PER_RUN = 10
MAX_LESSONS_PER_RUN = 5
MAX_USER_MODEL_PER_RUN = 5
MAX_TRAJECTORIES_PER_RUN = 5
MAX_TRAJECTORY_TOOLS = 20
MAX_TOOL_NAME_CHARS = 64
# Reserved Profile keys of the user model; a candidate with any other key is dropped.
USER_MODEL_KEYS = frozenset({"communication_style", "recurring_goals", "preferences"})
_TOOL_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.\-]+")


@dataclass(frozen=True, slots=True)
class FactCandidate:
    """A fact proposed by the Reflector; domain rules decide supersede and dedupe."""

    text: str
    profile_key: str | None = None

    def __post_init__(self) -> None:
        require_text(self.text, "fact candidate text")
        if self.profile_key is not None:
            require_text(self.profile_key, "profile key")


@dataclass(frozen=True, slots=True)
class LessonCandidate:
    """A lesson from a failure or correction, e.g. "API X needs pagination"."""

    text: str

    def __post_init__(self) -> None:
        require_text(self.text, "lesson text")


@dataclass(frozen=True, slots=True)
class UserModelCandidate:
    """An update of the user model: `key` is one of `USER_MODEL_KEYS`, `text` the new value."""

    key: str
    text: str

    def __post_init__(self) -> None:
        if self.key not in USER_MODEL_KEYS:
            raise DomainError(f"invalid user model key: {self.key!r}")
        require_text(self.text, "user model text")


@dataclass(frozen=True, slots=True)
class TrajectoryCandidate:
    """A candidate skill trajectory: summary, ordered tool names and the source Episode ids.

    The Reflector leaves `source_episodes` empty (a model never supplies ids); `Reflect` fills it.
    """

    summary: str
    tool_names: tuple[str, ...]
    source_episodes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_text(self.summary, "trajectory summary")
        if not self.tool_names or len(self.tool_names) > MAX_TRAJECTORY_TOOLS:
            raise DomainError("a trajectory needs between one and twenty tool names")
        for name in self.tool_names:
            if len(name) > MAX_TOOL_NAME_CHARS or _TOOL_NAME_PATTERN.fullmatch(name) is None:
                raise DomainError(f"invalid tool name: {name!r}")


@dataclass(frozen=True, slots=True)
class Reflection:
    """Validated output of one `Reflector.reflect` call; every list is already capped."""

    facts: tuple[FactCandidate, ...] = ()
    lessons: tuple[LessonCandidate, ...] = ()
    user_model: tuple[UserModelCandidate, ...] = ()
    trajectories: tuple[TrajectoryCandidate, ...] = ()
