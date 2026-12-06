"""Feedback signals: how a user reacted to a Turn, and the pure rules that detect them.

Explicit kinds come from the user (`thumbs_up`, `thumbs_down`, `correction`); implicit kinds
are detected from the conversation text with fixed thresholds, never by a model call.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from june.shared import DomainError
from june.shared.helpers import require_text, require_utc

REASK_OVERLAP = 0.6
REASK_WINDOW = 3
REPHRASE_MIN = 0.3
MAX_NOTE_CHARS = 500
IMPORTANCE_STEP = 0.1
_WORD = re.compile(r"\w+")
_CLOSERS = (
    r"fine|good|ok|okay|all|great|perfect|alright|done|thanks?|thank|welcome|pleasure"
    r"|late|enough|nothing|cool|sure|right|true|hard|easy|sorry"
)
# A correcting clause must carry content: at least one word, and it is not a closer.
_CONTENT = rf"(?!(?:{_CLOSERS})\b)\w+"
_CORRECTING_CLAUSE = r"(?:it'?s|it\s+is|that'?s|i\s+said|i'?m|i\s+am|my)"
_CORRECTION_START = re.compile(
    rf"^(?:no[,.]?\s+(?:i\s+meant\b|{_CORRECTING_CLAUSE}\s+{_CONTENT})"
    rf"|actually,?\s+{_CORRECTING_CLAUSE}\s+{_CONTENT}|i\s+meant\b)"
)
_CORRECTION_PHRASE = re.compile(r"^(?:no[,.]?\s+)?that(?:'s|\s+is)\s+(?:wrong|not\s+right)\b")
_QUESTION_END = "?"


class FeedbackKind(StrEnum):
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    CORRECTION = "correction"
    RE_ASK = "re_ask"
    REPHRASE = "rephrase"
    ABANDON = "abandon"


EXPLICIT_KINDS = frozenset(
    {FeedbackKind.THUMBS_UP, FeedbackKind.THUMBS_DOWN, FeedbackKind.CORRECTION}
)
THUMBS_KINDS = frozenset({FeedbackKind.THUMBS_UP, FeedbackKind.THUMBS_DOWN})
EXTRACTION_KINDS = frozenset({FeedbackKind.THUMBS_DOWN, FeedbackKind.CORRECTION})


@dataclass(frozen=True, slots=True)
class FeedbackSignal:
    """One reaction to one Turn; `note` holds the correction text, bounded."""

    id: str
    kind: FeedbackKind
    user_id: str
    session_id: str
    turn_id: str
    created_at: datetime
    episode_id: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FeedbackKind):
            raise DomainError(f"invalid feedback kind: {self.kind!r}")
        for value, label in (
            (self.id, "signal id"),
            (self.user_id, "user id"),
            (self.session_id, "session id"),
            (self.turn_id, "turn id"),
        ):
            require_text(value, label)
        require_utc(self.created_at, "created_at")
        if self.episode_id is not None:
            require_text(self.episode_id, "episode id")
        if self.note is not None and len(self.note) > MAX_NOTE_CHARS:
            raise DomainError(f"feedback note must be at most {MAX_NOTE_CHARS} characters")


@dataclass(frozen=True, slots=True)
class SkillStats:
    """How often a Skill was used and how often the user reaction was good."""

    uses: int = 0
    successes: int = 0

    @property
    def success_rate(self) -> float | None:
        """Successes over uses; None when the Skill has no recorded use."""
        return self.successes / self.uses if self.uses else None


def bound_note(text: str) -> str:
    """Cut `text` to the note limit."""
    return text.strip()[:MAX_NOTE_CHARS]


def clamp_importance(value: float, delta: float) -> float:
    """`value + delta` kept within [0, 1]."""
    return min(1.0, max(0.0, round(value + delta, 10)))


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def word_overlap(first: str, second: str) -> float:
    """Jaccard overlap of the lowercased word sets; 0.0 when either has no word."""
    left, right = _words(first), _words(second)
    union = left | right
    return len(left & right) / len(union) if left and right else 0.0


def is_correction(message: str) -> bool:
    """True when the message is a correcting clause ("no, I meant Pune", "actually it's Pune").

    A bare "no," or "actually" is not enough: the clause needs content that does not open
    with a closer ("No, it's fine", "No, it's late"), so "No, it's Pune" counts.
    "I meant" and "that's wrong" count only at the start or after "no,".
    """
    text = " ".join(message.lower().replace("\u2019", "'").split())
    return bool(_CORRECTION_START.match(text) or _CORRECTION_PHRASE.match(text))


def is_unresolved(message: str) -> bool:
    """True when a user message is a question or a correction, so ending after it is abandon."""
    return message.strip().endswith(_QUESTION_END) or is_correction(message)


def detect_implicit(
    recent_messages: Sequence[str], new_message: str
) -> tuple[FeedbackKind, int] | None:
    """Classify `new_message` against earlier user messages, oldest first.

    Returns the kind and the index into `recent_messages` of the message it reacts to. A
    re-ask is overlap >= `REASK_OVERLAP` with any of the last `REASK_WINDOW` messages (the
    most similar wins, later on ties); a rephrase is overlap in [`REPHRASE_MIN`,
    `REASK_OVERLAP`) with the previous message.
    """
    if not recent_messages:
        return None
    start = max(0, len(recent_messages) - REASK_WINDOW)
    scored = [
        (word_overlap(recent_messages[i], new_message), i)
        for i in range(start, len(recent_messages))
    ]
    best, index = max(scored)
    if best >= REASK_OVERLAP:
        return FeedbackKind.RE_ASK, index
    last = len(recent_messages) - 1
    if REPHRASE_MIN <= scored[-1][0] < REASK_OVERLAP:
        return FeedbackKind.REPHRASE, last
    return None
