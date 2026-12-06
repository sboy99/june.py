"""Turns a model answer into a `Reflection`, treating it strictly as data.

Every field is validated; an invalid item is dropped, an unknown field is ignored, an item
below the confidence floor is dropped, and each list is capped. Text is never interpreted.
Ids are never read from the answer.
"""

import json
from collections.abc import Callable

from june.memory.adapters.openai_prompt import strip_code_fence
from june.memory.domain import (
    MAX_FACTS_PER_RUN,
    MAX_LESSONS_PER_RUN,
    MAX_TRAJECTORIES_PER_RUN,
    MAX_USER_MODEL_PER_RUN,
    MIN_REFLECT_CONFIDENCE,
    USER_MODEL_KEYS,
    FactCandidate,
    LessonCandidate,
    Reflection,
    TrajectoryCandidate,
    UserModelCandidate,
    sanitize_profile_key,
)
from june.observability import get_logger
from june.shared import DomainError, PermanentAdapterError

MAX_RAW_ITEMS = 20
MAX_TEXT_CHARS = 500
_log = get_logger(__name__)


def parse_reflection(text: str) -> Reflection:
    """A validated `Reflection` from the model's JSON answer; raises on an unusable answer."""
    try:
        data = json.loads(strip_code_fence(text))
    except json.JSONDecodeError as exc:
        raise PermanentAdapterError("reflector returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise PermanentAdapterError("reflector answer is not a JSON object")
    return Reflection(
        facts=_section(data, "facts", _fact, MAX_FACTS_PER_RUN),
        lessons=_section(data, "lessons", _lesson, MAX_LESSONS_PER_RUN),
        user_model=_section(data, "user_model", _user_model, MAX_USER_MODEL_PER_RUN),
        trajectories=_section(data, "trajectories", _trajectory, MAX_TRAJECTORIES_PER_RUN),
    )


def _section[C](
    data: dict[str, object],
    name: str,
    build: Callable[[dict[str, object]], C | None],
    cap: int,
) -> tuple[C, ...]:
    items = data.get(name)
    if not isinstance(items, list):
        return ()
    examined = items[:MAX_RAW_ITEMS]
    built: list[C] = []
    for item in examined:
        candidate = _safe_build(item, build)
        if candidate is not None:
            built.append(candidate)
    dropped = len(items) - len(built)
    if dropped:
        _log.warning("reflector answer: dropped %d unusable %s of %d", dropped, name, len(items))
    return tuple(built[:cap])


def _safe_build[C](item: object, build: Callable[[dict[str, object]], C | None]) -> C | None:
    if not isinstance(item, dict) or not _confident(item):
        return None
    try:
        return build(item)
    except (DomainError, ValueError):
        return None


def _confident(item: dict[str, object]) -> bool:
    value = item.get("confidence")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return MIN_REFLECT_CONFIDENCE <= float(value) <= 1.0


def _short_text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > MAX_TEXT_CHARS:
        return None
    return value.strip()


def _fact(item: dict[str, object]) -> FactCandidate | None:
    text = _short_text(item.get("text"))
    raw_key = item.get("profile_key")
    key = sanitize_profile_key(raw_key) if isinstance(raw_key, str) else None
    if text is None or (raw_key is not None and key is None):
        return None
    return FactCandidate(text, key)


def _lesson(item: dict[str, object]) -> LessonCandidate | None:
    text = _short_text(item.get("text"))
    return None if text is None else LessonCandidate(text)


def _user_model(item: dict[str, object]) -> UserModelCandidate | None:
    text = _short_text(item.get("text"))
    raw_key = item.get("key")
    key = sanitize_profile_key(raw_key) if isinstance(raw_key, str) else None
    if text is None or key is None or key not in USER_MODEL_KEYS:
        return None
    return UserModelCandidate(key, text)


def _trajectory(item: dict[str, object]) -> TrajectoryCandidate | None:
    summary = _short_text(item.get("summary"))
    tools = item.get("tools")
    if summary is None or not isinstance(tools, list):
        return None
    if not all(isinstance(tool, str) for tool in tools):
        return None
    return TrajectoryCandidate(summary, tuple(tool.strip() for tool in tools))
