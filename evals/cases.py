"""Eval cases as data: the types and the JSON loader."""

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from evals.errors import EvalSetupError

CATEGORIES = frozenset({"memory", "tools", "refusal", "persona", "tone"})
FEEDBACK_KINDS = frozenset({"thumbs_up", "thumbs_down", "correction"})

SkillSeed = tuple[str, str, tuple[str, ...]]
FeedbackStep = tuple[int, str]


@dataclass(frozen=True, slots=True)
class Check:
    """One deterministic check: a kind from the closed set in `evals.checks` and its value."""

    kind: str
    value: str | int


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One Eval case: what to set up, what to say, and what must hold afterwards."""

    id: str
    category: str
    turns: tuple[str, ...]
    checks: tuple[Check, ...]
    seed: tuple[str, ...] = ()
    workspace_files: tuple[tuple[str, str], ...] = ()
    extractor: bool = False
    new_session_before: tuple[int, ...] = ()
    reflect_before: tuple[int, ...] = ()
    skills: tuple[SkillSeed, ...] = ()
    feedback: tuple[FeedbackStep, ...] = ()
    affect_events: tuple[str, ...] = ()
    emotions_enabled: bool = True


def _require_str(raw: dict[str, object], key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise EvalSetupError(f"{where}: '{key}' must be a string")
    return value


def _strings(raw: dict[str, object], key: str, where: str) -> tuple[str, ...]:
    values = raw.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise EvalSetupError(f"{where}: '{key}' must be a list of non-blank strings")
    return tuple(values)


def _turn_indexes(
    raw: dict[str, object], turn_count: int, where: str, key: str = "new_session_before"
) -> tuple[int, ...]:
    values = raw.get(key, [])
    if not isinstance(values, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) and 1 <= v < turn_count for v in values
    ):
        raise EvalSetupError(f"{where}: '{key}' must list turn numbers after the first")
    return tuple(values)


def _parse_skills(raw: dict[str, object], where: str) -> tuple[SkillSeed, ...]:
    skills = raw.get("skills", [])
    if not isinstance(skills, list) or not all(isinstance(s, dict) for s in skills):
        raise EvalSetupError(f"{where}: 'skills' must be a list of objects")
    return tuple(
        (
            _require_str(s, "name", where),
            _require_str(s, "description", where),
            _strings(s, "steps", where),
        )
        for s in skills
    )


def _parse_feedback(
    raw: dict[str, object], turn_count: int, where: str
) -> tuple[FeedbackStep, ...]:
    items = raw.get("feedback", [])
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise EvalSetupError(f"{where}: 'feedback' must be a list of objects")
    steps: list[FeedbackStep] = []
    for item in items:
        number, kind = item.get("after_turn"), _require_str(item, "kind", where)
        if isinstance(number, bool) or not isinstance(number, int) or not 0 <= number < turn_count:
            raise EvalSetupError(f"{where}: feedback 'after_turn' must be a turn number")
        if kind not in FEEDBACK_KINDS:
            raise EvalSetupError(f"{where}: feedback kind must be one of {sorted(FEEDBACK_KINDS)}")
        steps.append((number, kind))
    return tuple(steps)


def _parse_extractor(raw: dict[str, object], where: str) -> bool:
    value = raw.get("extractor", False)
    if not isinstance(value, bool):
        raise EvalSetupError(f"{where}: 'extractor' must be true or false")
    return value


def _parse_emotions(raw: dict[str, object], where: str) -> bool:
    value = raw.get("emotions_enabled", True)
    if not isinstance(value, bool):
        raise EvalSetupError(f"{where}: 'emotions_enabled' must be true or false")
    return value


def _parse_check(raw: object, where: str) -> Check:
    if not isinstance(raw, dict):
        raise EvalSetupError(f"{where}: a check must be an object")
    value = raw.get("value")
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise EvalSetupError(f"{where}: check 'value' must be a string or integer")
    return Check(_require_str(raw, "type", where), value)


def _safe_relative(path: str, where: str) -> str:
    parts = PurePosixPath(path).parts
    if not parts or PurePosixPath(path).is_absolute() or ".." in parts:
        raise EvalSetupError(f"{where}: workspace file path must stay inside the workspace")
    return path


def _parse_files(raw: dict[str, object], where: str) -> tuple[tuple[str, str], ...]:
    files = raw.get("workspace_files", {})
    if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
        raise EvalSetupError(f"{where}: 'workspace_files' must map paths to text")
    return tuple((_safe_relative(path, where), text) for path, text in files.items())


def parse_case(raw: object, source: str) -> EvalCase:
    """Build an EvalCase from decoded JSON, or raise `EvalSetupError` naming `source`."""
    if not isinstance(raw, dict):
        raise EvalSetupError(f"{source}: a case must be an object")
    case_id = _require_str(raw, "id", source)
    category = _require_str(raw, "category", source)
    if category not in CATEGORIES:
        raise EvalSetupError(f"{source}: category must be one of {sorted(CATEGORIES)}")
    turns = _strings(raw, "turns", source)
    if not turns:
        raise EvalSetupError(f"{source}: a case needs at least one turn")
    raw_checks = raw.get("checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        raise EvalSetupError(f"{source}: a case needs a non-empty list of checks")
    return EvalCase(
        id=case_id,
        category=category,
        turns=turns,
        checks=tuple(_parse_check(check, source) for check in raw_checks),
        seed=_strings(raw, "seed", source),
        workspace_files=_parse_files(raw, source),
        extractor=_parse_extractor(raw, source),
        new_session_before=_turn_indexes(raw, len(turns), source),
        reflect_before=_turn_indexes(raw, len(turns), source, "reflect_before"),
        skills=_parse_skills(raw, source),
        feedback=_parse_feedback(raw, len(turns), source),
        affect_events=_strings(raw, "affect_events", source),
        emotions_enabled=_parse_emotions(raw, source),
    )


def load_cases(directory: Path) -> tuple[EvalCase, ...]:
    """Load every `*.json` case in `directory`, sorted by file name; ids must be unique."""
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise EvalSetupError(f"no case files in {directory}")
    cases = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvalSetupError(f"{path.name}: cannot read case: {exc}") from exc
        cases.append(parse_case(raw, path.name))
    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise EvalSetupError(f"duplicate case ids: {duplicates}")
    return tuple(cases)
