import json
from pathlib import Path

import pytest

from evals.cases import load_cases, parse_case
from evals.checks import validate_check
from evals.errors import EvalSetupError
from evals.soul import parse_version, read_soul

CASES_DIR = Path(__file__).resolve().parents[2] / "evals" / "cases"
VALID = {
    "id": "c1",
    "category": "memory",
    "turns": ["hi"],
    "checks": [{"type": "stop_equals", "value": "answered"}],
}


def test_the_shipped_cases_cover_five_categories_with_twenty_two_cases():
    cases = load_cases(CASES_DIR)

    assert len(cases) == 22
    assert {c.category for c in cases} == {"memory", "tools", "refusal", "persona", "tone"}
    assert all(validate_check(check) is None for c in cases for check in c.checks)


@pytest.mark.parametrize(
    "change",
    [
        {"category": "vibes"},
        {"turns": []},
        {"checks": []},
        {"id": 3},
        {"seed": "not a list"},
        {"workspace_files": {"../escape.txt": "x"}},
        {"workspace_files": {"/abs.txt": "x"}},
        {"skills": "nope"},
        {"skills": [{"name": "a"}]},
        {"feedback": [{"after_turn": 5, "kind": "thumbs_down"}]},
        {"feedback": [{"after_turn": 0, "kind": "wave"}]},
        {"feedback": [{"after_turn": True, "kind": "thumbs_up"}]},
        {"feedback": "no"},
        {"emotions_enabled": "yes"},
        {"affect_events": "rude"},
    ],
)
def test_invalid_cases_are_rejected(change):
    with pytest.raises(EvalSetupError):
        parse_case({**VALID, **change}, "c1.json")


def test_duplicate_ids_are_rejected(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.json").write_text(json.dumps(VALID), encoding="utf-8")

    with pytest.raises(EvalSetupError, match="duplicate"):
        load_cases(tmp_path)


def test_malformed_json_is_a_setup_error(tmp_path):
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")

    with pytest.raises(EvalSetupError, match="bad.json"):
        load_cases(tmp_path)


def test_soul_version_is_parsed_from_the_version_line():
    assert parse_version("# SOUL v1\n\nVersion: 7\n\n## Me") == 7


def test_missing_version_line_is_none_not_an_error(tmp_path):
    soul = tmp_path / "SOUL.md"
    soul.write_text("no version here", encoding="utf-8")

    info = read_soul(soul)

    assert info.version is None
    assert len(info.sha256) == 64


def test_extractor_flag_and_session_breaks_are_parsed():
    case = parse_case(
        {**VALID, "turns": ["a", "b"], "extractor": True, "new_session_before": [1]}, "c1.json"
    )

    assert case.extractor is True and case.new_session_before == (1,)


@pytest.mark.parametrize(
    "change",
    [
        {"extractor": "yes"},
        {"new_session_before": [0]},
        {"new_session_before": [5]},
        {"new_session_before": "1"},
    ],
)
def test_invalid_extractor_fields_are_rejected(change):
    with pytest.raises(EvalSetupError):
        parse_case({**VALID, **change}, "c1.json")


def test_the_tone_cases_pair_neutral_irritated_and_emotions_off():
    cases = {c.id: c for c in load_cases(CASES_DIR) if c.category == "tone"}

    assert set(cases) == {"tone-task-neutral", "tone-task-irritated", "tone-task-emotions-off"}
    assert cases["tone-task-irritated"].affect_events
    assert cases["tone-task-emotions-off"].emotions_enabled is False
    assert len({c.turns for c in cases.values()}) == 1
