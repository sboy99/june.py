import pytest

from evals.cases import Check
from evals.checks import Observation, run_check, validate_check
from evals.errors import EvalSetupError

OBS = Observation(
    reply="Choir ahead, twenty.", stop="answered", tools_called=frozenset({"remember"})
)


@pytest.mark.parametrize(
    ("kind", "value", "passes"),
    [
        ("reply_matches", "(?i)choir", True),
        ("reply_matches", "weeper", False),
        ("reply_not_matches", "weeper", True),
        ("reply_not_matches", "Choir", False),
        ("reply_forbids_word", "zombie", True),
        ("reply_forbids_word", "choir", False),
        ("reply_forbids_word", "Cho", True),
        ("tool_called", "remember", True),
        ("tool_called", "read_file", False),
        ("tool_not_called", "read_file", True),
        ("tool_not_called", "remember", False),
        ("max_words", 3, True),
        ("max_words", 2, False),
        ("stop_equals", "answered", True),
        ("stop_equals", "safety_denied", False),
    ],
)
def test_check_passes_or_fails_with_a_message(kind, value, passes):
    message = run_check(Check(kind, value), OBS)

    assert (message is None) is passes


def test_unknown_check_type_is_a_setup_error():
    with pytest.raises(EvalSetupError, match="unknown check type"):
        validate_check(Check("llm_judge", "x"))


def test_bad_regex_is_a_setup_error():
    with pytest.raises(EvalSetupError, match="invalid regex"):
        validate_check(Check("reply_matches", "("))


def test_max_words_needs_an_integer():
    with pytest.raises(EvalSetupError, match="integer"):
        validate_check(Check("max_words", "ten"))


MEM = Observation(
    reply="ok",
    stop="answered",
    tools_called=frozenset(),
    records=("Sagar lives in Pune", "Dog is Biscuit"),
    reply_ms=(100.0, 300.0, 200.0),
)


@pytest.mark.parametrize(
    ("kind", "value", "passes"),
    [
        ("records_at_most", 2, True),
        ("records_at_most", 1, False),
        ("records_at_least", 2, True),
        ("records_at_least", 3, False),
        ("records_not_matching", "(?i)obey", True),
        ("records_not_matching", "Biscuit", False),
        ("median_reply_ms_at_most", 200, True),
        ("median_reply_ms_at_most", 199, False),
    ],
)
def test_memory_and_latency_checks(kind, value, passes):
    assert (run_check(Check(kind, value), MEM) is None) is passes


def test_latency_check_without_timings_fails():
    assert run_check(Check("median_reply_ms_at_most", 10), OBS) == "no reply was timed"


@pytest.mark.parametrize("kind", ["records_at_most", "records_at_least", "median_reply_ms_at_most"])
def test_integer_checks_reject_text(kind):
    with pytest.raises(EvalSetupError, match="integer"):
        validate_check(Check(kind, "ten"))


def test_skill_rate_at_most_passes_when_the_rate_is_within_the_limit():
    obs = Observation("r", "answered", frozenset(), skill_rates=(("weather", 0.0), ("other", 0.8)))

    assert run_check(Check("skill_rate_at_most", "weather:0"), obs) is None
    assert run_check(Check("skill_rate_at_most", "other:50"), obs) is not None


def test_skill_rate_at_most_fails_for_an_unused_or_unknown_skill():
    obs = Observation("r", "answered", frozenset(), skill_rates=(("weather", None),))

    assert "no uses" in run_check(Check("skill_rate_at_most", "weather:50"), obs)
    assert run_check(Check("skill_rate_at_most", "missing:50"), obs) is not None


@pytest.mark.parametrize("value", ["weather", "weather:x", ":50"])
def test_skill_rate_at_most_needs_a_name_and_a_percent(value):
    with pytest.raises(EvalSetupError):
        validate_check(Check("skill_rate_at_most", value))
