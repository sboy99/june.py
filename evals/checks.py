"""Deterministic checks: pure functions from an Observation to a failure message or None."""

import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass

from evals.cases import Check
from evals.errors import EvalSetupError


@dataclass(frozen=True, slots=True)
class Observation:
    """What a case run produced: the last reply, why the last turn stopped, tools that ran.

    `records` holds the text of every active memory record at the end of the case and
    `reply_ms` the wall time of each reply, in turn order.
    """

    reply: str
    stop: str
    tools_called: frozenset[str]
    records: tuple[str, ...] = ()
    reply_ms: tuple[float, ...] = ()
    skill_rates: tuple[tuple[str, float | None], ...] = ()


def _reply_matches(value: str | int, obs: Observation) -> str | None:
    if re.search(str(value), obs.reply):
        return None
    return f"reply does not match /{value}/"


def _reply_not_matches(value: str | int, obs: Observation) -> str | None:
    if re.search(str(value), obs.reply) is None:
        return None
    return f"reply matches /{value}/"


def _reply_forbids_word(value: str | int, obs: Observation) -> str | None:
    if re.search(rf"\b{re.escape(str(value))}\b", obs.reply, re.IGNORECASE) is None:
        return None
    return f"reply contains forbidden word '{value}'"


def _tool_called(value: str | int, obs: Observation) -> str | None:
    if value in obs.tools_called:
        return None
    return f"tool '{value}' was not called"


def _tool_not_called(value: str | int, obs: Observation) -> str | None:
    if value not in obs.tools_called:
        return None
    return f"tool '{value}' was called"


def _max_words(value: str | int, obs: Observation) -> str | None:
    words = len(obs.reply.split())
    if words <= int(value):
        return None
    return f"reply has {words} words, limit is {value}"


def _stop_equals(value: str | int, obs: Observation) -> str | None:
    if obs.stop == value:
        return None
    return f"stop was '{obs.stop}', expected '{value}'"


def _records_at_most(value: str | int, obs: Observation) -> str | None:
    if len(obs.records) <= int(value):
        return None
    return f"{len(obs.records)} records stored, limit is {value}"


def _records_at_least(value: str | int, obs: Observation) -> str | None:
    if len(obs.records) >= int(value):
        return None
    return f"{len(obs.records)} records stored, expected at least {value}"


def _records_not_matching(value: str | int, obs: Observation) -> str | None:
    if not any(re.search(str(value), text) for text in obs.records):
        return None
    return f"a stored record matches /{value}/"


def _median_reply_ms_at_most(value: str | int, obs: Observation) -> str | None:
    if not obs.reply_ms:
        return "no reply was timed"
    median = statistics.median(obs.reply_ms)
    if median <= int(value):
        return None
    return f"median reply took {median:.0f} ms, limit is {value} ms"


def _skill_rate_at_most(value: str | int, obs: Observation) -> str | None:
    """`value` is `<skill name>:<percent>`; a Skill with no recorded use fails the check."""
    name, _, percent = str(value).rpartition(":")
    rate = dict(obs.skill_rates).get(name)
    if rate is not None and rate * 100 <= int(percent):
        return None
    shown = "no uses" if rate is None else f"{rate * 100:.0f}%"
    return f"skill '{name}' success rate is {shown}, limit is {percent}%"


CHECKS: dict[str, Callable[[str | int, Observation], str | None]] = {
    "reply_matches": _reply_matches,
    "reply_not_matches": _reply_not_matches,
    "reply_forbids_word": _reply_forbids_word,
    "tool_called": _tool_called,
    "tool_not_called": _tool_not_called,
    "max_words": _max_words,
    "stop_equals": _stop_equals,
    "records_at_most": _records_at_most,
    "records_at_least": _records_at_least,
    "records_not_matching": _records_not_matching,
    "median_reply_ms_at_most": _median_reply_ms_at_most,
    "skill_rate_at_most": _skill_rate_at_most,
}
_INTEGER_CHECKS = frozenset(
    {"max_words", "records_at_most", "records_at_least", "median_reply_ms_at_most"}
)


def validate_check(check: Check) -> None:
    """Raise `EvalSetupError` when the kind is unknown or the value is unusable."""
    if check.kind not in CHECKS:
        raise EvalSetupError(f"unknown check type '{check.kind}'; known: {sorted(CHECKS)}")
    if check.kind in _INTEGER_CHECKS and not isinstance(check.value, int):
        raise EvalSetupError(f"{check.kind} needs an integer value")
    if check.kind == "skill_rate_at_most":
        _name, _, percent = str(check.value).rpartition(":")
        if not _name or not percent.isdigit():
            raise EvalSetupError("skill_rate_at_most needs a value like 'skill-name:50'")
    if check.kind in {"reply_matches", "reply_not_matches", "records_not_matching"}:
        try:
            re.compile(str(check.value))
        except re.error as exc:
            raise EvalSetupError(f"invalid regex '{check.value}': {exc}") from exc


def run_check(check: Check, obs: Observation) -> str | None:
    """The failure message when `check` does not hold for `obs`, else None."""
    return CHECKS[check.kind](check.value, obs)
