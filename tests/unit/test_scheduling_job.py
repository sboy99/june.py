"""`Job` creation and validation (SHIP-345)."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from june.scheduling import (
    MAX_NAME_LENGTH,
    MAX_PROMPT_LENGTH,
    InvalidSchedule,
    Job,
    JobKind,
    Schedule,
)
from june.shared import DomainError, FixedClock

NOW = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)


class SequentialIds:
    def __init__(self) -> None:
        self._n = 0

    def new_id(self) -> str:
        self._n += 1
        return f"job{self._n}"


def make(**overrides) -> Job:
    fields = {
        "user_id": "u1",
        "name": "daily",
        "prompt": "say hi",
        "schedule": "0 13 * * *",
        "clock": FixedClock(NOW),
        "ids": SequentialIds(),
    }
    return Job.create(**{**fields, **overrides})


def test_create_uses_the_id_generator_and_first_occurrence_strictly_after_now():
    job = make()

    assert job.id == "job1"
    assert job.next_run_at == datetime(2026, 1, 1, 13, 0, tzinfo=UTC)
    assert job.created_at == NOW
    assert job.enabled is True
    assert job.last_run_at is None


def test_create_with_a_schedule_due_exactly_now_waits_for_the_next_occurrence():
    job = make(schedule="30 12 * * *", clock=FixedClock(NOW.replace(minute=30, second=0)))

    assert job.next_run_at == datetime(2026, 1, 2, 12, 30, tzinfo=UTC)


def test_create_rejects_a_bad_schedule():
    with pytest.raises(InvalidSchedule):
        make(schedule="nope")


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ""},
        {"name": "x" * (MAX_NAME_LENGTH + 1)},
        {"prompt": "  "},
        {"prompt": "x" * (MAX_PROMPT_LENGTH + 1)},
        {"user_id": ""},
    ],
)
def test_create_rejects_invalid_text_with_a_domain_error(overrides):
    with pytest.raises(DomainError):
        make(**overrides)


def test_create_accepts_name_and_prompt_at_their_limits():
    job = make(name="x" * MAX_NAME_LENGTH, prompt="y" * MAX_PROMPT_LENGTH)

    assert len(job.name) == MAX_NAME_LENGTH
    assert len(job.prompt) == MAX_PROMPT_LENGTH


def test_job_is_immutable():
    with pytest.raises(FrozenInstanceError):
        make().enabled = False  # type: ignore[misc]


def test_naive_times_are_rejected():
    with pytest.raises(DomainError):
        Job(
            id="j",
            user_id="u",
            name="n",
            prompt="p",
            schedule=Schedule.parse("* * * * *"),
            next_run_at=datetime(2026, 1, 1),
            created_at=NOW,
        )


def test_with_enabled_false_keeps_next_run_and_true_recomputes_from_now():
    job = make()
    later = NOW + timedelta(days=3)

    disabled = job.with_enabled(False, later)
    reenabled = disabled.with_enabled(True, later)

    assert disabled.enabled is False
    assert disabled.next_run_at == job.next_run_at
    assert reenabled.enabled is True
    assert reenabled.next_run_at == datetime(2026, 1, 4, 13, 0, tzinfo=UTC)
    assert job.enabled is True


def test_a_job_defaults_to_the_prompt_kind():
    assert make().kind is JobKind.PROMPT


def test_create_of_a_consolidate_job_takes_an_empty_prompt():
    job = make(kind=JobKind.CONSOLIDATE, prompt="")

    assert job.kind is JobKind.CONSOLIDATE
    assert job.prompt == ""


@pytest.mark.parametrize("prompt", ["", "   "])
def test_a_prompt_job_rejects_a_blank_prompt(prompt):
    with pytest.raises(DomainError):
        make(prompt=prompt)


def test_a_consolidate_job_rejects_a_non_empty_prompt():
    with pytest.raises(DomainError):
        make(kind=JobKind.CONSOLIDATE, prompt="remember this")


def test_a_consolidate_job_rejects_a_whitespace_prompt():
    with pytest.raises(DomainError):
        make(kind=JobKind.CONSOLIDATE, prompt=" ")


def test_a_reflect_job_takes_an_empty_prompt_and_rejects_a_non_empty_one():
    job = make(kind=JobKind.REFLECT, prompt="")

    assert job.kind is JobKind.REFLECT
    with pytest.raises(DomainError):
        make(kind=JobKind.REFLECT, prompt="remember this")


def test_consolidate_stays_a_valid_stored_job_kind():
    assert JobKind("consolidate") is JobKind.CONSOLIDATE
    assert JobKind("reflect") is JobKind.REFLECT
