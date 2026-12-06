import asyncio
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from june.conversation import Session, Turn
from june.memory import TranscriptTurn
from june.observability import current_context
from june.runtime import SessionCloser
from june.runtime.application.session_closer import (
    BACKOFF_MAX_SECONDS,
    TRANSIENT_BACKOFF_BASE_SECONDS,
)
from june.shared import DomainError, PermanentAdapterError, ToolError, TransientAdapterError

pytestmark = pytest.mark.unit

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Recorder:
    """Fake for both memory use cases; records calls in one shared log."""

    def __init__(self, log, name, fail=None, gate=None, every=1):
        self.log, self.name, self.fail, self.gate, self.every = log, name, fail, gate, every
        self.succeeded = 0
        self.session_ids = []

    async def execute(self, user_id, turns=None, *, session_id=None):
        self.session_ids.append(session_id)
        if self.gate is not None:
            await self.gate.wait()
        self.log.append((self.name, user_id, turns))
        if self.fail is not None:
            raise self.fail
        self.succeeded += 1

    async def pending_count(self, user_id):
        """Episodes remembered for the user and not yet consolidated."""
        stored = sum(1 for n, u, _ in self.log if n == "remember" and u == user_id)
        return stored - self.succeeded * self.every


def session(user_id="u1", turns=1) -> Session:
    made = tuple(Turn(f"q{n}", f"a{n}", NOW, f"t{n}") for n in range(turns))
    return Session(id=f"s-{user_id}", user_id=user_id, created_at=NOW, turns=made)


class Clock:
    """A settable monotonic clock."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def closer(
    every=2, remember_fail=None, consolidate_fail=None, gate=None, clock=None, consolidate_gate=None
):
    log: list = []
    built = SessionCloser(
        cast(Any, Recorder(log, "remember", remember_fail, gate)),
        cast(Any, Recorder(log, "consolidate", consolidate_fail, consolidate_gate, every=every)),
        every_n_episodes=every,
        clock=clock or Clock(),
    )
    return built, log


async def end(built, user="u1"):
    built.end_session(session(user))
    await built.drain()


def consolidations(log):
    return [entry for entry in log if entry[0] == "consolidate"]


async def test_end_session_returns_before_the_background_work_finishes():
    gate = asyncio.Event()
    built, log = closer(gate=gate)

    built.end_session(session())

    assert log == []
    gate.set()
    await built.drain()
    assert [entry[0] for entry in log] == ["remember"]


async def test_the_transcript_is_stored_in_turn_order():
    built, log = closer()

    built.end_session(session(turns=2))
    await built.drain()

    assert log == [
        (
            "remember",
            "u1",
            [
                TranscriptTurn("user", "q0"),
                TranscriptTurn("assistant", "a0"),
                TranscriptTurn("user", "q1"),
                TranscriptTurn("assistant", "a1"),
            ],
        )
    ]


async def test_a_session_without_turns_does_nothing_and_is_not_counted():
    built, log = closer(every=1)

    built.end_session(session(turns=0))
    await built.drain()

    assert log == []


async def test_consolidation_runs_after_every_nth_session_after_the_episode_is_stored():
    built, log = closer(every=2)

    for _ in range(4):
        built.end_session(session())
    await built.drain()

    assert [entry[0] for entry in log] == [
        "remember",
        "remember",
        "consolidate",
        "remember",
        "remember",
        "consolidate",
    ]
    assert log[2][1] == "u1"


async def test_counts_are_kept_per_user():
    built, log = closer(every=2)

    built.end_session(session("u1"))
    built.end_session(session("u2"))
    await built.drain()

    assert "consolidate" not in [entry[0] for entry in log]


async def test_a_failed_episode_is_not_counted_and_does_not_consolidate():
    built, log = closer(every=1, remember_fail=ToolError("boom"))

    built.end_session(session())
    await built.drain()

    assert [entry[0] for entry in log] == ["remember"]


async def test_a_failed_consolidation_is_not_retried_during_its_cooldown():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=ToolError("boom"), clock=clock)

    await end(built)
    await end(built)

    assert len(consolidations(log)) == 1


async def test_a_failed_consolidation_is_retried_after_the_cooldown():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=TransientAdapterError("busy"), clock=clock)
    await end(built)

    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS
    await end(built)

    assert len(consolidations(log)) == 2


async def test_the_cooldown_doubles_with_each_consecutive_failure_up_to_a_cap():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=TransientAdapterError("busy"), clock=clock)
    await end(built)
    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS
    await end(built)

    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS
    await end(built)
    assert len(consolidations(log)) == 2

    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS
    await end(built)
    assert len(consolidations(log)) == 3


async def test_the_cooldown_never_exceeds_the_cap():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=TransientAdapterError("busy"), clock=clock)
    await end(built)
    for _ in range(12):
        clock.now += BACKOFF_MAX_SECONDS
        await end(built)
    attempts = len(consolidations(log))

    clock.now += BACKOFF_MAX_SECONDS - 1
    await end(built)
    assert len(consolidations(log)) == attempts

    clock.now += 1
    await end(built)
    assert len(consolidations(log)) == attempts + 1


async def test_a_permanent_failure_waits_the_longest_cooldown():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=PermanentAdapterError("bad"), clock=clock)
    await end(built)

    clock.now += BACKOFF_MAX_SECONDS - 1
    await end(built)
    assert len(consolidations(log)) == 1

    clock.now += 1
    await end(built)
    assert len(consolidations(log)) == 2


async def test_a_success_clears_the_failure_count():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=TransientAdapterError("busy"), clock=clock)
    await end(built)
    cast(Recorder, built._consolidate).fail = None
    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS
    await end(built)
    cast(Recorder, built._consolidate).fail = TransientAdapterError("busy again")

    await end(built)
    clock.now += TRANSIENT_BACKOFF_BASE_SECONDS

    await end(built)
    assert len(consolidations(log)) == 4


async def test_the_cooldown_is_kept_per_user():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=ToolError("boom"), clock=clock)
    await end(built, "u1")

    await end(built, "u2")

    assert [entry[1] for entry in consolidations(log)] == ["u1", "u2"]


async def test_unexpected_exceptions_are_contained_and_logged(caplog):
    built, _ = closer(every=1, remember_fail=RuntimeError("bug"))

    built.end_session(session())
    await built.drain()

    assert any(record.exc_info for record in caplog.records)


def test_every_n_episodes_below_one_is_rejected():
    with pytest.raises(DomainError):
        closer(every=0)


async def test_a_very_long_failure_streak_does_not_overflow():
    clock = Clock()
    built, log = closer(every=1, consolidate_fail=TransientAdapterError("busy"), clock=clock)
    for _ in range(1500):
        clock.now += BACKOFF_MAX_SECONDS
        await end(built)

    assert len(consolidations(log)) == 1500


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


async def test_storing_the_next_episode_does_not_wait_for_a_running_consolidation():
    gate = asyncio.Event()
    built, log = closer(every=1, consolidate_gate=gate)

    built.end_session(session())
    await settle()
    built.end_session(session())
    await settle()

    assert [entry[0] for entry in log].count("remember") == 2
    gate.set()
    await built.drain()


async def test_only_one_consolidation_runs_per_user_at_a_time():
    gate = asyncio.Event()
    built, log = closer(every=1, consolidate_gate=gate)

    built.end_session(session())
    await settle()
    built.end_session(session())
    await settle()
    gate.set()
    await built.drain()

    assert len(consolidations(log)) == 1


class FixedIds:
    def new_id(self):
        return "closer-trace"


class TraceSeeingRecorder(Recorder):
    """Records the trace id bound while each memory use case runs."""

    async def execute(self, user_id, turns=None, *, session_id=None):
        self.log.append((self.name, current_context().trace_id))
        self.succeeded += 1

    async def pending_count(self, user_id):
        return 99


async def test_background_work_runs_under_a_trace_id_from_the_injected_generator():
    log: list = []
    built = SessionCloser(
        cast(Any, TraceSeeingRecorder(log, "remember")),
        cast(Any, TraceSeeingRecorder(log, "consolidate")),
        every_n_episodes=1,
        ids=FixedIds(),
    )

    built.end_session(session())
    await built.drain()

    assert log == [("remember", "closer-trace"), ("consolidate", "closer-trace")]


async def test_the_episode_is_stored_under_the_id_of_the_ended_session():
    log: list = []
    remember = Recorder(log, "remember")
    built = SessionCloser(
        cast(Any, remember),
        cast(Any, Recorder(log, "consolidate", every=2)),
        every_n_episodes=2,
        clock=Clock(),
    )

    built.end_session(session(user_id="u7"))
    await built.drain()

    assert remember.session_ids == ["s-u7"]
