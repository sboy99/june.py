"""JobRunner behaviour through `run_once` with a fixed clock and fakes (SHIP-346)."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from june.agent import build_agent
from june.config import (
    DEFAULT_RUN_TIMEOUT_SECONDS,
    DEFAULT_SCHEDULER_MAX_CONCURRENT,
    DEFAULT_SCHEDULER_POLL_SECONDS,
    DEFAULT_SCHEDULER_SHUTDOWN_GRACE_SECONDS,
    Settings,
)
from june.conversation import Session
from june.conversation.adapters.in_memory import InMemorySessionStore
from june.llm.adapters.mock import MockChatModel
from june.runtime import AgentLoop, ChatReply, LoopStop
from june.scheduling import RUN_RETENTION, Job, JobKind, JobRun, JobRunner, SchedulerConfig
from june.scheduling.adapters.in_memory import InMemoryJobStore
from june.scheduling.adapters.in_memory_runs import InMemoryRunStore
from june.shared import FixedClock, PermanentAdapterError, SafetyDenied

pytestmark = pytest.mark.unit

START = datetime(2026, 1, 1, tzinfo=UTC)
DUE = START + timedelta(minutes=10, seconds=5)


class Ids:
    def __init__(self) -> None:
        self._n = 0

    def new_id(self) -> str:
        self._n += 1
        return f"id{self._n}"


@dataclass(frozen=True)
class Counts:
    episodes_consolidated: int = 2
    facts_stored: int = 1
    facts_skipped: int = 0


class FakeChat:
    """Scripted chat port: per-prompt behaviour; records sessions and concurrency."""

    def __init__(self, sessions: InMemorySessionStore, clock: FixedClock, ids: Ids) -> None:
        self.sessions = sessions
        self.clock = clock
        self.ids = ids
        self.stop = LoopStop.ANSWERED
        self.failures: dict[str, BaseException] = {}
        self.gate: asyncio.Event | None = None
        self.held: set[str] = set()
        self.session_gate: asyncio.Event | None = None
        self.active = 0
        self.peak = 0
        self.prompts: list[str] = []

    async def start_session(self, user_id: str) -> Session:
        if self.session_gate is not None:
            await self.session_gate.wait()
        session = Session.start(user_id, f"s{self.ids.new_id()}", self.clock.now())
        await self.sessions.save(session)
        return session

    async def chat(self, session: Session, message: str) -> ChatReply:
        self.prompts.append(message)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.gate is not None and (not self.held or message in self.held):
                await self.gate.wait()
            if message in self.failures:
                raise self.failures[message]
            return ChatReply(reply="ok", session=session, stop=self.stop)
        finally:
            self.active -= 1


class FakeConsolidation:
    def __init__(self) -> None:
        self.users: list[str] = []

    async def execute(self, user_id: str) -> Counts:
        self.users.append(user_id)
        return Counts()


def scheduler_config(**overrides: float) -> SchedulerConfig:
    defaults: dict[str, float] = {
        "max_concurrent": DEFAULT_SCHEDULER_MAX_CONCURRENT,
        "poll_seconds": DEFAULT_SCHEDULER_POLL_SECONDS,
        "shutdown_grace_seconds": DEFAULT_SCHEDULER_SHUTDOWN_GRACE_SECONDS,
        "run_timeout_seconds": DEFAULT_RUN_TIMEOUT_SECONDS,
    }
    return SchedulerConfig(**{**defaults, **overrides})  # type: ignore[arg-type]


class World:
    def __init__(self, **runner_options: float) -> None:
        self.clock = FixedClock(START)
        self.ids = Ids()
        self.jobs = InMemoryJobStore()
        self.runs = InMemoryRunStore()
        self.sessions = InMemorySessionStore()
        self.chat = FakeChat(self.sessions, self.clock, self.ids)
        self.consolidation = FakeConsolidation()
        self.runner = JobRunner(
            chat=self.chat,
            reflection=self.consolidation,
            sessions=self.sessions,
            jobs=self.jobs,
            runs=self.runs,
            clock=self.clock,
            ids=self.ids,
            config=scheduler_config(**runner_options),
        )

    async def add(self, prompt: str = "p", kind: JobKind = JobKind.PROMPT, user: str = "u1") -> Job:
        job = Job.create(
            user_id=user,
            name="n",
            prompt="" if kind is not JobKind.PROMPT else prompt,
            schedule="*/10 * * * *",
            clock=self.clock,
            ids=self.ids,
            kind=kind,
        )
        await self.jobs.add(job)
        return job

    async def run_due(self) -> list[JobRun]:
        self.clock.advance(timedelta(minutes=10, seconds=5))
        return await self.runner.run_once(self.clock.now())


async def test_due_prompt_job_runs_in_a_new_session_and_records_answered():
    world = await _world_with_job()

    [run] = await world.run_due()

    assert run.outcome == "answered" and run.finished_at is not None
    assert run.session_id is not None and world.chat.prompts == ["p"]
    assert await world.sessions.get(run.session_id) is not None
    assert await world.runs.list_recent(run.job_id, 10) == [run]


async def test_job_not_yet_due_does_not_run():
    world = await _world_with_job()

    assert await world.runner.run_once(START) == []


async def test_non_answered_stop_is_recorded_with_its_stop_value():
    world = await _world_with_job()
    world.chat.stop = LoopStop.TOKEN_BUDGET

    [run] = await world.run_due()

    assert run.outcome == "token_budget"


async def test_truncated_stop_is_recorded_as_truncated_not_answered():
    world = await _world_with_job()
    world.chat.stop = LoopStop.TRUNCATED

    [run] = await world.run_due()

    assert run.outcome == "truncated"


async def test_safety_denied_reply_is_recorded_with_error_code():
    world = await _world_with_job()

    async def denied(session: Session, message: str) -> ChatReply:
        return ChatReply(
            reply="", session=session, stop=LoopStop.SAFETY_DENIED, error_code="input_denied"
        )

    world.chat.chat = denied  # type: ignore[method-assign]

    [run] = await world.run_due()

    assert (run.outcome, run.error_code) == ("safety_denied", "input_denied")


async def test_failing_run_is_recorded_failed_and_other_jobs_still_run():
    world = await _world_with_job("bad")
    await world.add("good")
    world.chat.failures["bad"] = SafetyDenied("nope")

    runs = await world.run_due()

    outcomes = {r.outcome for r in runs}
    assert outcomes == {"failed", "answered"}
    failed = next(r for r in runs if r.outcome == "failed")
    assert failed.error_code is not None and failed.session_id is not None


async def test_unexpected_exception_is_recorded_failed_internal_error():
    world = await _world_with_job("boom")
    world.chat.failures["boom"] = RuntimeError("secret text")

    [run] = await world.run_due()

    assert (run.outcome, run.error_code) == ("failed", "internal_error")


async def test_hung_run_is_cut_by_the_timeout():
    world = World(run_timeout_seconds=0.05)
    await world.add()
    world.chat.gate = asyncio.Event()

    [run] = await world.run_due()

    assert (run.outcome, run.error_code) == ("failed", "run_timeout")
    assert run.session_id is not None


async def test_at_most_max_concurrent_runs_at_once():
    world = World(max_concurrent=2)
    for n in range(5):
        await world.add(f"p{n}")
    world.chat.gate = asyncio.Event()

    task = asyncio.ensure_future(world.run_due())
    for _ in range(20):
        await asyncio.sleep(0)
    assert world.chat.peak == 2
    world.chat.gate.set()
    runs = await task

    assert len(runs) == 5 and world.chat.peak == 2


async def test_consolidate_job_calls_consolidation_and_records_counts():
    world = World()
    await world.add(kind=JobKind.CONSOLIDATE, user="u9")

    [run] = await world.run_due()

    assert world.consolidation.users == ["u9"] and world.chat.prompts == []
    assert (run.outcome, run.episodes_consolidated, run.facts_stored, run.facts_skipped) == (
        "consolidated",
        2,
        1,
        0,
    )
    assert run.session_id is None


async def test_disabled_or_removed_job_does_not_run():
    world = World()
    disabled = await world.add("a")
    removed = await world.add("b")
    await world.jobs.set_enabled("u1", disabled.id, False, world.clock.now())
    await world.jobs.remove("u1", removed.id)

    assert await world.run_due() == []


async def test_job_runs_once_per_occurrence():
    world = await _world_with_job()

    assert len(await world.run_due()) == 1
    assert await world.runner.run_once(world.clock.now()) == []


async def test_pruning_the_oldest_run_deletes_its_session():
    world = await _world_with_job()
    first: JobRun | None = None
    for _ in range(RUN_RETENTION + 1):
        [run] = await world.run_due()
        first = first or run
    assert first is not None and first.session_id is not None

    kept = await world.runs.list_recent(first.job_id, RUN_RETENTION + 5)

    assert len(kept) == RUN_RETENTION and first.id not in {r.id for r in kept}
    assert await world.sessions.get(first.session_id) is None
    assert await world.sessions.get(kept[0].session_id or "") is not None


async def test_leftover_running_rows_become_interrupted_on_recover():
    world = World()
    await world.runs.save(JobRun(id="r1", job_id="j", occurrence=START, started_at=START))

    assert await world.runner.recover() == 1

    [run] = await world.runs.list_recent("j", 1)
    assert run.outcome == "interrupted"


async def test_cancelling_the_loop_after_grace_records_interrupted():
    world = World(shutdown_grace_seconds=0.01, poll_seconds=0.01)
    job = await world.add()
    world.chat.gate = asyncio.Event()
    world.clock.advance(timedelta(minutes=11))

    loop = asyncio.ensure_future(world.runner.run())
    for _ in range(50):
        await asyncio.sleep(0.01)
        if world.chat.active:
            break
    loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop

    [run] = await world.runs.list_recent(job.id, 1)
    assert run.outcome == "interrupted" and run.finished_at is not None


async def test_run_in_flight_finishes_within_grace_on_shutdown():
    world = World(shutdown_grace_seconds=5, poll_seconds=0.01)
    job = await world.add()
    world.chat.gate = asyncio.Event()
    world.clock.advance(timedelta(minutes=11))

    loop = asyncio.ensure_future(world.runner.run())
    for _ in range(50):
        await asyncio.sleep(0.01)
        if world.chat.active:
            break
    loop.cancel()
    await asyncio.sleep(0)
    world.chat.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await loop

    [run] = await world.runs.list_recent(job.id, 1)
    assert run.outcome == "answered"


async def test_run_record_failure_does_not_stop_the_runner():
    world = await _world_with_job()

    async def broken(run: JobRun) -> None:
        raise PermanentAdapterError("db down")

    world.runs.save = broken  # type: ignore[method-assign]

    assert await world.run_due() == []


async def _wait_until_active(world: World) -> None:
    for _ in range(100):
        await asyncio.sleep(0.01)
        if world.chat.active:
            return


async def test_queued_jobs_do_not_start_once_shutdown_begins():
    world = World(max_concurrent=1, shutdown_grace_seconds=5, poll_seconds=0.01)
    first = await world.add("first")
    second = await world.add("second")
    world.chat.gate = asyncio.Event()
    world.clock.advance(timedelta(minutes=11))

    loop = asyncio.ensure_future(world.runner.run())
    await _wait_until_active(world)
    loop.cancel()
    await asyncio.sleep(0.01)
    world.chat.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await loop

    recorded = [
        *await world.runs.list_recent(first.id, 5),
        *await world.runs.list_recent(second.id, 5),
    ]
    assert len(world.chat.prompts) == 1 and len(recorded) == 1


async def test_hung_session_start_is_cut_by_the_timeout():
    world = World(run_timeout_seconds=0.05)
    await world.add()
    world.chat.session_gate = asyncio.Event()

    [run] = await world.run_due()

    assert (run.outcome, run.error_code, run.session_id) == ("failed", "run_timeout", None)


async def test_slow_run_does_not_delay_later_ticks():
    world = World(shutdown_grace_seconds=0.01, poll_seconds=0.01)
    await world.add("slow")
    world.chat.gate = asyncio.Event()
    world.chat.held = {"slow"}
    world.clock.advance(timedelta(minutes=11))

    loop = asyncio.ensure_future(world.runner.run())
    await _wait_until_active(world)
    await world.add("later")
    world.clock.advance(timedelta(minutes=11))
    for _ in range(100):
        await asyncio.sleep(0.01)
        if "later" in world.chat.prompts:
            break
    loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop

    assert "later" in world.chat.prompts


async def test_cancelling_during_the_tick_stops_cleanly():
    world = World(poll_seconds=0.01)
    blocked = asyncio.Event()

    async def hang(now: datetime) -> list[Job]:
        await blocked.wait()
        return []

    world.jobs.list_due = hang  # type: ignore[method-assign]
    loop = asyncio.ensure_future(world.runner.run())
    await asyncio.sleep(0.02)
    loop.cancel()

    with pytest.raises(asyncio.CancelledError):
        await loop


async def test_interrupted_record_survives_a_second_cancellation():
    world = World()
    job = await world.add()
    world.chat.gate = asyncio.Event()
    real_update = world.runs.update

    async def slow_update(run: JobRun) -> None:
        await asyncio.sleep(0.05)
        await real_update(run)

    world.runs.update = slow_update  # type: ignore[method-assign]
    world.clock.advance(timedelta(minutes=11))
    task = asyncio.ensure_future(world.runner.run_once(world.clock.now()))
    await _wait_until_active(world)
    task.cancel()
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)

    [run] = await world.runs.list_recent(job.id, 1)
    assert run.outcome == "interrupted" and run.finished_at is not None


async def _world_with_job(prompt: str = "p") -> World:
    world = World()
    await world.add(prompt)
    return world


async def test_real_chat_service_run_stores_prompt_and_reply_without_ending_session(tmp_path):
    persona = tmp_path / "SOUL.md"
    persona.write_text("be kind", encoding="utf-8")
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))
    chat = app.chat_service.with_agent_loop(AgentLoop(MockChatModel(["done"]), None))
    world = World()
    runner = JobRunner(
        chat=chat,
        reflection=world.consolidation,
        sessions=app.session_store,
        jobs=world.jobs,
        runs=world.runs,
        clock=world.clock,
        ids=world.ids,
        config=scheduler_config(),
    )
    await world.add("say done")
    world.clock.advance(timedelta(minutes=11))

    [run] = await runner.run_once(world.clock.now())

    assert run.outcome == "answered" and run.session_id is not None
    saved = await app.session_store.get(run.session_id)
    assert saved is not None
    assert [(t.user_message, t.reply) for t in saved.turns] == [("say done", "done")]
    assert world.consolidation.users == []


async def test_each_job_run_carries_its_own_trace_id(log_output):
    _, lines = log_output
    world = await _world_with_job()
    await world.add(prompt="second")

    await world.run_due()

    finished = [line for line in lines() if line["message"] == "job run finished"]
    traces = {line["trace_id"] for line in finished}
    assert len(finished) == 2 and None not in traces and len(traces) == 2


async def test_reflect_job_kind_is_an_accepted_alias_and_runs_reflection():
    world = World()
    await world.add(kind=JobKind.REFLECT, user="u9")

    [run] = await world.run_due()

    assert world.consolidation.users == ["u9"] and world.chat.prompts == []
    assert run.outcome == "consolidated"
