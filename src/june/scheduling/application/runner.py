"""The `JobRunner`: ticks, then runs each Claimed job and records a `JobRun` for it."""

import asyncio
import time
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol

from june.conversation import Session
from june.observability import ensure_trace, get_logger
from june.runtime import ChatReply, LoopStop
from june.scheduling.application.tick import tick
from june.scheduling.domain.job import REFLECT_KINDS, ClaimedJob
from june.scheduling.domain.run import (
    OUTCOME_CONSOLIDATED,
    OUTCOME_FAILED,
    OUTCOME_INTERRUPTED,
    JobRun,
)
from june.scheduling.domain.scheduler_config import SchedulerConfig
from june.scheduling.ports import JobStore, RunStore
from june.shared import AgentError, Clock, IdGenerator

_log = get_logger(__name__)

TIMEOUT_ERROR_CODE = "run_timeout"
INTERNAL_ERROR_CODE = "internal_error"


class ChatPort(Protocol):
    """What the runner needs of the Chat service."""

    async def start_session(self, user_id: str) -> Session: ...

    async def chat(self, session: Session, message: str) -> ChatReply: ...


class ReflectionCounts(Protocol):
    """The counts a Reflection reports."""

    @property
    def episodes_consolidated(self) -> int: ...

    @property
    def facts_stored(self) -> int: ...

    @property
    def facts_skipped(self) -> int: ...


class ReflectionPort(Protocol):
    """What the runner needs of Reflection."""

    async def execute(self, user_id: str) -> ReflectionCounts: ...


class SessionDeleter(Protocol):
    """What the runner needs to delete the Sessions of pruned runs."""

    async def delete(self, session_id: str) -> None: ...


@dataclass(frozen=True)
class _At:
    """A Clock stuck at one instant, so a Tick can run for a given `now`."""

    instant: datetime

    def now(self) -> datetime:
        return self.instant


class JobRunner:
    """Runs due Jobs through the Chat service (`prompt`) or Reflection (`consolidate` or `reflect`).

    A run whose Loop stop is not `answered` (budget, loop, model error, safety denial,
    `truncated`) is recorded with that stop and logged as a warning, like a `failed` run.
    Nothing is retried, and no failure stops other runs or the runner. Scheduled sessions
    are never ended, so they store no Episode and do not count toward Reflection.
    """

    def __init__(
        self,
        *,
        chat: ChatPort,
        reflection: ReflectionPort,
        sessions: SessionDeleter,
        jobs: JobStore,
        runs: RunStore,
        clock: Clock,
        ids: IdGenerator,
        config: SchedulerConfig,
    ) -> None:
        self._chat = chat
        self._reflection = reflection
        self._sessions = sessions
        self._jobs = jobs
        self._runs = runs
        self._clock = clock
        self._ids = ids
        self._config = config
        self._slots = asyncio.Semaphore(config.max_concurrent)
        self._closing = False

    def with_chat(self, chat: ChatPort) -> "JobRunner":
        """A new runner with the same settings and stores but another chat port."""
        return JobRunner(
            chat=chat,
            reflection=self._reflection,
            sessions=self._sessions,
            jobs=self._jobs,
            runs=self._runs,
            clock=self._clock,
            ids=self._ids,
            config=self._config,
        )

    async def recover(self) -> int:
        """Mark runs left `running` by a crash as `interrupted`; return how many."""
        return await self._runs.mark_interrupted(self._clock.now())

    async def run_once(self, now: datetime) -> list[JobRun]:
        """Do one Tick at `now`, run every Claimed job and return the finished runs."""
        tasks = await self._launch(now)
        finished = await asyncio.gather(*tasks)
        return [run for run in finished if run is not None]

    async def run(self) -> None:
        """Recover, then keep ticking until cancelled; on cancel, give runs the grace period."""
        await self.recover()
        in_flight: set[asyncio.Task[JobRun | None]] = set()
        try:
            while True:
                in_flight.update(await self._launch(self._clock.now()))
                in_flight = {task for task in in_flight if not task.done()}
                await asyncio.sleep(self._config.poll_seconds)
        except asyncio.CancelledError:
            self._closing = True
            await self._drain(in_flight)
            raise

    async def _launch(self, now: datetime) -> list["asyncio.Task[JobRun | None]"]:
        claimed = await tick(self._jobs, _At(now))
        return [asyncio.ensure_future(self._run_claimed(item)) for item in claimed]

    async def _drain(self, tasks: Collection["asyncio.Task[JobRun | None]"]) -> None:
        pending = {task for task in tasks if not task.done()}
        if not pending:
            return
        _, pending = await asyncio.wait(pending, timeout=self._config.shutdown_grace_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending)

    async def _run_claimed(self, claimed: ClaimedJob) -> JobRun | None:
        async with self._slots:
            if self._closing:
                return None
            with ensure_trace(self._ids):
                return await self._run_traced(claimed)

    async def _run_traced(self, claimed: ClaimedJob) -> JobRun | None:
        run = JobRun(
            id=self._ids.new_id(),
            job_id=claimed.job.id,
            occurrence=claimed.scheduled_for,
            started_at=self._clock.now(),
        )
        try:
            await self._runs.save(run)
        except Exception:
            _log.exception("could not record job run", extra={"job_id": run.job_id})
            return None
        started = time.monotonic()
        finished = await self._execute(claimed, run)
        await self._finish(claimed, finished, time.monotonic() - started)
        return finished

    async def _execute(self, claimed: ClaimedJob, run: JobRun) -> JobRun:
        try:
            async with asyncio.timeout(self._config.run_timeout_seconds):
                if claimed.job.kind in REFLECT_KINDS:
                    return await self._reflect(claimed, run)
                session = await self._chat.start_session(claimed.job.user_id)
                run = replace(run, session_id=session.id)
                return await self._prompt(claimed, run, session)
        except asyncio.CancelledError:
            interrupted = self._ended(run, OUTCOME_INTERRUPTED)
            await asyncio.shield(self._finish(claimed, interrupted, 0.0))
            raise
        except TimeoutError:
            return self._ended(run, OUTCOME_FAILED, error_code=TIMEOUT_ERROR_CODE)
        except AgentError as exc:
            return self._ended(run, OUTCOME_FAILED, error_code=exc.code)
        except Exception:
            _log.exception("job run crashed", extra={"job_id": run.job_id})
            return self._ended(run, OUTCOME_FAILED, error_code=INTERNAL_ERROR_CODE)

    async def _prompt(self, claimed: ClaimedJob, run: JobRun, session: Session) -> JobRun:
        reply = await self._chat.chat(session, claimed.job.prompt)
        return self._ended(run, reply.stop.value, error_code=reply.error_code)

    async def _reflect(self, claimed: ClaimedJob, run: JobRun) -> JobRun:
        result = await self._reflection.execute(claimed.job.user_id)
        return replace(
            self._ended(run, OUTCOME_CONSOLIDATED),
            episodes_consolidated=result.episodes_consolidated,
            facts_stored=result.facts_stored,
            facts_skipped=result.facts_skipped,
        )

    def _ended(self, run: JobRun, outcome: str, error_code: str | None = None) -> JobRun:
        return replace(run, outcome=outcome, finished_at=self._clock.now(), error_code=error_code)

    async def _finish(self, claimed: ClaimedJob, run: JobRun, seconds: float) -> None:
        """Log the outcome, store it, prune old runs and delete their Sessions."""
        succeeded = run.outcome in (LoopStop.ANSWERED.value, OUTCOME_CONSOLIDATED)
        log = _log.info if succeeded else _log.warning
        log(
            "job run finished",
            extra={
                "job_id": run.job_id,
                "kind": claimed.job.kind.value,
                "occurrence": run.occurrence.isoformat(),
                "session_id": run.session_id,
                "outcome": run.outcome,
                "error_code": run.error_code,
                "duration_seconds": round(seconds, 3),
            },
        )
        try:
            await self._runs.update(run)
            for session_id in await self._runs.prune(run.job_id):
                await self._sessions.delete(session_id)
        except Exception:
            _log.exception("could not finish recording job run", extra={"job_id": run.job_id})
