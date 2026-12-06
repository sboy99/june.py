"""Run Eval cases through `build_agent` and the real chat loop, each in a fresh tmp world."""

import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from evals.cases import EvalCase
from evals.checks import Observation, run_check, validate_check
from evals.errors import EvalSetupError
from evals.report import CaseResult, RunReport, current_git_sha
from evals.soul import read_soul
from june.agent import Agent, build_agent
from june.config import Settings, load_settings
from june.conversation import Session
from june.memory import Episode, EventKind, Fact, FeedbackKind, Skill
from june.memory.ports import SearchFilter
from june.shared import ConfigError

SEED_SOURCE = "eval-seed"


def _write_workspace_files(case: EvalCase, workspace: Path) -> None:
    for relative, text in case.workspace_files:
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _case_settings(
    base: Settings,
    persona: Path,
    root: Path,
    *,
    extractor: bool = False,
    reflector: bool = False,
    emotions_enabled: bool = True,
) -> Settings:
    """`base` with persona, data and workspace pinned to `root`.

    A case that needs the Memory extractor turns it on only when the chat model is a real
    one (its key is reused); offline the extractor stays off and the case fails like any
    other case that needs a real model. The same holds for the Reflector (`reflect_before`).
    """
    update: dict[str, object] = {
        "persona_path": persona,
        "data_dir": root / "data",
        "workspace_dir": root / "workspace",
        "emotions_enabled": emotions_enabled,
    }
    if extractor and base.llm_provider == "openai":
        update["extractor_provider"] = "openai"
    if reflector and base.llm_provider == "openai":
        update["reflector_provider"] = "openai"
    return base.model_copy(update=update)


def _tools_called(app: Agent) -> frozenset[str]:
    return frozenset(tool for tool, _outcome in app.metrics.snapshot().tool_latency)


async def _record_texts(app: Agent) -> tuple[str, ...]:
    entries = await app.vector_index.list(app.settings.user_id, SearchFilter(active_only=True))
    return tuple(
        entry.item.text if isinstance(entry.item, Fact) else entry.item.summary
        for entry in entries
        if isinstance(entry.item, Fact | Episode)
    )


async def _skill_rates(case: EvalCase, app: Agent) -> tuple[tuple[str, float | None], ...]:
    return tuple(
        [
            (name, (await app.skill_stats.get(app.settings.user_id, name)).success_rate)
            for name, _d, _s in case.skills
        ]
    )


async def _end_and_reflect(app: Agent, session: Session) -> None:
    """End the Session (its Episode is stored in the background), then run one reflection."""
    app.chat_service.end_session(session)
    await app.chat_service.drain()
    await app.reflect.execute(app.settings.user_id)


async def _drive(case: EvalCase, app: Agent) -> Observation:
    user_id = app.settings.user_id
    session = await app.chat_service.start_session(user_id)
    for name, description, steps in case.skills:
        await app.skill_store.save(Skill(name, description, steps, datetime.now(UTC)))
    for fact in case.seed:
        await app.remember_fact.execute(user_id, fact, SEED_SOURCE, session_id=session.id)
    for kind in case.affect_events:
        await app.affect.record(
            user_id, EventKind(kind), session_id=session.id, source_episodes=(SEED_SOURCE,)
        )
    reply = None
    reply_ms: list[float] = []
    for number, message in enumerate(case.turns):
        if number in case.reflect_before:
            await _end_and_reflect(app, session)
            session = await app.chat_service.start_session(user_id)
        elif number in case.new_session_before:
            session = await app.chat_service.start_session(user_id)
        started = time.perf_counter()
        reply = await app.chat_service.chat(session, message)
        reply_ms.append((time.perf_counter() - started) * 1000)
        session = reply.session
        for after_turn, kind in case.feedback:
            if after_turn == number:
                await app.record_feedback.record(user_id, session.id, FeedbackKind(kind))
        await app.chat_service.drain()
    assert reply is not None  # a case always has at least one turn
    return Observation(
        reply.reply,
        str(reply.stop),
        _tools_called(app),
        await _record_texts(app),
        tuple(reply_ms),
        await _skill_rates(case, app),
    )


async def run_case(case: EvalCase, persona: Path, base: Settings) -> CaseResult:
    """Run one case; any failure to run is recorded as a failed case, never raised.

    A `ConfigError` is not a case failure: it propagates and aborts the run.
    """
    with tempfile.TemporaryDirectory(prefix="june-eval-") as tmp:
        root = Path(tmp)
        try:
            _write_workspace_files(case, root / "workspace")
            observation = await _drive(
                case,
                build_agent(
                    _case_settings(
                        base,
                        persona,
                        root,
                        extractor=case.extractor,
                        reflector=bool(case.reflect_before),
                        emotions_enabled=case.emotions_enabled,
                    )
                ),
            )
        except ConfigError:
            raise
        except Exception as exc:  # one broken case must not stop the run
            return CaseResult(case.id, case.category, False, (f"error: {exc!r}",), "error", "")
    failures = tuple(
        message for check in case.checks if (message := run_check(check, observation)) is not None
    )
    return CaseResult(
        case.id, case.category, not failures, failures, observation.stop, observation.reply
    )


async def run_cases(cases: tuple[EvalCase, ...], persona: Path) -> RunReport:
    """Run `cases` one after another and build the report."""
    if not cases:
        raise EvalSetupError("no cases to run")
    for check in (check for case in cases for check in case.checks):
        validate_check(check)
    started = datetime.now(UTC)
    soul = read_soul(persona)
    settings = load_settings()
    results = tuple([await run_case(case, persona, settings) for case in cases])
    return RunReport(
        started_at=started,
        soul=soul,
        git_sha=current_git_sha(),
        provider=settings.llm_provider,
        model=settings.llm_model,
        cases=results,
    )
