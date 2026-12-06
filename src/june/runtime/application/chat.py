"""Chat service: one user message in, one reply out, with memory around it.

Per message: recall memories, read the user's profile Facts and the Skills,
build the context, run the agent loop, save the answered Turn. Ending a
Session hands it to the Session closer, which works in the background. Each answered
Turn is also handed to the Turn extraction, which decides in the background what to remember.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

from june.conversation import Session, SessionStore, Turn
from june.llm import Message
from june.memory import (
    AffectEvent,
    AffectStore,
    Episode,
    Fact,
    PersonalityCore,
    Recall,
    SkillStore,
    VectorIndex,
)
from june.memory.ports import SearchFilter
from june.observability import (
    Metrics,
    Prices,
    ensure_trace,
    get_logger,
    metrics_context,
    request_context,
    run_scope,
)
from june.runtime.application.context import ContextBuilder, best_skill
from june.runtime.application.loop import AgentLoop
from june.runtime.application.persona_state import (
    HISTORY_WINDOW,
    build_persona_state,
    neutral_persona_state,
    render_persona_state,
    select_causes,
)
from june.runtime.application.record_feedback import RecordFeedback
from june.runtime.application.reply_tone import Regenerate, recover_tone
from june.runtime.application.session_closer import SessionCloser
from june.runtime.application.turn_extraction import TurnExtraction
from june.runtime.domain import LoopResult, LoopStop, TurnContext
from june.runtime.ports import ReplyRewriter, TextGuard, ToneGuard, TurnContextStore
from june.shared import Clock, DomainError, IdGenerator, SafetyDenied

RECALL_LIMIT = 5
MIN_RECALL_SIMILARITY = 0.1
_ACTIVE_FACTS = SearchFilter(kind="fact", active_only=True)
_SAVED_STOPS = frozenset({LoopStop.ANSWERED, LoopStop.TRUNCATED})
_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ChatReply:
    """The result of one `chat` call; `session` is unchanged unless a Turn was saved."""

    reply: str
    session: Session
    stop: LoopStop
    error_code: str | None = None


def _denied(session: Session, error: SafetyDenied) -> ChatReply:
    return ChatReply("", session, LoopStop.SAFETY_DENIED, error.code)


class ChatService:
    """Starts Sessions, answers messages and ends Sessions."""

    def __init__(
        self,
        *,
        sessions: SessionStore,
        context_builder: ContextBuilder,
        agent_loop: AgentLoop,
        recall: Recall,
        index: VectorIndex,
        skills: SkillStore,
        clock: Clock,
        ids: IdGenerator,
        closer: SessionCloser,
        extraction: TurnExtraction | None = None,
        feedback: RecordFeedback | None = None,
        turn_contexts: TurnContextStore | None = None,
        input_guard: TextGuard | None = None,
        reply_guard: TextGuard | None = None,
        metrics: Metrics | None = None,
        prices: Prices | None = None,
        affect: AffectStore | None = None,
        core: PersonalityCore | None = None,
        tone_guard: ToneGuard | None = None,
        rewriter: ReplyRewriter | None = None,
        emotions_enabled: bool = True,
    ) -> None:
        self._sessions = sessions
        self._context_builder = context_builder
        self._agent_loop = agent_loop
        self._recall = recall
        self._index = index
        self._skills = skills
        self._clock = clock
        self._ids = ids
        self._closer = closer
        self._extraction = extraction
        self._feedback = feedback
        self._turn_contexts = turn_contexts
        self._input_guard = input_guard
        self._reply_guard = reply_guard
        self._metrics = metrics
        self._prices = prices
        self._affect = affect
        self._core = core
        self._tone_guard = tone_guard
        self._rewriter = rewriter
        self._emotions_enabled = emotions_enabled

    def with_agent_loop(self, agent_loop: AgentLoop) -> "ChatService":
        """A new service that runs turns on `agent_loop`; this one is unchanged."""
        return ChatService(
            sessions=self._sessions,
            context_builder=self._context_builder,
            agent_loop=agent_loop,
            recall=self._recall,
            index=self._index,
            skills=self._skills,
            clock=self._clock,
            ids=self._ids,
            closer=self._closer,
            extraction=self._extraction,
            feedback=self._feedback,
            turn_contexts=self._turn_contexts,
            input_guard=self._input_guard,
            reply_guard=self._reply_guard,
            metrics=self._metrics,
            prices=self._prices,
            affect=self._affect,
            core=self._core,
            tone_guard=self._tone_guard,
            rewriter=self._rewriter,
            emotions_enabled=self._emotions_enabled,
        )

    async def start_session(self, user_id: str) -> Session:
        session = Session.start(user_id, self._ids.new_id(), self._clock.now())
        await self._sessions.save(session)
        return session

    async def chat(self, session: Session, message: str) -> ChatReply:
        if not message.strip():
            raise DomainError("message must not be blank")
        with (
            ensure_trace(self._ids),
            request_context(session_id=session.id, user_id=session.user_id),
            self._metrics_bound(),
            run_scope(self._prices),
        ):
            return await self._answer(session, message)

    def _metrics_bound(self) -> AbstractContextManager[None]:
        return metrics_context(self._metrics) if self._metrics is not None else nullcontext()

    def end_session(self, session: Session) -> None:
        if self._feedback is not None:
            self._feedback.schedule_abandon(session)
        self._closer.end_session(session)

    async def drain(self) -> None:
        if self._extraction is not None:
            await self._extraction.drain()
        if self._feedback is not None:
            await self._feedback.drain()
        await self._closer.drain()

    async def _persona_state(self, user_id: str) -> str:
        """The Persona state block, or "" when affect is not wired or the store fails."""
        if self._core is not None and not self._emotions_enabled:
            return neutral_persona_state(self._core)
        if self._affect is None or self._core is None:
            return ""
        try:
            snapshot = await self._affect.snapshot(user_id, self._clock.now())
            events = await self._affect.history(user_id, HISTORY_WINDOW)
            summaries = await self._cause_summaries(user_id, select_causes(events))
            return render_persona_state(
                build_persona_state(self._core, snapshot, events, summaries)
            )
        except Exception as exc:  # the block is optional: it must never fail the turn
            _log.warning("persona state omitted: %s", getattr(exc, "code", type(exc).__name__))
            return ""

    async def _cause_summaries(
        self, user_id: str, events: tuple[AffectEvent, ...]
    ) -> dict[str, str]:
        """Episode summaries for the causes; a failed lookup leaves kind phrases only."""
        summaries: dict[str, str] = {}
        try:
            for episode_id in dict.fromkeys(i for event in events for i in event.source_episodes):
                entry = await self._index.get(user_id, episode_id)
                if entry is not None and isinstance(entry.item, Episode):
                    summaries[episode_id] = entry.item.summary
        except Exception as exc:  # degrade to kind phrases, keep the snapshot words
            _log.warning("persona state summaries omitted: %s", type(exc).__name__)
            return {}
        return summaries

    async def _answer(self, session: Session, message: str) -> ChatReply:
        try:
            if self._input_guard is not None:
                message = await self._input_guard.check(message)
        except SafetyDenied as exc:
            return _denied(session, exc)
        memories = await self._recall.execute(
            session.user_id, message, limit=RECALL_LIMIT, min_similarity=MIN_RECALL_SIMILARITY
        )
        entries = await self._index.list(session.user_id, _ACTIVE_FACTS)
        profile = [
            entry.item
            for entry in entries
            if isinstance(entry.item, Fact) and entry.item.profile_key
        ]
        skills = await self._skills.list()

        def build(persona_state: str) -> tuple[Message, ...]:
            return self._context_builder.build(
                message,
                profile=profile,
                memories=memories,
                skills=skills,
                history=session.turns,
                persona_state=persona_state,
            )

        result = await self._agent_loop.run(build(await self._persona_state(session.user_id)))
        if result.stop not in _SAVED_STOPS or not result.reply.strip():
            return ChatReply("", session, result.stop, result.error_code)
        try:
            reply = result.reply
            if self._reply_guard is not None:
                reply = await self._reply_guard.check(reply)
        except SafetyDenied as exc:
            return _denied(session, exc)
        reply = await self._enforce_tone(reply, lambda: self._regenerate(build, result))
        turn = Turn(message, reply, self._clock.now(), self._ids.new_id())
        updated = session.with_turn(turn)
        await self._sessions.save(updated)
        if self._turn_contexts is not None:
            skill = best_skill(message, skills)
            self._turn_contexts.put(
                session.id,
                TurnContext(
                    turn.id,
                    skill.name if skill is not None else None,
                    tuple(m.item.id for m in memories),
                ),
            )
        if self._feedback is not None:
            await self._feedback.observe(session, turn)
        if self._extraction is not None:
            self._extraction.schedule(session.user_id, session.id, message, reply, turn.id)
        return ChatReply(reply, updated, result.stop)

    async def _enforce_tone(self, reply: str, regenerate: Regenerate) -> str:
        """The reply if it keeps to the tone policy, else its rewrite, regeneration or fallback."""
        if self._tone_guard is None:
            return reply
        category = await self._tone_guard.check_tone(reply)
        if category is None:
            return reply
        return await recover_tone(
            reply,
            category,
            tone_guard=self._tone_guard,
            reply_guard=self._reply_guard,
            rewriter=self._rewriter,
            regenerate=regenerate,
        )

    async def _regenerate(
        self, build: Callable[[str], tuple[Message, ...]], first_run: LoopResult
    ) -> str | None:
        """Rerun the turn in the neutral state; None unless it ended in an answer.

        None too when the first run called a tool: a rerun could repeat its side effects.
        Read-only tools block it too.
        """
        if any(message.tool_calls for message in first_run.added):
            return None
        neutral = neutral_persona_state(self._core) if self._core is not None else ""
        result = await self._agent_loop.run(build(neutral))
        return result.reply if result.stop in _SAVED_STOPS else None
