"""Composition root: the only place where the application is wired together."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

from june.agent_affect import build_affect_store, build_personality_core
from june.agent_feedback import build_feedback_stores, build_record_feedback
from june.agent_scheduling import build_job_runner, scheduled_chat
from june.agent_tone import build_tone_parts
from june.agent_tooling import (
    warn_unregistered_sub_agent_tools,
    wire_tooling,
)
from june.config import McpServerConfig, Settings
from june.conversation import SessionStore
from june.conversation.adapters.sqlite import SqliteSessionStore
from june.llm import ChatModel
from june.llm.adapters.mock import MockChatModel
from june.llm.adapters.openai_compatible import OpenAICompatibleChatModel
from june.memory import (
    AffectStore,
    Embedder,
    Extractor,
    FeedbackRecorder,
    Forget,
    GuardedSkillStore,
    MemoryExtractor,
    MemoryRouter,
    PersonalityCore,
    Recall,
    Reflect,
    Reflector,
    RememberConversation,
    RememberEpisode,
    RememberFact,
    SkillStatsStore,
    SkillStore,
    Summarizer,
    TrajectorySink,
    VectorIndex,
)
from june.memory.adapters.extractive_summarizer import ExtractiveSummarizer
from june.memory.adapters.file_skill_store import FileSkillStore
from june.memory.adapters.hashing_embedder import HashingEmbedder
from june.memory.adapters.in_memory_trajectory_sink import InMemoryTrajectorySink
from june.memory.adapters.noop_extractor import NoOpExtractor
from june.memory.adapters.noop_reflector import NoOpReflector
from june.memory.adapters.openai_embedder import OpenAICompatibleEmbedder
from june.memory.adapters.openai_extractor import OpenAICompatibleExtractor
from june.memory.adapters.openai_reflector import OpenAICompatibleReflector
from june.memory.adapters.openai_summarizer import OpenAICompatibleSummarizer
from june.memory.adapters.sqlite_index import SqliteVectorIndex
from june.memory.adapters.sqlite_skill_index import SqliteSkillIndex
from june.memory.domain import RecallWeights
from june.observability import Prices, current_context, get_logger
from june.observability.adapters.in_memory_metrics import InMemoryMetrics
from june.runtime import (
    AgentLoop,
    ChatService,
    ContextBuilder,
    RecordFeedback,
    SessionCloser,
    ToolRunner,
    TurnContextStore,
    TurnExtraction,
)
from june.safety import (
    InputGate,
    MemoryWriteGate,
    ProtectedPaths,
    ToolGate,
    injection_classifier,
    memory_write_classifier,
)
from june.scheduling import JobRunner, JobStore, RunStore
from june.scheduling.adapters.sqlite import SqliteJobStore
from june.scheduling.adapters.sqlite_runs import SqliteRunStore
from june.shared import (
    AgentError,
    Clock,
    ConfigError,
    DomainError,
    IdGenerator,
    PersonaNotFound,
    SystemClock,
    UuidGenerator,
)
from june.tooling import McpTransport, Sandbox, Tool, ToolRegistry
from june.tooling.adapters.docker_sandbox import DockerSandbox
from june.tooling.adapters.httpx_fetcher import HttpxFetcher
from june.tooling.adapters.in_memory_registry import InMemoryToolRegistry
from june.tooling.adapters.local_sandbox import LocalSandbox
from june.tooling.adapters.mcp_stdio import STARTUP_TIMEOUT_SECONDS, connect_stdio
from june.tooling.adapters.workspace_files import LocalWorkspaceFiles
from june.tooling.application.mcp_tools import build_mcp_tools
from june.tooling.application.tools.read_file import ReadFileTool
from june.tooling.application.tools.remember import RememberTool
from june.tooling.application.tools.run_command import RunCommandTool
from june.tooling.application.tools.web_fetch import WebFetchTool
from june.tooling.application.tools.write_file import WriteFileTool

_log = get_logger(__name__)
MEMORY_DB_FILE = "memory.db"
SKILLS_DIR = "skills"
SESSIONS_DB_FILE = "sessions.db"
JOBS_DB_FILE = "jobs.db"
AGENT_SOURCE = "agent"
NO_SESSION_MESSAGE = "a fact can only be remembered inside a session"


@dataclass(frozen=True)
class Agent:
    """The wired application."""

    settings: Settings
    soul: str
    chat_model: ChatModel
    embedder: Embedder
    vector_index: VectorIndex
    skill_store: SkillStore
    remember_fact: RememberFact
    remember_episode: RememberEpisode
    memory_router: MemoryRouter
    affect: AffectStore
    recall: Recall
    record_feedback: RecordFeedback
    feedback_recorder: FeedbackRecorder
    skill_stats: SkillStatsStore
    forget: Forget
    session_store: SessionStore
    job_store: JobStore
    run_store: RunStore
    job_runner: JobRunner
    context_builder: ContextBuilder
    agent_loop: AgentLoop
    session_closer: SessionCloser
    reflect: Reflect
    trajectory_sink: TrajectorySink
    chat_service: ChatService
    tool_gate: ToolGate
    tool_registry: ToolRegistry
    tool_runner: ToolRunner
    protected: ProtectedPaths
    base_tool_registry: ToolRegistry
    metrics: InMemoryMetrics
    mcp_transports: tuple[McpTransport, ...] = ()


def load_persona(settings: Settings) -> str:
    """Read the persona text from the configured path."""
    path = settings.persona_path
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PersonaNotFound(f"persona file not found or unreadable: {path}") from exc
    if not text.strip():
        raise PersonaNotFound(f"persona file is empty: {path}")
    return text


def build_chat_model(settings: Settings) -> ChatModel:
    """Build the chat model selected by `llm_provider`."""
    if settings.llm_provider == "mock":
        return MockChatModel(model=settings.llm_model)
    if settings.llm_api_key is None:
        raise ConfigError("invalid configuration: JUNE_LLM_API_KEY is required")
    return OpenAICompatibleChatModel(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def run_prices(settings: Settings) -> Prices:
    """The prices run cost uses; the mock provider costs nothing."""
    if settings.llm_provider == "mock":
        return Prices(0.0, 0.0)
    return Prices(settings.llm_input_price_per_mtok, settings.llm_output_price_per_mtok)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by `embedder_provider`."""
    if settings.embedder_provider == "hashing":
        return HashingEmbedder(settings.embedder_dimensions)
    api_key = settings.effective_embedder_api_key
    if api_key is None:
        raise ConfigError("invalid configuration: JUNE_EMBEDDER_API_KEY is required")
    return OpenAICompatibleEmbedder(
        model=settings.embedder_model,
        api_key=api_key.get_secret_value(),
        dimensions=settings.embedder_dimensions,
        asymmetric=settings.embedder_asymmetric,
        base_url=settings.effective_embedder_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_extractor(settings: Settings) -> Extractor:
    """Build the extractor selected by `extractor_provider`."""
    if settings.extractor_provider == "none":
        return NoOpExtractor()
    api_key = settings.effective_extractor_api_key
    if api_key is None:
        raise ConfigError("invalid configuration: JUNE_EXTRACTOR_API_KEY is required")
    return OpenAICompatibleExtractor(
        model=settings.extractor_model,
        api_key=api_key.get_secret_value(),
        base_url=settings.effective_extractor_base_url,
        json_mode=settings.summarizer_json_mode,
    )


def build_reflector(settings: Settings) -> Reflector:
    """Build the Reflector selected by `reflector_provider` (default: follows the summarizer)."""
    if settings.effective_reflector_provider == "none":
        return NoOpReflector()
    api_key = settings.effective_reflector_api_key
    if api_key is None:
        raise ConfigError("JUNE_REFLECTOR_API_KEY is required when the reflector is openai")
    return OpenAICompatibleReflector(
        model=settings.effective_reflector_model,
        api_key=api_key.get_secret_value(),
        base_url=settings.effective_reflector_base_url,
        json_mode=settings.summarizer_json_mode,
    )


def build_summarizer(settings: Settings) -> Summarizer:
    """Build the summarizer selected by `summarizer_provider`."""
    if settings.summarizer_provider == "extractive":
        return ExtractiveSummarizer()
    api_key = settings.effective_summarizer_api_key
    if api_key is None:
        raise ConfigError("invalid configuration: JUNE_SUMMARIZER_API_KEY is required")
    return OpenAICompatibleSummarizer(
        model=settings.summarizer_model,
        api_key=api_key.get_secret_value().strip(),
        base_url=settings.effective_summarizer_base_url,
        json_mode=settings.summarizer_json_mode,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_file_tools(
    workspace: Path, base_dir: Path, protected_roots: Sequence[Path]
) -> list[Tool]:
    """Create the Workspace and build the confined file tools over it."""
    try:
        workspace.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"workspace directory is not usable: {workspace}") from exc
    absolute_roots = tuple(base_dir / root for root in protected_roots)
    files = LocalWorkspaceFiles(workspace, absolute_roots)
    return [ReadFileTool(files), WriteFileTool(files)]


def build_sandbox(settings: Settings, workspace: Path) -> Sandbox:
    """Build the sandbox selected by `sandbox_backend`; nothing is started or checked here."""
    if settings.sandbox_backend == "local":
        return LocalSandbox(workspace, timeout_seconds=settings.sandbox_timeout_seconds)
    return DockerSandbox(
        workspace,
        image=settings.sandbox_image,
        timeout_seconds=settings.sandbox_timeout_seconds,
    )


def _ensure_data_dir(settings: Settings) -> None:
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"data directory is not usable: {settings.data_dir}") from exc


@dataclass(frozen=True)
class MemoryParts:
    """The memory and conversation stores and use cases that `build_agent` shares."""

    index: VectorIndex
    skill_store: SkillStore
    session_store: SessionStore
    remember_fact: RememberFact
    remember_episode: RememberEpisode
    memory_router: MemoryRouter
    affect: AffectStore
    recall: Recall
    closer: SessionCloser
    reflect: Reflect
    trajectory_sink: TrajectorySink
    extraction: TurnExtraction | None
    record_feedback: RecordFeedback
    feedback_recorder: FeedbackRecorder
    skill_stats: SkillStatsStore
    turn_contexts: TurnContextStore


def _build_recall(
    settings: Settings, index: VectorIndex, embedder: Embedder, clock: Clock
) -> Recall:
    return Recall(
        index,
        embedder,
        clock,
        half_life=timedelta(days=settings.recall_half_life_days),
        weights=RecallWeights(
            settings.recall_weight_relevance,
            settings.recall_weight_recency,
            settings.recall_weight_importance,
        ),
    )


def _build_memory(
    settings: Settings,
    embedder: Embedder,
    clock: Clock,
    ids: IdGenerator,
    guard: MemoryWriteGate,
    affect: AffectStore,
) -> MemoryParts:
    index = SqliteVectorIndex(settings.data_dir / MEMORY_DB_FILE)
    remember_fact = RememberFact(index, embedder, clock, ids, guard=guard)
    remember_episode = RememberEpisode(index, embedder, clock, ids, guard=guard)
    summarizer = build_summarizer(settings)
    recall = _build_recall(settings, index, embedder, clock)
    router = MemoryRouter(
        guard,
        remember_fact,
        remember_episode,
        affect,
        importance_threshold=settings.route_importance_threshold,
    )
    feedback = build_feedback_stores(settings.data_dir / MEMORY_DB_FILE)
    sink = InMemoryTrajectorySink()
    reflect = Reflect(
        index, build_reflector(settings), remember_fact, router, sink, feedback.recorder, guard
    )
    closer = SessionCloser(
        RememberConversation(summarizer, remember_episode),
        reflect,
        every_n_episodes=settings.effective_reflect_every_n_episodes,
        ids=ids,
    )
    extraction = (
        None
        if settings.extractor_provider == "none"
        else TurnExtraction(
            MemoryExtractor(build_extractor(settings), recall, router, remember_fact, guard),
            ids,
            feedback.recorder,
        )
    )
    sessions = SqliteSessionStore(settings.data_dir / SESSIONS_DB_FILE)
    return MemoryParts(
        index=index,
        skill_store=GuardedSkillStore(
            FileSkillStore(
                settings.data_dir / SKILLS_DIR,
                SqliteSkillIndex(settings.data_dir / MEMORY_DB_FILE),
            ),
            guard,
        ),
        session_store=sessions,
        remember_fact=remember_fact,
        remember_episode=remember_episode,
        memory_router=router,
        affect=affect,
        recall=recall,
        closer=closer,
        reflect=reflect,
        trajectory_sink=sink,
        extraction=extraction,
        record_feedback=build_record_feedback(
            feedback, sessions=sessions, index=index, clock=clock, ids=ids, extraction=extraction
        ),
        feedback_recorder=feedback.recorder,
        skill_stats=feedback.stats,
        turn_contexts=feedback.contexts,
    )


def _build_chat_service(
    memory: MemoryParts,
    context_builder: ContextBuilder,
    agent_loop: AgentLoop,
    clock: Clock,
    ids: IdGenerator,
    metrics: InMemoryMetrics,
    prices: Prices,
    core: PersonalityCore,
    settings: Settings,
    chat_model: ChatModel,
) -> ChatService:
    tone = build_tone_parts(settings, chat_model)
    return ChatService(
        sessions=memory.session_store,
        context_builder=context_builder,
        agent_loop=agent_loop,
        recall=memory.recall,
        index=memory.index,
        skills=memory.skill_store,
        clock=clock,
        ids=ids,
        closer=memory.closer,
        extraction=memory.extraction,
        feedback=memory.record_feedback,
        turn_contexts=memory.turn_contexts,
        input_guard=InputGate(injection_classifier()),
        reply_guard=tone.gate,
        metrics=metrics,
        prices=prices,
        affect=memory.affect,
        core=core,
        tone_guard=tone.gate,
        rewriter=tone.rewriter,
        emotions_enabled=settings.emotions_enabled,
    )


@dataclass(frozen=True)
class AgentFactSaver:
    """Fills the `FactSaver` port: saves Facts of one user through `RememberFact` as `agent`."""

    remember_fact: RememberFact
    user_id: str

    async def save(self, text: str, profile_key: str | None) -> str:
        session_id = current_context().session_id
        if session_id is None:
            raise DomainError(NO_SESSION_MESSAGE)
        fact = await self.remember_fact.execute(
            self.user_id, text, AGENT_SOURCE, profile_key, session_id=session_id
        )
        return fact.text


def build_base_registry(
    settings: Settings,
    base_dir: Path,
    protected_roots: Sequence[Path],
    remember_fact: RememberFact,
) -> ToolRegistry:
    """The built-in tools; `delegate` and MCP tools are added later."""
    remember = RememberTool(AgentFactSaver(remember_fact, settings.user_id))
    file_tools = build_file_tools(settings.workspace_dir, base_dir, protected_roots)
    sandbox = build_sandbox(settings, settings.workspace_dir)
    web_fetch = WebFetchTool(HttpxFetcher())
    return InMemoryToolRegistry([*file_tools, web_fetch, RunCommandTool(sandbox), remember])


def build_agent(settings: Settings) -> Agent:
    """Build the application from explicit settings; each part is built once and shared."""
    soul = load_persona(settings)
    _ensure_data_dir(settings)
    chat_model = build_chat_model(settings)
    clock, ids = SystemClock(), UuidGenerator()
    base_dir = Path.cwd()
    protected_roots = (settings.persona_path, settings.data_dir / SKILLS_DIR)
    protected = ProtectedPaths(base_dir, protected_roots)
    embedder = build_embedder(settings)
    memory_gate = MemoryWriteGate(memory_write_classifier(protected))
    affect = build_affect_store(settings, soul, clock, ids)
    memory = _build_memory(settings, embedder, clock, ids, memory_gate, affect)
    context_builder = ContextBuilder(soul)
    base_registry = build_base_registry(settings, base_dir, protected_roots, memory.remember_fact)
    tooling = wire_tooling(
        base_registry,
        settings=settings,
        chat_model=chat_model,
        protected=protected,
        mcp_pending=bool(settings.mcp_servers),
    )
    job_store = SqliteJobStore(settings.data_dir / JOBS_DB_FILE)
    run_store = SqliteRunStore(settings.data_dir / JOBS_DB_FILE)
    metrics = InMemoryMetrics()
    chat_service = _build_chat_service(
        memory,
        context_builder,
        tooling.agent_loop,
        clock,
        ids,
        metrics,
        run_prices(settings),
        build_personality_core(settings, soul),
        settings,
        chat_model,
    )
    job_runner = build_job_runner(
        chat_service=chat_service,
        chat_model=chat_model,
        tools=tooling.runner,
        reflection=memory.reflect,
        sessions=memory.session_store,
        job_store=job_store,
        run_store=run_store,
        settings=settings,
        clock=clock,
        ids=ids,
    )
    return Agent(
        settings=settings,
        soul=soul,
        chat_model=chat_model,
        embedder=embedder,
        vector_index=memory.index,
        skill_store=memory.skill_store,
        remember_fact=memory.remember_fact,
        remember_episode=memory.remember_episode,
        memory_router=memory.memory_router,
        affect=memory.affect,
        recall=memory.recall,
        record_feedback=memory.record_feedback,
        feedback_recorder=memory.feedback_recorder,
        skill_stats=memory.skill_stats,
        forget=Forget(memory.index),
        session_store=memory.session_store,
        job_store=job_store,
        run_store=run_store,
        job_runner=job_runner,
        context_builder=context_builder,
        agent_loop=tooling.agent_loop,
        session_closer=memory.closer,
        reflect=memory.reflect,
        trajectory_sink=memory.trajectory_sink,
        chat_service=chat_service,
        tool_gate=tooling.gate,
        tool_registry=tooling.registry,
        tool_runner=tooling.runner,
        protected=protected,
        base_tool_registry=base_registry,
        metrics=metrics,
    )


McpConnector = Callable[[McpServerConfig, Path], Awaitable[McpTransport]]


async def connect_mcp_server(config: McpServerConfig, workspace: Path) -> McpTransport:
    """Start one configured server over stdio and complete the handshake."""
    return await connect_stdio(
        name=config.name,
        command=config.command,
        args=config.args,
        env=config.env,
        workspace=workspace,
    )


async def _start_server(
    config: McpServerConfig, workspace: Path, connector: McpConnector
) -> tuple[McpTransport, list[Tool]] | None:
    """Connect and list one server's tools; a failure is logged and the server skipped."""
    try:
        transport = await connector(config, workspace)
    except AgentError as exc:
        _log.warning("mcp server %s skipped: %s", config.name, exc)
        return None
    try:
        async with asyncio.timeout(STARTUP_TIMEOUT_SECONDS):
            tools = await build_mcp_tools(transport)
    except (AgentError, TimeoutError) as exc:
        _log.warning("mcp server %s skipped: listing tools failed (%s)", config.name, exc)
        await transport.close()
        return None
    except BaseException:
        await transport.close()
        raise
    return transport, list(tools)


async def _optimize_index(index: VectorIndex) -> None:
    """Compact the search index; a failure is logged and never blocks startup."""
    try:
        await index.optimize()
    except Exception as exc:
        _log.warning("memory index optimize failed (%s)", type(exc).__name__)


async def start_mcp_servers(app: Agent, connector: McpConnector = connect_mcp_server) -> Agent:
    """Connect the configured MCP servers and return the agent with their tools registered.

    Called by the interface entry point before the first turn; `build_agent` starts nothing. It
    also runs `VectorIndex.optimize` once, keeping recall latency within budget after bulk loads. A
    server that fails to start or list its tools is logged and skipped. A tool name collision raises
    `ConfigError` after closing every server.
    """
    await _optimize_index(app.vector_index)
    workspace = app.settings.workspace_dir
    started = [
        s
        for config in app.settings.mcp_servers
        if (s := await _start_server(config, workspace, connector)) is not None
    ]
    if not started:
        warn_unregistered_sub_agent_tools(app.settings, app.tool_registry)
        return app
    transports = tuple(transport for transport, _ in started)
    try:
        base_registry = app.base_tool_registry.with_tools(
            tool for _, tools in started for tool in tools
        )
    except ValueError as exc:
        await asyncio.gather(*(t.close() for t in transports))
        raise ConfigError(f"invalid configuration: {exc}") from exc
    tooling = wire_tooling(
        base_registry,
        settings=app.settings,
        chat_model=app.chat_model,
        protected=app.protected,
        mcp_pending=False,
    )
    return replace(
        app,
        tool_registry=tooling.registry,
        base_tool_registry=base_registry,
        tool_gate=tooling.gate,
        tool_runner=tooling.runner,
        agent_loop=tooling.agent_loop,
        chat_service=app.chat_service.with_agent_loop(tooling.agent_loop),
        job_runner=app.job_runner.with_chat(
            scheduled_chat(app.chat_service, app.chat_model, tooling.runner, app.settings)
        ),
        mcp_transports=(*app.mcp_transports, *transports),
    )


async def stop_mcp_servers(app: Agent) -> None:
    """Close every MCP server transport the app started."""
    transports = app.mcp_transports
    outcomes = await asyncio.gather(*(t.close() for t in transports), return_exceptions=True)
    for transport, outcome in zip(transports, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            _log.warning(
                "mcp server %s: close failed (%s)", transport.server_name, type(outcome).__name__
            )
