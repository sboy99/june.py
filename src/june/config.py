"""Settings loaded from JUNE_-prefixed environment variables; the only environment reader."""

from datetime import timedelta
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.exceptions import SettingsError

from june.memory.domain import (
    DEFAULT_APPRAISAL_RULES,
    DEFAULT_BASELINE_AROUSAL,
    DEFAULT_BASELINE_VALENCE,
    DEFAULT_INITIAL_RAPPORT,
    DEFAULT_INITIAL_TRUST,
    DEFAULT_MOOD_HALF_LIFE,
    DEFAULT_RAPPORT_CAP,
    DEFAULT_TRUST_CAP,
    AppraisalRule,
    AppraisalTable,
    EventKind,
)
from june.runtime import Budget
from june.safety import ToneCap
from june.scheduling import SchedulerConfig
from june.shared import ConfigError

DEFAULT_USER_ID = "default"
DEFAULT_CONSOLIDATE_EVERY_N_EPISODES = 3
MAX_CONSOLIDATE_EVERY_N_EPISODES = 1000
DEFAULT_RECALL_WEIGHT_RELEVANCE = 0.6
DEFAULT_RECALL_WEIGHT_RECENCY = 0.25
DEFAULT_RECALL_WEIGHT_IMPORTANCE = 0.15
DEFAULT_RECALL_HALF_LIFE_DAYS = 30.0
DEFAULT_ROUTE_IMPORTANCE_THRESHOLD = 0.7
DEFAULT_SUB_AGENT_TOOLS = ("read_file", "web_fetch")
DELEGATE_TOOL_NAME = "delegate"
DEFAULT_SUB_AGENT_MAX_GOALS = 4
MAX_SUB_AGENT_GOALS = 16
DEFAULT_SUB_AGENT_MAX_STEPS = 5
MAX_SUB_AGENT_STEPS = 20
DEFAULT_SUB_AGENT_MAX_TOTAL_TOKENS = 20_000
MAX_SUB_AGENT_TOTAL_TOKENS = 1_000_000
DEFAULT_SUB_AGENT_TIMEOUT_SECONDS = 60.0
MAX_SUB_AGENT_TIMEOUT_SECONDS = 600
DEFAULT_SCHEDULER_MAX_CONCURRENT = 3
MAX_SCHEDULER_MAX_CONCURRENT = 32
DEFAULT_SCHEDULER_POLL_SECONDS = 30.0
DEFAULT_SCHEDULER_SHUTDOWN_GRACE_SECONDS = 30.0
MAX_SCHEDULER_SECONDS = 3600
DEFAULT_SCHEDULED_MAX_STEPS = 10
MAX_SCHEDULED_MAX_STEPS = 20
DEFAULT_SCHEDULED_MAX_TOTAL_TOKENS = 50_000
MAX_SCHEDULED_MAX_TOTAL_TOKENS = 1_000_000
DEFAULT_SCHEDULED_TIMEOUT_SECONDS = 120.0
RUN_TIMEOUT_MARGIN_SECONDS = 5.0
DEFAULT_RUN_TIMEOUT_SECONDS = DEFAULT_SCHEDULED_TIMEOUT_SECONDS + RUN_TIMEOUT_MARGIN_SECONDS
MAX_SCHEDULED_TIMEOUT_SECONDS = 3600
SECONDS_PER_HOUR = 3600
DEFAULT_AFFECT_HALF_LIFE_HOURS = DEFAULT_MOOD_HALF_LIFE.total_seconds() / SECONDS_PER_HOUR
MAX_AFFECT_HALF_LIFE_HOURS = 24 * 365
MCP_SERVER_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$"


class McpServerConfig(BaseModel):
    """One MCP server the operator chose: how to start it and the variables it may see."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=MCP_SERVER_NAME_PATTERN)
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_command(self) -> Self:
        if not self.command.strip():
            raise ValueError("mcp server command is blank")
        return self


class AppraisalDeltas(BaseModel):
    """The deltas of one event kind as an operator writes them in `JUNE_AFFECT_APPRAISALS`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rapport: float = Field(default=0.0, ge=-1, le=1)
    trust: float = Field(default=0.0, ge=-1, le=1)
    valence: float = Field(default=0.0, ge=-1, le=1)
    arousal: float = Field(default=0.0, ge=-1, le=1)


class Settings(BaseSettings):
    """Application settings, read from the environment and an optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="JUNE_", env_file=".env", extra="ignore", frozen=True
    )

    persona_path: Path = Path("persona/SOUL.md")
    data_dir: Path = Path(".june/data")
    workspace_dir: Path = Path(".june/workspace")
    log_level: str = "INFO"
    user_id: str = Field(default=DEFAULT_USER_ID, min_length=1, pattern=r"\S")
    llm_provider: Literal["mock", "openai"] = "mock"
    llm_model: str = "mock"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_input_price_per_mtok: float | None = Field(default=None, ge=0)
    llm_output_price_per_mtok: float | None = Field(default=None, ge=0)
    embedder_provider: Literal["hashing", "openai"] = "hashing"
    embedder_model: str = "text-embedding-3-small"
    embedder_dimensions: int = Field(default=256, ge=1, le=8192)
    embedder_api_key: SecretStr | None = None
    embedder_base_url: str | None = None
    embedder_asymmetric: bool = False
    summarizer_provider: Literal["extractive", "openai"] = "extractive"
    summarizer_model: str = "gpt-4o-mini"
    summarizer_distill_model: str | None = None
    summarizer_api_key: SecretStr | None = None
    summarizer_base_url: str | None = None
    summarizer_json_mode: bool = True
    # auto follows the summarizer: openai when `summarizer_provider` is openai, else none.
    reflector_provider: Literal["auto", "none", "openai"] = "auto"
    reflector_model: str | None = None
    reflector_api_key: SecretStr | None = None
    reflector_base_url: str | None = None
    extractor_provider: Literal["none", "openai"] = "none"
    extractor_model: str = "gpt-4o-mini"
    extractor_api_key: SecretStr | None = None
    extractor_base_url: str | None = None
    consolidate_every_n_episodes: int = Field(
        default=DEFAULT_CONSOLIDATE_EVERY_N_EPISODES, ge=1, le=MAX_CONSOLIDATE_EVERY_N_EPISODES
    )
    # JUNE_REFLECT_EVERY_N_EPISODES wins; JUNE_CONSOLIDATE_EVERY_N_EPISODES is the fallback.
    reflect_every_n_episodes: int | None = Field(
        default=None, ge=1, le=MAX_CONSOLIDATE_EVERY_N_EPISODES
    )
    recall_weight_relevance: float = Field(default=DEFAULT_RECALL_WEIGHT_RELEVANCE, ge=0)
    recall_weight_recency: float = Field(default=DEFAULT_RECALL_WEIGHT_RECENCY, ge=0)
    recall_weight_importance: float = Field(default=DEFAULT_RECALL_WEIGHT_IMPORTANCE, ge=0)
    recall_half_life_days: float = Field(default=DEFAULT_RECALL_HALF_LIFE_DAYS, gt=0)
    route_importance_threshold: float = Field(
        default=DEFAULT_ROUTE_IMPORTANCE_THRESHOLD, ge=0, le=1
    )
    affect_enabled: bool = True
    affect_baseline_valence: float = Field(default=DEFAULT_BASELINE_VALENCE, ge=-1, le=1)
    affect_baseline_arousal: float = Field(default=DEFAULT_BASELINE_AROUSAL, ge=0, le=1)
    affect_initial_rapport: float = Field(default=DEFAULT_INITIAL_RAPPORT, ge=0, le=1)
    affect_initial_trust: float = Field(default=DEFAULT_INITIAL_TRUST, ge=0, le=1)
    affect_mood_half_life_hours: float = Field(
        default=DEFAULT_AFFECT_HALF_LIFE_HOURS, gt=0, le=MAX_AFFECT_HALF_LIFE_HOURS
    )
    affect_rapport_cap: float = Field(default=DEFAULT_RAPPORT_CAP, ge=0, le=1)
    affect_trust_cap: float = Field(default=DEFAULT_TRUST_CAP, ge=0, le=1)
    affect_appraisals: dict[EventKind, AppraisalDeltas] = Field(default_factory=dict)
    emotions_enabled: bool = True
    tone_max_intensity: ToneCap = ToneCap.FIRM
    sandbox_backend: Literal["local", "docker"] = "docker"
    sandbox_image: str = Field(default="python:3.12-slim", pattern=r"^[A-Za-z0-9][^\s]*$")
    sandbox_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    mcp_servers: tuple[McpServerConfig, ...] = ()
    sub_agent_tools: tuple[str, ...] = DEFAULT_SUB_AGENT_TOOLS
    sub_agent_max_goals: int = Field(
        default=DEFAULT_SUB_AGENT_MAX_GOALS, ge=1, le=MAX_SUB_AGENT_GOALS
    )
    sub_agent_max_steps: int = Field(
        default=DEFAULT_SUB_AGENT_MAX_STEPS, ge=1, le=MAX_SUB_AGENT_STEPS
    )
    sub_agent_max_total_tokens: int = Field(
        default=DEFAULT_SUB_AGENT_MAX_TOTAL_TOKENS, ge=1, le=MAX_SUB_AGENT_TOTAL_TOKENS
    )
    sub_agent_timeout_seconds: float = Field(
        default=DEFAULT_SUB_AGENT_TIMEOUT_SECONDS, gt=0, le=MAX_SUB_AGENT_TIMEOUT_SECONDS
    )
    scheduler_max_concurrent: int = Field(
        default=DEFAULT_SCHEDULER_MAX_CONCURRENT, ge=1, le=MAX_SCHEDULER_MAX_CONCURRENT
    )
    scheduler_poll_seconds: float = Field(
        default=DEFAULT_SCHEDULER_POLL_SECONDS, gt=0, le=MAX_SCHEDULER_SECONDS
    )
    scheduler_shutdown_grace_seconds: float = Field(
        default=DEFAULT_SCHEDULER_SHUTDOWN_GRACE_SECONDS, ge=0, le=MAX_SCHEDULER_SECONDS
    )
    scheduled_max_steps: int = Field(
        default=DEFAULT_SCHEDULED_MAX_STEPS, ge=1, le=MAX_SCHEDULED_MAX_STEPS
    )
    scheduled_max_total_tokens: int = Field(
        default=DEFAULT_SCHEDULED_MAX_TOTAL_TOKENS, ge=1, le=MAX_SCHEDULED_MAX_TOTAL_TOKENS
    )
    scheduled_timeout_seconds: float = Field(
        default=DEFAULT_SCHEDULED_TIMEOUT_SECONDS, gt=0, le=MAX_SCHEDULED_TIMEOUT_SECONDS
    )

    @property
    def scheduled_budget(self) -> Budget:
        """The Budget each Scheduled run's Loop runs under."""
        return Budget(
            max_steps=self.scheduled_max_steps,
            max_total_tokens=self.scheduled_max_total_tokens,
            max_seconds=self.scheduled_timeout_seconds,
        )

    @property
    def scheduler_config(self) -> SchedulerConfig:
        """The settings the Job runner runs under; a run may outlast its Budget by a margin."""
        return SchedulerConfig(
            max_concurrent=self.scheduler_max_concurrent,
            poll_seconds=self.scheduler_poll_seconds,
            shutdown_grace_seconds=self.scheduler_shutdown_grace_seconds,
            run_timeout_seconds=self.scheduled_timeout_seconds + RUN_TIMEOUT_MARGIN_SECONDS,
        )

    @property
    def effective_tone_cap(self) -> ToneCap:
        """The cap in force: `none` when emotions are off, else `JUNE_TONE_MAX_INTENSITY`."""
        return self.tone_max_intensity if self.emotions_enabled else ToneCap.NONE

    @property
    def affect_mood_half_life(self) -> timedelta:
        """How long the mood takes to close half of its distance to the baseline."""
        return timedelta(hours=self.affect_mood_half_life_hours)

    @property
    def affect_appraisal_table(self) -> AppraisalTable:
        """The defaults with the kinds named in `JUNE_AFFECT_APPRAISALS` replaced."""
        overrides = {
            kind: AppraisalRule(d.rapport, d.trust, d.valence, d.arousal)
            for kind, d in self.affect_appraisals.items()
        }
        return AppraisalTable({**DEFAULT_APPRAISAL_RULES, **overrides})

    @property
    def sub_agent_budget(self) -> Budget:
        """The Budget each Sub-agent runs under."""
        return Budget(
            max_steps=self.sub_agent_max_steps,
            max_total_tokens=self.sub_agent_max_total_tokens,
            max_seconds=self.sub_agent_timeout_seconds,
        )

    @property
    def effective_embedder_api_key(self) -> SecretStr | None:
        """The embedder key, falling back to the LLM key."""
        return self.embedder_api_key or self.llm_api_key

    @property
    def effective_embedder_base_url(self) -> str | None:
        """The embedder base URL, falling back to the LLM base URL."""
        return self.embedder_base_url or self.llm_base_url

    @property
    def effective_summarizer_api_key(self) -> SecretStr | None:
        """The summarizer key, falling back to the LLM key."""
        return self.summarizer_api_key or self.llm_api_key

    @property
    def effective_summarizer_base_url(self) -> str | None:
        """The summarizer base URL, falling back to the LLM base URL."""
        return self.summarizer_base_url or self.llm_base_url

    @property
    def effective_reflector_provider(self) -> Literal["none", "openai"]:
        """The Reflector provider; by default it follows the summarizer provider."""
        if self.reflector_provider != "auto":
            return self.reflector_provider
        return "openai" if self.summarizer_provider == "openai" else "none"

    @property
    def effective_reflector_model(self) -> str:
        """The Reflector model, falling back to the distill model, then the summarizer model."""
        return self.reflector_model or self.summarizer_distill_model or self.summarizer_model

    @property
    def effective_reflector_api_key(self) -> SecretStr | None:
        """The Reflector key, falling back to the summarizer's (and so the LLM key)."""
        return self.reflector_api_key or self.effective_summarizer_api_key

    @property
    def effective_reflector_base_url(self) -> str | None:
        """The Reflector base URL, falling back to the summarizer's (and so the LLM URL)."""
        return self.reflector_base_url or self.effective_summarizer_base_url

    @property
    def effective_reflect_every_n_episodes(self) -> int:
        """Pending Episodes that trigger reflection (new variable first, old one as fallback)."""
        return self.reflect_every_n_episodes or self.consolidate_every_n_episodes

    @property
    def effective_extractor_api_key(self) -> SecretStr | None:
        """The extractor key, falling back to the summarizer's (and so the LLM key)."""
        return self.extractor_api_key or self.effective_summarizer_api_key

    @property
    def effective_extractor_base_url(self) -> str | None:
        """The extractor base URL, falling back to the summarizer's (and so the LLM URL)."""
        return self.extractor_base_url or self.effective_summarizer_base_url

    @field_validator("llm_input_price_per_mtok", "llm_output_price_per_mtok", mode="before")
    @classmethod
    def _blank_price_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _require_a_recall_weight(self) -> Self:
        weights = (
            self.recall_weight_relevance,
            self.recall_weight_recency,
            self.recall_weight_importance,
        )
        if not any(weights):
            raise ValueError("at least one JUNE_RECALL_WEIGHT_* must be above zero")
        return self

    @model_validator(mode="after")
    def _require_credentials_for_real_summarizer(self) -> Self:
        if self.summarizer_provider == "extractive":
            return self
        key = self.effective_summarizer_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("JUNE_SUMMARIZER_API_KEY is required when summarizer_provider=openai")
        if not self.summarizer_model.strip():
            raise ValueError("JUNE_SUMMARIZER_MODEL is required when summarizer_provider=openai")
        return self

    @model_validator(mode="after")
    def _require_credentials_for_real_reflector(self) -> Self:
        if self.effective_reflector_provider == "none":
            return self
        key = self.effective_reflector_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("JUNE_REFLECTOR_API_KEY is required when reflector_provider=openai")
        if not self.effective_reflector_model.strip():
            raise ValueError("JUNE_REFLECTOR_MODEL is required when reflector_provider=openai")
        return self

    @model_validator(mode="after")
    def _require_credentials_for_real_extractor(self) -> Self:
        if self.extractor_provider == "none":
            return self
        key = self.effective_extractor_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("JUNE_EXTRACTOR_API_KEY is required when extractor_provider=openai")
        if not self.extractor_model.strip():
            raise ValueError("JUNE_EXTRACTOR_MODEL is required when extractor_provider=openai")
        return self

    @model_validator(mode="after")
    def _require_valid_sub_agent_tools(self) -> Self:
        if any(not name.strip() for name in self.sub_agent_tools):
            raise ValueError("JUNE_SUB_AGENT_TOOLS has a blank tool name")
        if DELEGATE_TOOL_NAME in self.sub_agent_tools:
            raise ValueError("JUNE_SUB_AGENT_TOOLS must not list delegate (depth limit is 1)")
        return self

    @model_validator(mode="after")
    def _require_unique_mcp_server_names(self) -> Self:
        names = [server.name for server in self.mcp_servers]
        if len(set(names)) != len(names):
            raise ValueError("JUNE_MCP_SERVERS has duplicate server names")
        return self

    @model_validator(mode="after")
    def _require_credentials_for_real_embedder(self) -> Self:
        if self.embedder_provider == "hashing":
            return self
        key = self.effective_embedder_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("JUNE_EMBEDDER_API_KEY is required when embedder_provider=openai")
        if not self.embedder_model.strip():
            raise ValueError("JUNE_EMBEDDER_MODEL is required when embedder_provider=openai")
        return self

    @model_validator(mode="after")
    def _require_credentials_for_real_provider(self) -> Self:
        if self.llm_provider == "mock":
            return self
        if self.llm_api_key is None or not self.llm_api_key.get_secret_value().strip():
            raise ValueError(f"JUNE_LLM_API_KEY is required when llm_provider={self.llm_provider}")
        if not self.llm_model.strip():
            raise ValueError(f"JUNE_LLM_MODEL is required when llm_provider={self.llm_provider}")
        return self


def load_settings() -> Settings:
    """Load settings, reporting invalid values as a `ConfigError`."""
    try:
        return Settings()
    except SettingsError as exc:
        raise ConfigError("invalid configuration: a JUNE_ setting is not valid JSON") from exc
    except ValidationError as exc:
        problems = "; ".join(_describe_problem(err["loc"], err["msg"]) for err in exc.errors())
        raise ConfigError(f"invalid configuration: {problems}") from exc


def _describe_problem(location: tuple[int | str, ...], message: str) -> str:
    """Render one validation problem; model-level errors have no field location."""
    if not location:
        return message.removeprefix("Value error, ")
    return f"{'.'.join(str(part) for part in location)}: {message}"
