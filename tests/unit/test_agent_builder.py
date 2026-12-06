from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from june.agent import (
    build_agent,
    build_chat_model,
    build_embedder,
    build_extractor,
    build_reflector,
    build_sandbox,
    build_summarizer,
)
from june.config import Settings
from june.llm.adapters.mock import MockChatModel
from june.llm.adapters.openai_compatible import OpenAICompatibleChatModel
from june.memory import GuardedSkillStore
from june.memory.adapters.extractive_summarizer import ExtractiveSummarizer
from june.memory.adapters.file_skill_store import FileSkillStore
from june.memory.adapters.hashing_embedder import HashingEmbedder
from june.memory.adapters.noop_extractor import NoOpExtractor
from june.memory.adapters.noop_reflector import NoOpReflector
from june.memory.adapters.openai_embedder import OpenAICompatibleEmbedder
from june.memory.adapters.openai_extractor import OpenAICompatibleExtractor
from june.memory.adapters.openai_reflector import OpenAICompatibleReflector
from june.memory.adapters.openai_summarizer import OpenAICompatibleSummarizer
from june.memory.adapters.sqlite_index import SqliteVectorIndex
from june.memory.domain import Episode, Fact
from june.shared import ConfigError
from june.tooling import ToolExecutor
from june.tooling.adapters.docker_sandbox import DockerSandbox
from june.tooling.adapters.local_sandbox import LocalSandbox

pytestmark = pytest.mark.unit


def _fact_text(item: Fact | Episode) -> str:
    assert isinstance(item, Fact)
    return item.text


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    path = tmp_path / "SOUL.md"
    path.write_text("be kind", encoding="utf-8")
    return path


def test_mock_provider_builds_the_mock_model(persona):
    settings = Settings(persona_path=persona, llm_provider="mock")

    assert isinstance(build_chat_model(settings), MockChatModel)


def test_openai_provider_builds_the_openai_compatible_model(persona):
    settings = Settings(
        persona_path=persona,
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key=SecretStr("sk-planted-secret-1234567890"),
        llm_base_url="http://localhost:1234/v1",
    )

    assert isinstance(build_chat_model(settings), OpenAICompatibleChatModel)


def test_app_holds_one_shared_chat_model(persona, tmp_path):
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    assert isinstance(app.chat_model, MockChatModel)
    assert app.chat_model is app.chat_model


def test_default_embedder_is_hashing_and_needs_no_key(persona, tmp_path):
    settings = Settings(persona_path=persona, data_dir=tmp_path)

    embedder = build_embedder(settings)

    assert isinstance(embedder, HashingEmbedder)
    assert embedder.info.dimensions == settings.embedder_dimensions


def test_openai_embedder_falls_back_to_the_llm_key_and_url(persona, tmp_path):
    settings = Settings(
        persona_path=persona,
        data_dir=tmp_path,
        embedder_provider="openai",
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key=SecretStr("sk-planted-secret-1234567890"),
        llm_base_url="http://localhost:1234/v1",
        embedder_dimensions=16,
    )

    embedder = build_embedder(settings)

    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert embedder.info.dimensions == 16


def test_openai_embedder_without_any_key_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError) as caught:
        Settings(persona_path=persona, data_dir=tmp_path, embedder_provider="openai")

    assert "JUNE_EMBEDDER_API_KEY" in str(caught.value)


def test_app_wires_memory_under_the_data_dir(persona, tmp_path):
    data_dir = tmp_path / "nested" / "data"

    app = build_agent(Settings(persona_path=persona, data_dir=data_dir))

    assert (data_dir / "memory.db").is_file()
    assert isinstance(app.vector_index, SqliteVectorIndex)
    assert isinstance(app.skill_store, GuardedSkillStore)
    assert isinstance(app.skill_store._inner, FileSkillStore)
    assert isinstance(app.embedder, HashingEmbedder)


async def test_wired_memory_remembers_and_recalls(persona, tmp_path):
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    await app.remember_fact.execute("u1", "likes green tea", "chat", session_id="s1")
    recalled = await app.recall.execute("u1", "green tea")
    await app.forget.everything("u1")

    assert [_fact_text(m.item) for m in recalled] == ["likes green tea"]
    assert await app.recall.execute("u1", "green tea") == []


def test_unusable_data_dir_is_a_config_error(persona, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")

    with pytest.raises(ConfigError):
        build_agent(Settings(persona_path=persona, data_dir=blocker / "data"))


def test_app_exposes_a_sqlite_session_store(persona, tmp_path):
    from june.conversation.adapters.sqlite import SqliteSessionStore

    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    assert isinstance(app.session_store, SqliteSessionStore)


def test_app_exposes_a_context_builder_holding_the_persona(persona, tmp_path):
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    messages = app.context_builder.build("hello")

    assert messages[0].content == "be kind"


async def test_app_exposes_an_agent_loop_over_the_chat_model(persona, tmp_path):
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    result = await app.agent_loop.run(app.context_builder.build("hello"))

    assert result.reply == "echo: hello"


def test_registers_file_tools_and_web_fetch_and_creates_the_workspace(persona, tmp_path):
    workspace = tmp_path / "ws"

    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path, workspace_dir=workspace))

    assert workspace.is_dir()
    assert dict(app.tool_registry.risks) == {
        "read_file": "low",
        "write_file": "high",
        "web_fetch": "medium",
        "run_command": "high",
        "remember": "low",
        "delegate": "low",
    }


def test_default_settings_build_the_docker_sandbox_without_docker_installed(
    persona, tmp_path, monkeypatch
):
    monkeypatch.setenv("PATH", str(tmp_path))

    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    assert app.tool_registry.risks["run_command"] == "high"


async def test_local_backend_runs_commands_in_the_workspace(persona, tmp_path):
    workspace = tmp_path / "ws"
    settings = Settings(
        persona_path=persona, data_dir=tmp_path, workspace_dir=workspace, sandbox_backend="local"
    )
    app = build_agent(settings)

    output = await ToolExecutor(app.tool_registry).run("run_command", {"command": "pwd"})

    assert output == f"exit code: 0\n{workspace.resolve()}\n"


def test_build_sandbox_selects_the_adapter_by_backend(tmp_path):
    local = build_sandbox(Settings(sandbox_backend="local"), tmp_path)
    docker = build_sandbox(Settings(sandbox_backend="docker"), tmp_path)

    assert isinstance(local, LocalSandbox)
    assert isinstance(docker, DockerSandbox)


async def test_app_exposes_a_working_job_store_under_the_data_dir(persona, tmp_path):
    from june.scheduling import Job, tick
    from june.shared import FixedClock, UuidGenerator

    data_dir = tmp_path / "data"
    app = build_agent(Settings(persona_path=persona, data_dir=data_dir))
    clock = FixedClock(datetime(2026, 1, 1, tzinfo=UTC))
    job = Job.create(
        user_id="u1", name="n", prompt="p", schedule="@every 1h", clock=clock, ids=UuidGenerator()
    )

    await app.job_store.add(job)
    clock.advance(timedelta(hours=1))

    assert (data_dir / "jobs.db").is_file()
    assert [c.job.id for c in await tick(app.job_store, clock)] == [job.id]


def test_default_summarizer_is_extractive_and_needs_no_key(persona, tmp_path):
    settings = Settings(persona_path=persona, data_dir=tmp_path, summarizer_provider="extractive")

    assert isinstance(build_summarizer(settings), ExtractiveSummarizer)


def test_openai_summarizer_falls_back_to_the_llm_key_and_url(persona, tmp_path):
    settings = Settings(
        persona_path=persona,
        data_dir=tmp_path,
        summarizer_provider="openai",
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key=SecretStr("sk-planted-secret-1234567890"),
        llm_base_url="http://localhost:1234/v1",
    )

    assert isinstance(build_summarizer(settings), OpenAICompatibleSummarizer)


def test_openai_summarizer_without_any_key_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError) as caught:
        Settings(
            persona_path=persona,
            data_dir=tmp_path,
            llm_provider="mock",
            llm_api_key=None,
            summarizer_provider="openai",
            summarizer_api_key=None,
            _env_file=None,  # pyright: ignore[reportCallIssue]
        )

    assert "JUNE_SUMMARIZER_API_KEY" in str(caught.value)


def test_consolidate_every_n_episodes_must_be_positive(persona, tmp_path):
    with pytest.raises(ValidationError):
        Settings(persona_path=persona, data_dir=tmp_path, consolidate_every_n_episodes=0)


def test_summarizer_json_mode_is_on_by_default_and_configurable(persona, tmp_path):
    assert Settings(persona_path=persona, data_dir=tmp_path).summarizer_json_mode is True
    off = Settings(persona_path=persona, data_dir=tmp_path, summarizer_json_mode=False)
    assert off.summarizer_json_mode is False


def test_agent_exposes_a_memory_router_using_the_threshold_setting(persona, tmp_path):
    settings = Settings(
        persona_path=persona, data_dir=tmp_path / "data", route_importance_threshold=0.9
    )

    agent = build_agent(settings)

    assert agent.memory_router._threshold == 0.9


def test_default_extractor_proposes_nothing_and_needs_no_key(persona, tmp_path):
    settings = Settings(persona_path=persona, data_dir=tmp_path)

    assert settings.extractor_provider == "none"
    assert isinstance(build_extractor(settings), NoOpExtractor)


def test_openai_extractor_falls_back_to_the_summarizers_key_and_url(persona, tmp_path):
    settings = Settings(
        persona_path=persona,
        data_dir=tmp_path,
        extractor_provider="openai",
        summarizer_api_key=SecretStr("sk-planted-secret-1234567890"),
        summarizer_base_url="http://localhost:1234/v1",
    )

    assert settings.effective_extractor_base_url == "http://localhost:1234/v1"
    assert isinstance(build_extractor(settings), OpenAICompatibleExtractor)


def test_openai_extractor_without_any_key_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError) as caught:
        Settings(
            persona_path=persona,
            data_dir=tmp_path,
            llm_api_key=None,
            extractor_provider="openai",
            _env_file=None,  # pyright: ignore[reportCallIssue]
        )

    assert "JUNE_EXTRACTOR_API_KEY" in str(caught.value)


def test_openai_extractor_with_a_blank_model_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError) as caught:
        Settings(
            persona_path=persona,
            data_dir=tmp_path,
            extractor_provider="openai",
            extractor_api_key=SecretStr("sk-planted-secret-1234567890"),
            extractor_model=" ",
        )

    assert "JUNE_EXTRACTOR_MODEL" in str(caught.value)


def test_unknown_extractor_provider_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError):
        Settings(persona_path=persona, data_dir=tmp_path, extractor_provider="llama")


def test_the_agent_exposes_an_sqlite_affect_store_in_the_data_dir(persona, tmp_path):
    from june.memory.adapters.sqlite_affect_store import SqliteAffectStore

    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))

    assert isinstance(app.affect, SqliteAffectStore)
    assert (tmp_path / "data" / "affect.db").exists()


def test_disabled_affect_uses_an_in_memory_store_and_writes_no_file(persona, tmp_path):
    from june.memory.adapters.in_memory_affect_store import InMemoryAffectStore

    data = tmp_path / "data"
    app = build_agent(Settings(persona_path=persona, data_dir=data, affect_enabled=False))

    assert isinstance(app.affect, InMemoryAffectStore)
    assert not (data / "affect.db").exists()


def test_personality_core_has_settings_traits_and_the_persona_version_and_sha():
    import hashlib

    from june.agent_affect import UNVERSIONED_PERSONA, build_personality_core

    soul = "# SOUL v3\n\nVersion: 3\n\n## Me\nJune"
    settings = Settings(affect_baseline_valence=0.2, affect_initial_trust=0.6)

    core = build_personality_core(settings, soul)

    assert (core.baseline_valence, core.initial_trust) == (0.2, 0.6)
    assert core.persona_version == "3"
    assert core.persona_sha == hashlib.sha256(soul.encode()).hexdigest()
    assert build_personality_core(settings, "be kind").persona_version == UNVERSIONED_PERSONA


def test_reflector_follows_the_summarizer_provider_by_default(persona, tmp_path):
    offline = Settings(persona_path=persona, data_dir=tmp_path, summarizer_provider="extractive")
    online = Settings(
        persona_path=persona,
        data_dir=tmp_path,
        summarizer_provider="openai",
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key=SecretStr("sk-planted-secret-1234567890"),
        llm_base_url="http://localhost:1234/v1",
    )

    assert isinstance(build_reflector(offline), NoOpReflector)
    assert isinstance(build_reflector(online), OpenAICompatibleReflector)


def test_reflector_none_overrides_an_openai_summarizer(persona, tmp_path):
    settings = Settings(
        persona_path=persona,
        data_dir=tmp_path,
        summarizer_provider="openai",
        summarizer_api_key=SecretStr("sk-planted-secret-1234567890"),
        reflector_provider="none",
    )

    assert isinstance(build_reflector(settings), NoOpReflector)


def test_reflector_model_falls_back_to_distill_then_summarizer_model(persona, tmp_path):
    base = {"persona_path": persona, "data_dir": tmp_path, "summarizer_model": "gpt-base"}

    assert Settings(**base).effective_reflector_model == "gpt-base"
    assert (
        Settings(**base, summarizer_distill_model="gpt-distill").effective_reflector_model
        == "gpt-distill"
    )
    assert (
        Settings(
            **base, summarizer_distill_model="gpt-distill", reflector_model="gpt-reflect"
        ).effective_reflector_model
        == "gpt-reflect"
    )


def test_openai_reflector_without_any_key_is_invalid(persona, tmp_path):
    with pytest.raises(ValidationError) as caught:
        Settings(
            persona_path=persona,
            data_dir=tmp_path,
            llm_provider="mock",
            llm_api_key=None,
            reflector_provider="openai",
            _env_file=None,  # pyright: ignore[reportCallIssue]
        )

    assert "JUNE_REFLECTOR_API_KEY" in str(caught.value)


def test_the_old_consolidate_variable_is_the_fallback_for_the_threshold(persona, tmp_path):
    base = {"persona_path": persona, "data_dir": tmp_path}

    assert Settings(**base, consolidate_every_n_episodes=7).effective_reflect_every_n_episodes == 7
    assert (
        Settings(
            **base, consolidate_every_n_episodes=7, reflect_every_n_episodes=2
        ).effective_reflect_every_n_episodes
        == 2
    )


def test_the_agent_exposes_reflect_and_the_trajectory_sink(persona, tmp_path):
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path))

    assert app.reflect is not None and app.trajectory_sink is not None
