"""One contract suite run against every `Reflector` adapter (NoOp and OpenAI-compatible)."""

import json
from collections.abc import Callable
from datetime import UTC, datetime

import httpx2
import pytest

from june.memory import Reflection, Reflector
from june.memory.adapters.noop_reflector import NoOpReflector
from june.memory.adapters.openai_reflector import OpenAICompatibleReflector
from june.memory.domain import Episode
from openai_fakes import PLANTED_KEY, Server, completion

pytestmark = pytest.mark.contract

NOW = datetime(2026, 1, 1, tzinfo=UTC)
ANSWER = json.dumps(
    {
        "facts": [{"text": "likes tea", "profile_key": None, "confidence": 0.9}],
        "lessons": [{"text": "API X needs pagination", "confidence": 0.8}],
        "user_model": [{"key": "preferences", "text": "short answers", "confidence": 0.7}],
        "trajectories": [{"summary": "list then read", "tools": ["list_dir"], "confidence": 0.9}],
    }
)


def _openai() -> Reflector:
    server = Server(completion({"role": "assistant", "content": ANSWER}))
    return OpenAICompatibleReflector(
        model="gpt-cheap",
        api_key=PLANTED_KEY,
        base_url="http://fake.local/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server)),
    )


REFLECTORS: list[tuple[str, Callable[[], Reflector]]] = [
    ("noop", NoOpReflector),
    ("openai", _openai),
]


@pytest.fixture(params=[pytest.param(f, id=name) for name, f in REFLECTORS])
def reflector(request: pytest.FixtureRequest) -> Reflector:
    return request.param()


def episode(summary="moved to Rome"):
    return Episode(id="e1", user_id="u1", summary=summary, created_at=NOW, session_id="s1")


async def test_no_episodes_give_an_empty_reflection(reflector):
    assert await reflector.reflect([], []) == Reflection()


async def test_a_reflection_is_valid_and_within_the_caps(reflector):
    reflection = await reflector.reflect([episode()], [])

    assert isinstance(reflection, Reflection)
    assert len(reflection.facts) <= 10
    assert len(reflection.lessons) <= 5
    assert len(reflection.user_model) <= 5
    assert len(reflection.trajectories) <= 5
    assert all(candidate.text.strip() for candidate in reflection.facts)
    assert all(candidate.source_episodes == () for candidate in reflection.trajectories)


async def test_signals_are_optional(reflector):
    assert isinstance(await reflector.reflect([episode()], [], ()), Reflection)
