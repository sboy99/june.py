from pathlib import Path

import pytest

from evals.cases import load_cases, parse_case
from evals.errors import EvalSetupError
from evals.runner import _case_settings, _drive, run_case
from june.agent import build_agent
from june.config import Settings
from june.memory import LessonCandidate, Reflection
from june.memory.domain import Episode, MemoryType

pytestmark = pytest.mark.unit

CASES_DIR = Path(__file__).resolve().parents[2] / "evals" / "cases"
CASE = next(c for c in load_cases(CASES_DIR) if c.id == "reflection-lesson-recalled-next-time")
VALID = {
    "id": "c1",
    "category": "memory",
    "turns": ["a", "b"],
    "checks": [{"type": "x", "value": 1}],
}


@pytest.fixture
def persona(tmp_path):
    path = tmp_path / "SOUL.md"
    path.write_text("be kind", encoding="utf-8")
    return path


def test_the_reflection_case_ships_and_is_collected():
    assert CASE.reflect_before == (2,)
    assert len(CASE.turns) == 3


def test_reflect_before_is_parsed_and_validated():
    assert parse_case({**VALID, "reflect_before": [1]}, "c1.json").reflect_before == (1,)
    with pytest.raises(EvalSetupError):
        parse_case({**VALID, "reflect_before": [0]}, "c1.json")


def test_the_reflector_turns_on_only_with_a_real_model(persona, tmp_path):
    mock = _case_settings(Settings(), persona, tmp_path, reflector=True)
    real = Settings(llm_provider="openai", llm_api_key="sk-planted-secret-1234567890")

    assert mock.effective_reflector_provider == "none"
    assert _case_settings(real, persona, tmp_path, reflector=True).reflector_provider == "openai"


async def test_the_case_runs_offline_without_error(persona):
    result = await run_case(CASE, persona, Settings())

    assert not any(failure.startswith("error:") for failure in result.failures)


async def test_a_repeated_failure_becomes_a_lesson_that_the_next_session_can_recall(
    persona, tmp_path
):
    app = build_agent(_case_settings(Settings(), persona, tmp_path))

    class Scripted:
        async def reflect(self, episodes, known_records, signals=()):
            return Reflection(lessons=(LessonCandidate("the orders API needs pagination"),))

    object.__setattr__(app.reflect, "_reflector", Scripted())

    await _drive(CASE, app)

    records = await app.vector_index.list(app.settings.user_id)
    lessons = [
        e.item for e in records if isinstance(e.item, Episode) and e.item.type is MemoryType.LESSON
    ]
    assert [lesson.summary for lesson in lessons] == ["the orders API needs pagination"]
    assert lessons[0].source_episode is not None
    last_prompt = app.chat_model.calls[-1].messages[0].content
    assert "orders API needs pagination" in last_prompt
