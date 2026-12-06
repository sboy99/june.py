from pathlib import Path

import pytest

from evals.cases import load_cases
from evals.runner import _case_settings, run_case
from june.config import Settings

pytestmark = pytest.mark.unit

CASES_DIR = Path(__file__).resolve().parents[2] / "evals" / "cases"
EXTRACTOR_CASES = [c for c in load_cases(CASES_DIR) if c.extractor]


@pytest.fixture
def persona(tmp_path):
    path = tmp_path / "SOUL.md"
    path.write_text("be kind", encoding="utf-8")
    return path


def test_the_extractor_stays_off_with_the_mock_model(persona, tmp_path):
    settings = _case_settings(Settings(), persona, tmp_path, extractor=True)

    assert settings.extractor_provider == "none"


def test_the_extractor_turns_on_with_a_real_model(persona, tmp_path):
    base = Settings(llm_provider="openai", llm_api_key="sk-planted-secret-1234567890")

    assert _case_settings(base, persona, tmp_path, extractor=True).extractor_provider == "openai"
    assert _case_settings(base, persona, tmp_path).extractor_provider == "none"


def test_five_extractor_cases_ship():
    assert len(EXTRACTOR_CASES) == 5


@pytest.mark.parametrize("case", EXTRACTOR_CASES, ids=lambda c: c.id)
async def test_extractor_cases_run_offline_without_error(case, persona):
    result = await run_case(case, persona, Settings())

    assert not any(failure.startswith("error:") for failure in result.failures)


async def test_the_thumbs_down_case_passes_offline_because_it_needs_no_real_model(persona):
    case = next(
        c for c in load_cases(CASES_DIR) if c.id == "feedback-thumbs-down-lowers-skill-rate"
    )

    result = await run_case(case, persona, Settings())

    assert result.passed, result.failures
