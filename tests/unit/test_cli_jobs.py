from datetime import UTC, datetime

import pytest

from june.interfaces.cli.jobs import run_jobs
from june.scheduling.adapters.in_memory import InMemoryJobStore
from june.shared import FixedClock

pytestmark = pytest.mark.unit

START = datetime(2026, 1, 1, tzinfo=UTC)
HOURLY = "@every 1h"


class SequentialIds:
    def __init__(self) -> None:
        self._n = 0

    def new_id(self) -> str:
        self._n += 1
        return f"job{self._n}"


@pytest.fixture
def store() -> InMemoryJobStore:
    return InMemoryJobStore()


async def jobs(store: InMemoryJobStore, *argv: str) -> int:
    return await run_jobs(store, list(argv), clock=FixedClock(START), ids=SequentialIds())


async def add_prompt(store: InMemoryJobStore, user: str = "u") -> int:
    return await jobs(
        store, "add", "--user", user, "--name", "n", "--schedule", HOURLY, "--prompt", "p"
    )


async def test_add_prompt_job_prints_id_and_is_listed(store, capsys):
    code = await jobs(
        store, "add", "--user", "u1", "--name", "brief", "--schedule", "0 9 * * *", "--prompt", "hi"
    )
    added = capsys.readouterr().out
    code_list = await jobs(store, "list", "--user", "u1")
    listing = capsys.readouterr().out

    assert code == 0
    assert code_list == 0
    assert "job1" in added
    assert "job1" in listing
    assert "brief" in listing
    assert "0 9 * * *" in listing
    assert "prompt" in listing


async def test_add_consolidate_job(store, capsys):
    code = await jobs(
        store, "add", "--user", "u1", "--name", "tidy", "--schedule", "@every 1d", "--consolidate"
    )
    await jobs(store, "list", "--user", "u1")

    assert code == 0
    assert "consolidate" in capsys.readouterr().out
    assert [j.kind.value for j in await store.list_for_user("u1")] == ["consolidate"]


async def test_prompt_and_consolidate_are_mutually_exclusive(store):
    with pytest.raises(SystemExit):
        await jobs(
            store,
            "add",
            "--user",
            "u",
            "--name",
            "n",
            "--schedule",
            HOURLY,
            "--prompt",
            "p",
            "--consolidate",
        )


async def test_add_requires_prompt_or_consolidate(store):
    with pytest.raises(SystemExit):
        await jobs(store, "add", "--user", "u", "--name", "n", "--schedule", HOURLY)


async def test_invalid_schedule_reports_error_and_fails(store, capsys):
    code = await jobs(
        store, "add", "--user", "u", "--name", "n", "--schedule", "nope", "--prompt", "p"
    )

    assert code == 1
    assert "schedule" in capsys.readouterr().err
    assert await store.list_for_user("u") == []


async def test_list_is_scoped_to_user(store, capsys):
    await add_prompt(store, "a")
    capsys.readouterr()

    code = await jobs(store, "list", "--user", "b")

    assert code == 0
    assert capsys.readouterr().out.strip() == ""


async def test_disable_enable_and_remove(store):
    await add_prompt(store)

    assert await jobs(store, "disable", "--user", "u", "job1") == 0
    assert (await store.get("u", "job1")).enabled is False
    assert await jobs(store, "enable", "--user", "u", "job1") == 0
    assert (await store.get("u", "job1")).enabled is True
    assert await jobs(store, "remove", "--user", "u", "job1") == 0
    assert await store.get("u", "job1") is None


@pytest.mark.parametrize("verb", ["remove", "enable", "disable"])
async def test_unknown_job_fails_with_message(store, capsys, verb):
    code = await jobs(store, verb, "--user", "u", "ghost")

    assert code == 1
    assert "ghost" in capsys.readouterr().err


async def test_add_reflect_job(store, capsys):
    code = await jobs(
        store, "add", "--user", "u1", "--name", "learn", "--schedule", "@every 1d", "--reflect"
    )

    assert code == 0
    assert [j.kind.value for j in await store.list_for_user("u1")] == ["reflect"]
