"""Contract suite for every `TrajectorySink` adapter."""

import pytest

from june.memory import TrajectoryCandidate, TrajectorySink
from june.memory.adapters.in_memory_trajectory_sink import InMemoryTrajectorySink
from june.shared import PermanentAdapterError

pytestmark = pytest.mark.contract


@pytest.fixture(params=[pytest.param(InMemoryTrajectorySink, id="in_memory")])
def sink(request: pytest.FixtureRequest) -> TrajectorySink:
    return request.param()


def candidate(summary="list then read", tools=("list_dir",), sources=("e1",)):
    return TrajectoryCandidate(summary, tools, sources)


async def test_offered_candidates_are_held_for_that_user_only(sink):
    await sink.offer("u1", [candidate()])

    assert await sink.pending("u1") == [candidate()]
    assert await sink.pending("u2") == []


async def test_offering_the_same_candidate_again_adds_nothing(sink):
    await sink.offer("u1", [candidate()])
    await sink.offer("u1", [candidate(summary="  LIST then   read ", sources=("e2",))])

    assert len(await sink.pending("u1")) == 1


async def test_offering_a_duplicate_is_a_no_op(sink):
    await sink.offer("u1", [candidate("a"), candidate("b")])
    before = await sink.pending("u1")

    await sink.offer("u1", [candidate("b"), candidate("a")])

    assert await sink.pending("u1") == before


async def test_candidates_come_back_oldest_first(sink):
    await sink.offer("u1", [candidate("a"), candidate("b")])
    await sink.offer("u1", [candidate("c")])

    assert [c.summary for c in await sink.pending("u1")] == ["a", "b", "c"]


async def test_a_blank_user_id_is_rejected(sink):
    with pytest.raises(PermanentAdapterError):
        await sink.offer(" ", [candidate()])
    with pytest.raises(PermanentAdapterError):
        await sink.pending("")


async def test_the_sink_has_no_path_to_skills(sink):
    assert not {"save", "promote", "skills"} & set(dir(sink))


async def test_in_memory_sink_keeps_at_most_the_bound_per_user():
    sink = InMemoryTrajectorySink(max_per_user=3)

    await sink.offer("u1", [candidate(f"s{n}") for n in range(5)])
    await sink.offer("u2", [candidate("other")])

    assert [c.summary for c in await sink.pending("u1")] == ["s2", "s3", "s4"]
    assert len(await sink.pending("u2")) == 1


def test_a_non_positive_bound_is_rejected():
    with pytest.raises(ValueError):
        InMemoryTrajectorySink(max_per_user=0)
