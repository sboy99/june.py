import asyncio

import pytest

from june.agent import build_agent
from june.config import Settings
from june.llm.adapters.mock import MockChatModel
from june.memory import ExtractionResult
from june.runtime import AgentLoop, TurnExtraction
from june.runtime.application.turn_extraction import MAX_QUEUED_PER_USER
from june.shared import DomainError, PermanentAdapterError

pytestmark = pytest.mark.unit


class Recorder:
    def __init__(self, fail=None, gate=None):
        self.calls, self.fail, self.gate, self.running, self.peak = [], fail, gate, 0, 0

    async def execute(self, user_id, session_id, user_message, reply, signals=()):
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            if self.gate is not None:
                await self.gate.wait()
            self.calls.append((user_id, session_id, user_message, reply))
            if self.fail is not None:
                raise self.fail
            return ExtractionResult()
        finally:
            self.running -= 1


async def test_schedule_returns_before_the_extraction_finishes():
    gate = asyncio.Event()
    recorder = Recorder(gate=gate)
    extraction = TurnExtraction(recorder)

    extraction.schedule("u1", "s1", "hello", "hi")

    assert recorder.calls == []
    gate.set()
    await extraction.drain()
    assert recorder.calls == [("u1", "s1", "hello", "hi")]


@pytest.mark.parametrize("error", [DomainError("x"), RuntimeError("boom")])
async def test_a_failing_extractor_never_raises_out_of_the_task(error):
    extraction = TurnExtraction(Recorder(fail=error))

    extraction.schedule("u1", "s1", "hello", "hi")
    await extraction.drain()


async def test_tasks_of_one_user_run_one_at_a_time_but_users_run_together():
    gate = asyncio.Event()
    recorder = Recorder(gate=gate)
    extraction = TurnExtraction(recorder)

    extraction.schedule("u1", "s1", "a", "b")
    extraction.schedule("u1", "s1", "c", "d")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert recorder.peak == 1
    extraction.schedule("u2", "s2", "e", "f")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert recorder.peak == 2
    gate.set()
    await extraction.drain()
    assert len(recorder.calls) == 3


@pytest.fixture
def app(tmp_path):
    persona = tmp_path / "SOUL.md"
    persona.write_text("be kind", encoding="utf-8")
    return build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))


def chat_with(app, recorder, model):
    service = app.chat_service.with_agent_loop(AgentLoop(model, None))
    service._extraction = TurnExtraction(recorder)  # noqa: SLF001
    return service


async def test_an_answered_turn_passes_only_message_and_reply(app):
    recorder = Recorder()
    service = chat_with(app, recorder, MockChatModel(["the reply"]))
    session = await service.start_session("u1")

    await service.chat(session, "my message")
    await service.drain()

    assert recorder.calls == [("u1", session.id, "my message", "the reply")]


async def test_a_failed_turn_is_not_extracted(app):
    recorder = Recorder()
    service = chat_with(app, recorder, MockChatModel([PermanentAdapterError("x")]))
    session = await service.start_session("u1")

    await service.chat(session, "my message")
    await service.drain()

    assert recorder.calls == []


async def test_a_raising_extractor_leaves_the_reply_and_session_unchanged(app):
    service = chat_with(app, Recorder(fail=RuntimeError("boom")), MockChatModel(["fine"]))
    session = await service.start_session("u1")

    reply = await service.chat(session, "hello")
    await service.drain()

    assert reply.reply == "fine" and len(reply.session.turns) == 1


async def test_locks_are_pruned_once_a_user_has_no_task_left():
    extraction = TurnExtraction(Recorder())

    extraction.schedule("u1", "s1", "a", "b")
    extraction.schedule("u2", "s2", "c", "d")
    await extraction.drain()
    await asyncio.sleep(0)

    assert extraction._locks == {} and extraction._pending == {}  # noqa: SLF001
    assert extraction._waiting == {}  # noqa: SLF001


async def test_queued_tasks_per_user_are_bounded_and_the_oldest_is_dropped():
    gate = asyncio.Event()
    recorder = Recorder(gate=gate)
    extraction = TurnExtraction(recorder)
    total = MAX_QUEUED_PER_USER + 3

    extraction.schedule("u1", "s1", "m0", "r")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    for number in range(1, total):
        extraction.schedule("u1", "s1", f"m{number}", "r")
    gate.set()
    await extraction.drain()

    messages = [call[2] for call in recorder.calls]
    assert len(messages) == 1 + MAX_QUEUED_PER_USER
    assert messages[0] == "m0" and messages[-1] == f"m{total - 1}"
    assert "m1" not in messages


async def test_provider_none_wires_no_extraction(app):
    assert app.chat_service._extraction is None  # noqa: SLF001


async def test_signals_of_the_turn_are_loaded_and_passed_to_the_extractor():
    seen = []

    class Capturing(Recorder):
        async def execute(self, user_id, session_id, user_message, reply, signals=()):
            seen.append(list(signals))

    class Feedback:
        async def list_for_turn(self, user_id, session_id, turn_id):
            return [f"signal-{user_id}-{session_id}-{turn_id}"]

    extraction = TurnExtraction(Capturing(), feedback=Feedback())
    extraction.schedule("u1", "s1", "m", "r", turn_id="t1")
    extraction.schedule("u1", "s1", "m", "r")
    await extraction.drain()

    assert sorted(seen, key=len) == [[], ["signal-u1-s1-t1"]]


async def test_a_failing_signal_lookup_still_runs_the_extraction_without_signals():
    seen = []

    class Capturing(Recorder):
        async def execute(self, user_id, session_id, user_message, reply, signals=()):
            seen.append(list(signals))

    class Broken:
        async def list_for_turn(self, user_id, session_id, turn_id):
            raise RuntimeError("db down")

    extraction = TurnExtraction(Capturing(), feedback=Broken())
    extraction.schedule("u1", "s1", "m", "r", turn_id="t1")
    await extraction.drain()

    assert seen == [[]]
