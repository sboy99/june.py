import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from june.agent import build_agent
from june.config import Settings
from june.memory import FeedbackKind, Skill
from june.memory.domain import EXPLICIT_KINDS
from june.runtime import RecordFeedback, TurnExtraction
from june.runtime.adapters.in_memory_turn_contexts import InMemoryTurnContextStore
from june.shared import DomainError, SystemClock, UuidGenerator

pytestmark = pytest.mark.unit

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SKILL = Skill("weather-lookup", "weather forecast for a city", ("look up",), NOW)
FACT_TEXT = "weather forecast city is Pune"


@pytest.fixture
def app(tmp_path):
    persona = tmp_path / "SOUL.md"
    persona.write_text("be kind", encoding="utf-8")
    return build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))


async def answered(app, user="u1", message="weather forecast city"):
    session = await app.chat_service.start_session(user)
    await app.skill_store.save(SKILL)
    fact = await app.remember_fact.execute(user, FACT_TEXT, "test", None, session_id=session.id)
    reply = await app.chat_service.chat(session, message)
    return reply.session, fact


async def importance_of(app, user, fact_id):
    return (await app.vector_index.get(user, fact_id)).item.importance


async def test_every_signal_is_stored_with_user_session_and_turn(app):
    session, _ = await answered(app)
    turn_id = session.turns[-1].id

    for kind in EXPLICIT_KINDS:
        await app.record_feedback.record("u1", session.id, kind)

    stored = await app.feedback_recorder.list_for_turn("u1", session.id, turn_id)
    assert {s.kind for s in stored} == EXPLICIT_KINDS
    assert all((s.user_id, s.session_id, s.turn_id) == ("u1", session.id, turn_id) for s in stored)


async def test_thumbs_down_lowers_the_loaded_skill_rate_and_thumbs_up_raises_it(app):
    session, _ = await answered(app)

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)
    assert (await app.skill_stats.get("u1", SKILL.name)).success_rate == 0.0
    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP)

    stats = await app.skill_stats.get("u1", SKILL.name)
    assert (stats.uses, stats.successes) == (1, 1)


async def test_thumbs_move_the_importance_of_recalled_records_within_bounds(app):
    session, fact = await answered(app)
    before = await importance_of(app, "u1", fact.id)

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP)
    raised = await importance_of(app, "u1", fact.id)
    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)

    assert raised == pytest.approx(before + 0.1)
    assert await importance_of(app, "u1", fact.id) == pytest.approx(before - 0.1)


async def test_importance_is_clamped_at_the_end(app):
    session, fact = await answered(app)
    await app.chat_service.chat(session, "weather forecast city again")
    turns = (await app.session_store.get(session.id)).turns
    await app.vector_index.upsert(
        [
            replace(e, item=replace(e.item, importance=0.05))
            for e in [await app.vector_index.get("u1", fact.id)]
        ]
    )

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN, turns[0].id)

    assert await importance_of(app, "u1", fact.id) == 0.0


async def test_a_repeated_thumb_of_the_same_kind_changes_nothing(app):
    session, fact = await answered(app)
    before = await importance_of(app, "u1", fact.id)

    first = await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)
    again = await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)

    assert again == first
    assert await app.feedback_recorder.list_for_turn("u1", session.id, first.turn_id) == [first]
    assert (await app.skill_stats.get("u1", SKILL.name)).uses == 1
    assert await importance_of(app, "u1", fact.id) == pytest.approx(before - 0.1)


async def test_the_opposite_thumb_reverts_the_earlier_effects(app):
    session, fact = await answered(app)
    before = await importance_of(app, "u1", fact.id)

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)
    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP)

    stats = await app.skill_stats.get("u1", SKILL.name)
    assert (stats.uses, stats.successes) == (1, 1)
    assert await importance_of(app, "u1", fact.id) == pytest.approx(before + 0.1)

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)

    stats = await app.skill_stats.get("u1", SKILL.name)
    assert (stats.uses, stats.successes) == (1, 0)
    assert await importance_of(app, "u1", fact.id) == pytest.approx(before - 0.1)


async def test_only_explicit_kinds_can_be_recorded(app):
    session, _ = await answered(app)

    for kind in set(FeedbackKind) - EXPLICIT_KINDS:
        with pytest.raises(DomainError):
            await app.record_feedback.record("u1", session.id, kind)

    assert await app.feedback_recorder.list_for_session("u1", session.id) == []


async def test_skill_stats_are_kept_per_user(app):
    session, _ = await answered(app, user="u1")
    other, _ = await answered(app, user="u2")

    await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)

    assert (await app.skill_stats.get("u1", SKILL.name)).uses == 1
    assert (await app.skill_stats.get("u2", SKILL.name)).uses == 0
    await app.record_feedback.record("u2", other.id, FeedbackKind.THUMBS_UP)
    assert (await app.skill_stats.get("u1", SKILL.name)).successes == 0


async def test_correction_counts_as_a_skill_failure_but_leaves_importance(app):
    session, fact = await answered(app)
    before = await importance_of(app, "u1", fact.id)

    await app.record_feedback.record(
        "u1", session.id, FeedbackKind.CORRECTION, note="no, I meant Pune"
    )

    assert (await app.skill_stats.get("u1", SKILL.name)).successes == 0
    assert await importance_of(app, "u1", fact.id) == before


async def test_the_default_is_the_last_turn_and_a_given_turn_id_is_honoured(app):
    session, _ = await answered(app)
    reply = await app.chat_service.chat(session, "something else entirely")
    session = reply.session
    first, last = session.turns[0], session.turns[-1]

    default = await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP)
    chosen = await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP, first.id)

    assert (default.turn_id, chosen.turn_id) == (last.id, first.id)


async def test_a_foreign_session_or_unknown_turn_or_session_is_rejected(app):
    session, _ = await answered(app)

    with pytest.raises(DomainError):
        await app.record_feedback.record("u2", session.id, FeedbackKind.THUMBS_UP)
    with pytest.raises(DomainError):
        await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP, "nope")
    with pytest.raises(DomainError):
        await app.record_feedback.record("u1", "missing", FeedbackKind.THUMBS_UP)
    assert await app.feedback_recorder.list_for_session("u1", session.id) == []


async def test_a_session_without_turns_has_nothing_to_rate(app):
    session = await app.chat_service.start_session("u1")

    with pytest.raises(DomainError):
        await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_UP)


async def test_a_failing_effect_is_logged_and_the_signal_is_still_stored(app, monkeypatch):
    session, _ = await answered(app)

    async def broken(*_args):
        raise RuntimeError("boom")

    monkeypatch.setattr(app.skill_stats, "record_outcome", broken)
    monkeypatch.setattr(app.vector_index, "get", broken)

    signal = await app.record_feedback.record("u1", session.id, FeedbackKind.THUMBS_DOWN)

    assert await app.feedback_recorder.list_for_turn("u1", session.id, signal.turn_id) == [signal]


async def test_asking_again_is_a_re_ask_on_the_earlier_turn(app):
    session, _ = await answered(app, message="what is the weather in Pune today")
    reply = await app.chat_service.chat(session, "what is the weather in Pune today")

    stored = await app.feedback_recorder.list_for_session("u1", reply.session.id)

    assert [(s.kind, s.turn_id) for s in stored] == [
        (FeedbackKind.RE_ASK, reply.session.turns[0].id)
    ]
    assert (await app.skill_stats.get("u1", SKILL.name)).successes == 0


async def test_a_correction_message_is_recorded_on_its_own_turn_with_the_text(app):
    session, _ = await answered(app)
    reply = await app.chat_service.chat(session, "no, I meant Pune")

    (stored,) = await app.feedback_recorder.list_for_session("u1", reply.session.id)

    assert stored.kind is FeedbackKind.CORRECTION
    assert stored.turn_id == reply.session.turns[-1].id
    assert stored.note == "no, I meant Pune"


async def test_a_first_message_is_never_a_correction(app):
    session = await app.chat_service.start_session("u1")
    reply = await app.chat_service.chat(session, "actually hello")

    assert await app.feedback_recorder.list_for_session("u1", reply.session.id) == []


async def test_ending_a_session_on_a_question_records_abandon(app):
    session, _ = await answered(app, message="where is Pune?")

    app.chat_service.end_session(session)
    await app.chat_service.drain()

    (stored,) = await app.feedback_recorder.list_for_session("u1", session.id)
    assert (stored.kind, stored.turn_id) == (FeedbackKind.ABANDON, session.turns[-1].id)


async def test_ending_after_a_statement_or_a_thumbs_up_records_no_abandon(app):
    plain, _ = await answered(app, user="u1", message="thanks a lot")
    rated, _ = await answered(app, user="u2", message="where is Pune?")
    await app.record_feedback.record("u2", rated.id, FeedbackKind.THUMBS_UP)

    app.chat_service.end_session(plain)
    app.chat_service.end_session(rated)
    await app.chat_service.drain()

    assert await app.feedback_recorder.list_for_session("u1", plain.id) == []
    kinds = [s.kind for s in await app.feedback_recorder.list_for_session("u2", rated.id)]
    assert kinds == [FeedbackKind.THUMBS_UP]


@pytest.mark.parametrize("kind", [FeedbackKind.THUMBS_DOWN, FeedbackKind.CORRECTION])
async def test_ending_after_any_explicit_signal_records_no_abandon(app, kind):
    session, _ = await answered(app, message="where is Pune?")
    await app.record_feedback.record("u1", session.id, kind)

    app.chat_service.end_session(session)
    await app.chat_service.drain()

    kinds = [s.kind for s in await app.feedback_recorder.list_for_session("u1", session.id)]
    assert kinds == [kind]


async def test_turn_ids_are_unique_per_turn(app):
    session, _ = await answered(app)
    reply = await app.chat_service.chat(session, "second")

    ids = [t.id for t in reply.session.turns]

    assert len(set(ids)) == 2
    await asyncio.sleep(0)


async def test_explicit_feedback_schedules_a_fresh_extraction_that_sees_the_signal(
    tmp_path, monkeypatch
):
    persona = tmp_path / "SOUL.md"
    persona.write_text("be kind", encoding="utf-8")
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))
    seen = []

    class Capturing:
        async def execute(self, user_id, session_id, user_message, reply, signals=()):
            seen.append((user_message, [s.kind for s in signals]))

    session = await app.chat_service.start_session("u1")
    reply = await app.chat_service.chat(session, "hello there")
    extraction = TurnExtraction(Capturing(), feedback=app.feedback_recorder)
    wired = RecordFeedback(
        sessions=app.session_store,
        recorder=app.feedback_recorder,
        contexts=InMemoryTurnContextStore(),
        index=app.vector_index,
        stats=app.skill_stats,
        clock=SystemClock(),
        ids=UuidGenerator(),
        extraction=extraction,
    )

    await wired.record("u1", reply.session.id, FeedbackKind.THUMBS_DOWN)
    await wired.record("u1", reply.session.id, FeedbackKind.THUMBS_DOWN)
    await wired.record("u1", reply.session.id, FeedbackKind.CORRECTION, note="no, I meant X")
    await wired.record("u1", reply.session.id, FeedbackKind.CORRECTION, note="no, I meant X")
    await extraction.drain()

    assert [(m, sorted(k)) for m, k in seen] == [
        ("hello there", [FeedbackKind.THUMBS_DOWN]),
        ("hello there", [FeedbackKind.CORRECTION, FeedbackKind.THUMBS_DOWN]),
    ]


async def test_thumbs_up_schedules_no_extraction(tmp_path):
    persona = tmp_path / "SOUL.md"
    persona.write_text("be kind", encoding="utf-8")
    app = build_agent(Settings(persona_path=persona, data_dir=tmp_path / "data"))
    seen = []

    class Capturing:
        async def execute(self, user_id, session_id, user_message, reply, signals=()):
            seen.append(user_message)

    session = await app.chat_service.start_session("u1")
    reply = await app.chat_service.chat(session, "hello there")
    extraction = TurnExtraction(Capturing(), feedback=app.feedback_recorder)
    wired = RecordFeedback(
        sessions=app.session_store,
        recorder=app.feedback_recorder,
        contexts=InMemoryTurnContextStore(),
        index=app.vector_index,
        stats=app.skill_stats,
        clock=SystemClock(),
        ids=UuidGenerator(),
        extraction=extraction,
    )

    await wired.record("u1", reply.session.id, FeedbackKind.THUMBS_UP)
    await extraction.drain()

    assert seen == []
