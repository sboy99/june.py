# ruff: noqa: F811
import asyncio
import io

import pytest

from june.interfaces.cli.feedback import run_feedback_command
from june.memory import FeedbackKind
from tests.unit.test_cli_chat import Streams, built_apps, persona, turns_of  # noqa: F401

pytestmark = pytest.mark.unit


def signals(apps, user="default"):
    app = apps[0]
    (session,) = asyncio.run(app.session_store.list_for_user(user))
    return session, asyncio.run(app.feedback_recorder.list_for_session(user, session.id))


def test_up_rates_the_last_answer_and_keeps_stdout_clean(persona, built_apps):
    streams = Streams(io.StringIO("one\ntwo\n/up\n"))

    code = streams.run()

    session, stored = signals(built_apps)
    assert code == 0
    assert streams.stdout.getvalue() == "echo: one\necho: two\n"
    assert streams.stderr.getvalue() == "june: feedback recorded (thumbs_up)\n"
    assert [(s.kind, s.turn_id) for s in stored] == [(FeedbackKind.THUMBS_UP, session.turns[-1].id)]


def test_a_turn_id_from_another_session_is_one_stderr_line(persona, built_apps):
    Streams(io.StringIO("one\n")).run()
    session, _ = signals(built_apps)
    again = Streams(io.StringIO(f"hi\n/down {session.turns[0].id}\n"))

    code = again.run()

    assert code == 0
    assert "unknown turn" in again.stderr.getvalue()


def test_down_with_a_turn_id_of_this_session_rates_that_turn(persona, built_apps):
    Streams(io.StringIO("one\n")).run()
    session, _ = signals(built_apps)
    err = io.StringIO()

    asyncio.run(
        run_feedback_command(
            built_apps[0].record_feedback, session, f"/down {session.turns[0].id}", err
        )
    )

    _, stored = signals(built_apps)
    assert [s.kind for s in stored] == [FeedbackKind.THUMBS_DOWN]
    assert err.getvalue() == "june: feedback recorded (thumbs_down)\n"


def test_rating_before_any_answer_is_one_stderr_line_and_exit_zero(persona, built_apps):
    streams = Streams(io.StringIO("/up\nhello\n"))

    code = streams.run()

    assert code == 0
    assert "no answered turn" in streams.stderr.getvalue()
    assert streams.stdout.getvalue() == "echo: hello\n"
    assert turns_of(built_apps) == [["hello"]]


def test_too_many_arguments_print_the_usage(persona, built_apps):
    streams = Streams(io.StringIO("one\n/up a b\n"))

    code = streams.run()

    assert code == 0
    assert "usage: /up [turn-id] or /down [turn-id]" in streams.stderr.getvalue()
    assert signals(built_apps)[1] == []
