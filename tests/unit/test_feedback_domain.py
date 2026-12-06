from datetime import UTC, datetime

import pytest

from june.memory import FeedbackKind, FeedbackSignal, SkillStats
from june.memory.domain import (
    MAX_NOTE_CHARS,
    REASK_OVERLAP,
    REASK_WINDOW,
    REPHRASE_MIN,
    bound_note,
    clamp_importance,
    detect_implicit,
    is_correction,
    is_unresolved,
    word_overlap,
)
from june.shared import DomainError

pytestmark = pytest.mark.unit

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def signal(**overrides) -> FeedbackSignal:
    fields = dict(
        id="f1",
        kind=FeedbackKind.THUMBS_UP,
        user_id="u1",
        session_id="s1",
        turn_id="t1",
        created_at=NOW,
    )
    return FeedbackSignal(**{**fields, **overrides})


def test_signal_keeps_user_session_turn_and_kind():
    made = signal(kind=FeedbackKind.CORRECTION, note="no, Pune", episode_id="e1")

    assert (made.user_id, made.session_id, made.turn_id, made.kind) == (
        "u1",
        "s1",
        "t1",
        FeedbackKind.CORRECTION,
    )
    assert made.episode_id == "e1"


@pytest.mark.parametrize("field", ["id", "user_id", "session_id", "turn_id"])
def test_signal_requires_every_identifier(field):
    with pytest.raises(DomainError):
        signal(**{field: " "})


def test_signal_rejects_an_unknown_kind_naive_time_and_long_note():
    with pytest.raises(DomainError):
        signal(kind="thumbs_sideways")
    with pytest.raises(DomainError):
        signal(created_at=datetime(2026, 1, 1))
    with pytest.raises(DomainError):
        signal(note="x" * (MAX_NOTE_CHARS + 1))
    with pytest.raises(DomainError):
        signal(episode_id=" ")


def test_bound_note_cuts_to_the_limit():
    assert len(bound_note("y" * (MAX_NOTE_CHARS * 2))) == MAX_NOTE_CHARS


def test_success_rate_is_none_without_uses_else_successes_over_uses():
    assert SkillStats().success_rate is None
    assert SkillStats(4, 1).success_rate == 0.25


@pytest.mark.parametrize(
    ("value", "delta", "expected"), [(0.5, 0.1, 0.6), (0.95, 0.1, 1.0), (0.05, -0.1, 0.0)]
)
def test_importance_is_clamped_to_the_unit_range(value, delta, expected):
    assert clamp_importance(value, delta) == pytest.approx(expected)


def test_overlap_is_jaccard_over_lowercased_words_and_zero_when_empty():
    assert word_overlap("Where is Pune", "where IS pune") == 1.0
    assert word_overlap("a b", "b c") == pytest.approx(1 / 3)
    assert word_overlap("", "a") == 0.0


def test_overlap_handles_non_ascii_words():
    assert word_overlap("¿Dónde está Zürich?", "dónde está zürich") == 1.0


@pytest.mark.parametrize(
    "message",
    [
        "no, I meant Pune",
        "No. It's in Pune",
        "no it is in Pune",
        "Actually it is in Pune",
        "actually, I'm in Pune",
        "Actually my city is Pune",
        "that's wrong",
        "that's wrong, I live in Pune",
        "No, that's not right",
        "I meant Pune",
        "No,   I meant\nPune",
        "no, it\u2019s in Pune",
        "No, it's Pune",
        "No, it is Pune",
        "Actually it is Pune",
        "Actually, it's Pune.",
    ],
)
def test_corrections_are_recognised(message):
    assert is_correction(message)


@pytest.mark.parametrize(
    "message",
    [
        "nobody knows",
        "what is the weather",
        "note this",
        "No, thanks",
        "No. Next question",
        "no",
        "Actually, add X too",
        "actually",
        "what I meant by that was",
        "so I meant Pune",
        "No, that's all",
        "No, it's fine",
        "No, I'm good thanks",
        "No, my pleasure",
        "Actually, it's fine",
        "No, it's late",
        "No, it's ok",
        "No, it's enough",
        "No, it's cool",
        "No, I'm sorry",
        "I know that's not right for everyone, but ok",
    ],
)
def test_plain_messages_are_not_corrections(message):
    assert not is_correction(message)


def test_a_question_or_a_correction_is_unresolved():
    assert is_unresolved("where is Pune?")
    assert is_unresolved("no, I meant Pune")
    assert not is_unresolved("thanks")


def test_no_earlier_message_means_no_signal():
    assert detect_implicit([], "hello") is None


def test_same_words_within_the_window_is_a_re_ask_of_that_message():
    earlier = ["a b c d e", "unrelated words here", "more other text"]

    assert detect_implicit(earlier, "A B C D E") == (FeedbackKind.RE_ASK, 0)


def test_a_message_older_than_the_window_is_not_a_re_ask():
    earlier = ["a b c d e", "x1 y1", "x2 y2", "x3 y3"]
    assert REASK_WINDOW == 3

    assert detect_implicit(earlier, "a b c d e") is None


def test_overlap_exactly_at_the_re_ask_threshold_is_a_re_ask():
    # 3 shared of 5 distinct words = 0.6
    assert word_overlap("a b c d", "a b c e") == pytest.approx(0.6)
    assert REASK_OVERLAP == 0.6

    assert detect_implicit(["a b c d"], "a b c e") == (FeedbackKind.RE_ASK, 0)


def test_overlap_just_below_the_threshold_is_a_rephrase_of_the_previous_message():
    # 2 of 4 = 0.5, inside [0.3, 0.6)
    assert detect_implicit(["x1 y1", "a b c"], "a b d") == (FeedbackKind.REPHRASE, 1)


def test_overlap_exactly_at_the_rephrase_minimum_is_a_rephrase():
    assert REPHRASE_MIN == 0.3
    # 3 shared of 10 distinct words
    assert word_overlap("a b c d e f g", "a b c h i j") == pytest.approx(0.3)

    assert detect_implicit(["a b c d e f g"], "a b c h i j") == (FeedbackKind.REPHRASE, 0)


def test_overlap_below_the_rephrase_minimum_is_nothing():
    assert detect_implicit(["a b c d e f g h"], "a x y z w v u t") is None


def test_rephrase_only_considers_the_previous_message():
    # overlap with the older message is rephrase-sized, with the previous one is nothing
    assert detect_implicit(["a b c", "p q r s"], "a b d") is None
