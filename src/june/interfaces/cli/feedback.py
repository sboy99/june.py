"""Chat commands `/up` and `/down`: rate an answer through the agent's feedback entry point.

The optional argument is a Turn id; without one the last Turn is rated. The confirmation and
any failure go to stderr, so stdout keeps only the conversation (ADR 0019).
"""

from typing import Final, TextIO

from june.conversation import Session
from june.interfaces.cli.errors import render_error
from june.memory import FeedbackKind
from june.runtime import RecordFeedback
from june.shared import AgentError

FEEDBACK_COMMANDS: Final = {"/up": FeedbackKind.THUMBS_UP, "/down": FeedbackKind.THUMBS_DOWN}
USAGE: Final = "usage: /up [turn-id] or /down [turn-id]"
RECORDED: Final = "june: feedback recorded ({kind})"


def is_feedback_command(line: str) -> bool:
    return line.split(maxsplit=1)[0] in FEEDBACK_COMMANDS


async def run_feedback_command(
    feedback: RecordFeedback, session: Session, line: str, stderr: TextIO
) -> None:
    """Record the rating named by `line`; a rejected request is one stderr line, never fatal."""
    parts = line.split()
    if len(parts) > 2:
        print(USAGE, file=stderr)
        return
    kind = FEEDBACK_COMMANDS[parts[0]]
    turn_id = parts[1] if len(parts) == 2 else None
    try:
        await feedback.record(session.user_id, session.id, kind, turn_id)
    except AgentError as exc:
        print(render_error(exc), file=stderr)
        return
    print(RECORDED.format(kind=kind.value), file=stderr)
