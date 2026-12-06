"""What shaped one answered Turn: the Skill loaded in full and the memories recalled."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TurnContext:
    """Kept with the Turn id so Feedback signals can find the Skill and records involved."""

    turn_id: str
    loaded_skill: str | None = None
    recalled_ids: tuple[str, ...] = ()
