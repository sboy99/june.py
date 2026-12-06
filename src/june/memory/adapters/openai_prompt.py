"""Prompt helpers shared by the OpenAI-compatible memory adapters."""

import re
import secrets

from june.memory.domain import Episode, Fact, FeedbackKind, FeedbackSignal

NONCE_BYTES = 8
_CODE_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def new_nonce() -> str:
    """A random per-call suffix that fenced content cannot guess."""
    return secrets.token_hex(NONCE_BYTES)


def fence(label: str, text: str, limit: int, nonce: str) -> str:
    """`text` (cut to `limit`) between `<label-nonce>` tags, so it reads as quoted data."""
    tag = f"{label}-{nonce}"
    return f"<{tag}>\n{text[:limit]}\n</{tag}>"


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE.match(stripped)
    return match.group(1) if match else stripped


def record_line(item: Fact | Episode) -> str:
    """One quoted line for a known record: Facts show their id and Profile key."""
    if isinstance(item, Fact):
        return f"- id={item.id} [{item.profile_key or ''}] {item.text}"
    return f"- id={item.id} {item.summary}"


def signal_line(signal: FeedbackSignal) -> str:
    """One quoted line for a Feedback signal; only a correction carries its note."""
    text = " ".join((signal.note or "").split())
    note = f" note={text}" if text and signal.kind is FeedbackKind.CORRECTION else ""
    return f"- {signal.kind.value}{note}"
