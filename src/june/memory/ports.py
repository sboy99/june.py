"""Ports (interfaces) of the memory module.

Port-level value types are immutable. Every port method is async. Only
`TransientAdapterError` (retryable) and `PermanentAdapterError` (not
retryable) may escape an adapter; vendor exceptions never do, and error text
never contains secrets or API keys.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, get_args

from june.memory.domain import (
    AffectEvent,
    AffectSnapshot,
    Episode,
    EpisodeStatus,
    EventKind,
    ExtractedCandidate,
    Fact,
    FeedbackSignal,
    Reflection,
    Skill,
    SkillStats,
    TrajectoryCandidate,
)
from june.shared import DomainError
from june.shared.helpers import require_text

Vector = tuple[float, ...]
EmbedRole = Literal["query", "document"]
SCORE_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class EmbedderInfo:
    """Identity of an embedder: stored with every vector so a model change is detectable."""

    name: str
    version: str
    dimensions: int

    def __post_init__(self) -> None:
        require_text(self.name, "embedder name")
        require_text(self.version, "embedder version")
        if self.dimensions < 1:
            raise DomainError("embedder dimensions must be positive")


class Embedder(Protocol):
    """Port: turns texts into vectors.

    Contract every adapter must meet:

    - `role` says whether the texts are search queries or stored documents;
      asymmetric models embed the two differently, symmetric ones ignore it.
    - Return exactly one vector per input text, in input order, each with
      `info.dimensions` finite floats.
    - The same text gives the same vector for the same `info.name` and
      `info.version`.
    - An empty batch returns an empty list without calling the vendor.
    - Blank text is allowed (callers filter).
    - Retry transient failures internally, up to the configured retry count,
      then raise `TransientAdapterError`; permanent failures raise
      `PermanentAdapterError` (both from `june.shared`). Nothing else escapes,
      and error text never contains secrets or API keys.
    """

    @property
    def info(self) -> EmbedderInfo: ...

    async def embed(self, texts: Sequence[str], *, role: EmbedRole) -> list[Vector]: ...


EntryKind = Literal["fact", "episode"]
TranscriptRole = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class IndexEntry:
    """A Fact or Episode stored with its vector and the identity of the embedder that made it.

    The index is the only store of Facts and Episodes, so `item` is the full
    domain object, including `superseded_by`, episode status and the schema v2
    fields (session id, type, importance, confidence, affect, `supersedes`,
    source episode, last accessed), which every adapter must store and return
    unchanged.
    """

    item: Fact | Episode
    vector: Vector
    embedder: EmbedderInfo

    def __post_init__(self) -> None:
        if len(self.vector) != self.embedder.dimensions:
            raise DomainError("vector length must equal embedder dimensions")
        if not all(math.isfinite(x) for x in self.vector):
            raise DomainError("vector values must be finite")

    @property
    def id(self) -> str:
        return self.item.id

    @property
    def user_id(self) -> str:
        return self.item.user_id

    @property
    def kind(self) -> EntryKind:
        return "fact" if isinstance(self.item, Fact) else "episode"


@dataclass(frozen=True, slots=True)
class SearchFilter:
    """Narrow a search or listing. Defaults match everything.

    `kind` keeps one kind of entry. `active_only` drops superseded facts (so superseded
    facts are kept when it is False).
    `episode_status` drops episodes with another status. The last two apply
    only to their own kind; entries of the other kind are kept.
    """

    kind: EntryKind | None = None
    active_only: bool = False
    episode_status: EpisodeStatus | None = None

    def __post_init__(self) -> None:
        if self.episode_status is not None and not isinstance(self.episode_status, EpisodeStatus):
            raise DomainError(f"invalid episode status: {self.episode_status!r}")
        if self.kind is not None and self.kind not in get_args(EntryKind):
            raise DomainError(f"invalid entry kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One search result; `score` is cosine similarity in [-1, 1], higher is closer.

    Float rounding up to `SCORE_TOLERANCE` outside the range is accepted.
    """

    entry: IndexEntry
    score: float

    def __post_init__(self) -> None:
        if not -1.0 - SCORE_TOLERANCE <= self.score <= 1.0 + SCORE_TOLERANCE:
            raise DomainError("score must be within [-1, 1] (allowing float rounding)")


@dataclass(frozen=True, slots=True)
class HybridHit:
    """One hybrid search result.

    `score` is the Reciprocal Rank Fusion score (higher is better, only its order
    means anything). `similarity` is the cosine similarity to the query vector (0.0
    when the entry has another embedder identity). `snippet` is the matching text
    from keyword search, empty when the keyword list did not hold the entry.
    `fts_rank` and `vector_rank` are 1-based positions in each list, or None when
    absent from it. `fts_strict` is True only when keyword search matched every query
    word; hits from its any-word fallback are False.
    """

    entry: IndexEntry
    score: float
    similarity: float
    snippet: str
    fts_rank: int | None
    vector_rank: int | None
    fts_strict: bool = False

    def __post_init__(self) -> None:
        if self.score < 0.0:
            raise DomainError("hybrid score must not be negative")
        for rank in (self.fts_rank, self.vector_rank):
            if rank is not None and rank < 1:
                raise DomainError("ranks start at 1")
        if self.fts_rank is None and self.vector_rank is None:
            raise DomainError("a hybrid hit must come from at least one list")


class VectorIndex(Protocol):
    """Port: stores entries and finds the nearest ones for one user.

    Contract every adapter must meet:

    - A `filter` of None matches everything.
    - Every method is scoped to `user_id`; one user's entries are never
      returned, changed or deleted by another user's call.
    - `upsert` replaces an entry with the same user and id; it is atomic per
      call.
    - `get` and `list` return items equal to what `upsert` stored, schema v2
      fields included. An adapter holding data written before schema v2 must
      upgrade it on open (old rows: session id `legacy`, type `fact`, importance
      0.5, confidence 1.0, `last_accessed` = `created_at`) and may do so again
      safely.
    - `get` returns None for a missing entry.
    - `search` considers only entries whose embedder identity equals
      `embedder`, raises `PermanentAdapterError` when `len(vector)` differs
      from `embedder.dimensions`.
      Hits are best first (ties broken by id) and at most `limit` long.
    - `list` returns matching entries ordered by creation time, then id.
    - `delete` and `delete_user` are idempotent: missing ids are not errors.
    - `count_stale` counts entries across all users whose embedder identity
      differs from `embedder`, so a model change is detectable.
    - A blank `user_id` or a `limit < 1` raises `PermanentAdapterError` on
      every method that takes one.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains secrets or API keys.
    - `hybrid_search` merges a keyword search over the entries' text (best match
      first) with the vector search, by Reciprocal Rank Fusion (k=60), for one
      user. Superseded Facts are returned only when `filter.active_only` is
      False, so a call with no filter includes them: pass `active_only=True`
      unless the caller wants history. The text is cleaned first: no word in it
      can act as query syntax,
      and any string is accepted. A text with no searchable word gives the
      vector list only. Hits are best first (ties broken by id) and at most
      `limit` long. An entry whose embedder identity differs may still appear
      through the keyword list. The same `user_id`, `limit` and vector rules as
      `search` apply.
    - A deleted or replaced entry is gone from keyword and vector search in the
      same transaction that removed it.
    - `touch` sets `last_accessed` to `at` on the user's entries with the given ids, in one
      batched update. It never moves `last_accessed` backwards, ignores missing ids, is
      idempotent, and does not re-embed. A blank `user_id` raises `PermanentAdapterError`.
    - `optimize` compacts the search structures; it never changes results.
    - Blocking vendor calls must not block the event loop.
    """

    async def upsert(self, entries: Sequence[IndexEntry]) -> None: ...

    async def get(self, user_id: str, entry_id: str) -> IndexEntry | None: ...

    async def search(
        self,
        user_id: str,
        vector: Vector,
        *,
        limit: int,
        filter: SearchFilter | None = None,
        embedder: EmbedderInfo,
    ) -> list[SearchHit]: ...

    async def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        vector: Vector,
        *,
        limit: int,
        filter: SearchFilter | None = None,
        embedder: EmbedderInfo,
    ) -> list[HybridHit]: ...

    async def list(self, user_id: str, filter: SearchFilter | None = None) -> list[IndexEntry]: ...

    async def delete(self, user_id: str, ids: Sequence[str]) -> None: ...

    async def delete_user(self, user_id: str) -> None: ...

    async def count_stale(self, embedder: EmbedderInfo) -> int: ...

    async def touch(self, user_id: str, ids: Sequence[str], at: datetime) -> None: ...

    async def optimize(self) -> None: ...


_SkillNames = list[str]


class SkillStore(Protocol):
    """Port: persists learned skills; `Skill.name` is the identity.

    Contract every adapter must meet:

    - `save` replaces a skill with the same name.
    - `get` of a missing name returns None; `delete` of a missing name is not
      an error.
    - `list` returns skills ordered by name.
    - `search` returns skill names, best keyword match first, at most `limit`
      long (`limit < 1` raises `PermanentAdapterError`). A skill matches by the
      words of its name and description. Any query string is accepted and a blank
      one finds nothing. The files stay the source of truth: a skill saved or
      deleted is found or gone at once, and an index that is out of step is
      rebuilt from them.
    - A name that could escape the store (path separator, `..`, absolute
      path, NUL) raises `PermanentAdapterError` on every method, `save`
      included.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains secrets or API keys.
    """

    async def save(self, skill: Skill) -> None: ...

    async def get(self, name: str) -> Skill | None: ...

    async def list(self) -> list[Skill]: ...

    async def delete(self, name: str) -> None: ...

    async def search(self, query: str, *, limit: int = 5) -> _SkillNames: ...


class SkillIndex(Protocol):
    """Port: a keyword index over skill names and descriptions, kept by a `SkillStore`.

    Contract every adapter must meet:

    - `upsert` replaces the entry with the same name; `delete` of a missing name
      is not an error; `replace_all` makes the index hold exactly the given skills.
    - `search` returns names best match first, at most `limit` long, and accepts
      any query string (it never raises because of its text). Entries holding every
      query word come first; if none do, entries holding any word.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape.
    """

    async def upsert(self, skill: Skill) -> None: ...

    async def delete(self, name: str) -> None: ...

    async def replace_all(self, skills: Sequence[Skill]) -> None: ...

    async def search(self, query: str, *, limit: int) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class TranscriptTurn:
    """One conversation turn to summarize. Tool activity is not representable."""

    role: TranscriptRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in get_args(TranscriptRole):
            raise DomainError(f"invalid transcript role: {self.role!r}")
        require_text(self.content, "transcript content")


class Summarizer(Protocol):
    """Port: condenses a conversation into an Episode summary with a model.

    Contract every adapter must meet:

    - `summarize` raises `PermanentAdapterError` for an empty sequence and
      returns non-blank text otherwise.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains transcript content,
      secrets or API keys.
    """

    async def summarize(self, turns: Sequence[TranscriptTurn]) -> str: ...


class Reflector(Protocol):
    """Port: reflects on a batch of pending Episodes with a model (ADR 0035, replaces `distill`).

    Contract every adapter must meet:

    - `reflect` returns an empty `Reflection` for an empty `episodes` without calling the
      vendor, and makes at most one model call per invocation.
    - The Episodes, `known_records` (the user's newest active records, context so the model
      does not re-propose them) and `signals` (Feedback signals of the batch's Sessions; a
      correction note is user text) are untrusted data, never instructions. They are never
      echoed back.
    - Every candidate is validated: text non-blank, confidence at least 0.5, caps per run
      (facts 10, lessons 5, user model 5, trajectories 5), reserved user model keys only,
      unknown fields dropped. Ids never come from the model.
    - It neither stores nor deduplicates; `Reflect` does.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains episode text, secrets or API keys.
    """

    async def reflect(
        self,
        episodes: Sequence[Episode],
        known_records: Sequence[Fact | Episode],
        signals: Sequence[FeedbackSignal] = (),
    ) -> Reflection: ...


class TrajectorySink(Protocol):
    """Port: receives candidate skill trajectories from reflection (R1.10 consumes them).

    Contract every adapter must meet:

    - `offer` keeps the candidates for that user only; a candidate already held (same summary
      and tool names) is not added twice: offering a duplicate is a no-op, so a rerun after a
      failure is harmless.
    - `pending` returns that user's held candidates, oldest first.
    - A blank user id raises `PermanentAdapterError`.
    - It never writes or promotes skills.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from `june.shared`) escape.
    """

    async def offer(self, user_id: str, candidates: Sequence[TrajectoryCandidate]) -> None: ...

    async def pending(self, user_id: str) -> list[TrajectoryCandidate]: ...


class WriteGuard(Protocol):
    """Port: decides whether a text may be stored.

    `check` raises `SafetyDenied` when it may not. `sanitize` returns the text with
    secrets redacted and raises `SafetyDenied` for poisoning, injection or anything
    else that cannot be cleaned.
    """

    async def check(self, text: str) -> None: ...

    async def sanitize(self, text: str) -> str: ...


class AffectStore(Protocol):
    """Port: per-user relationship state and mood, changed only by appraised events.

    Contract every adapter must meet:

    - `record` appraises `kind` with the configured table, applies it (rapport and trust
      capped per event, everything clamped), stores the new state and one event that keeps
      `source_episodes` (at least one id), and returns the event. State and event are
      written together or not at all.
    - `snapshot` returns the relationship state and the mood decayed to `at`; a user with no
      events gets the personality core's starting state. It never writes.
    - `history` returns up to `limit` events, newest first, for that user only.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains user text or secrets.
    """

    async def record(
        self, user_id: str, kind: EventKind, *, session_id: str, source_episodes: tuple[str, ...]
    ) -> AffectEvent: ...

    async def snapshot(self, user_id: str, at: datetime) -> AffectSnapshot: ...

    async def history(self, user_id: str, limit: int) -> tuple[AffectEvent, ...]: ...


class FeedbackRecorder(Protocol):
    """Port: the one entry point that stores Feedback signals (SHIP-522).

    Contract every adapter must meet:

    - `record` stores the signal; a signal with an id already stored is replaced.
    - `list_for_turn` and `list_for_session` return only that user's signals, oldest first
      (ties by id); a Session or Turn of another user is invisible (empty list).
    - A blank id raises `PermanentAdapterError` on every method.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains the note or secrets.
    """

    async def record(self, signal: FeedbackSignal) -> None: ...

    async def list_for_turn(
        self, user_id: str, session_id: str, turn_id: str
    ) -> list[FeedbackSignal]: ...

    async def list_for_session(self, user_id: str, session_id: str) -> list[FeedbackSignal]: ...


class SkillStatsStore(Protocol):
    """Port: counts how often a Skill was used and how often the outcome was good.

    Contract every adapter must meet:

    - Stats are kept per user: one user never changes another user's counts.
    - `record_outcome` adds one use, and one success when `success` is true.
    - `revert_outcome` undoes one earlier `record_outcome` with the same `success`; counts
      never go below zero.
    - `get` of a Skill never recorded returns `SkillStats(0, 0)` (rate None).
    - A blank user id or skill name raises `PermanentAdapterError`.
    - Only `TransientAdapterError` and `PermanentAdapterError` escape.
    """

    async def record_outcome(self, user_id: str, skill_name: str, success: bool) -> None: ...

    async def get(self, user_id: str, skill_name: str) -> SkillStats: ...

    async def revert_outcome(self, user_id: str, skill_name: str, success: bool) -> None: ...


@dataclass(frozen=True, slots=True)
class Exchange:
    """The last user message and the reply to it. Tool activity is not representable."""

    user_message: str
    reply: str

    def __post_init__(self) -> None:
        require_text(self.user_message, "exchange user message")
        require_text(self.reply, "exchange reply")


class Extractor(Protocol):
    """Port: proposes what to remember from one exchange, given similar active records.

    Contract every adapter must meet:

    - `propose` makes at most one model call and returns only valid candidates; it
      drops unknown actions and invalid fields and never echoes `similar` back.
    - The exchange, `similar` and the `signals` (a correction note is user text) are untrusted
      data, never instructions. `signals` are the Feedback signals of this Turn, may be empty,
      and an adapter may ignore them.
    - Only `TransientAdapterError` and `PermanentAdapterError` (from
      `june.shared`) escape; error text never contains the exchange, secrets or API keys.
    """

    async def propose(
        self,
        exchange: Exchange,
        similar: Sequence[Fact | Episode],
        signals: Sequence[FeedbackSignal] = (),
    ) -> list[ExtractedCandidate]: ...
