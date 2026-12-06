"""Use case that decides, after a Turn, what is worth remembering.

One `Extractor` call proposes candidates from the last exchange and the similar active
records. The output is untrusted data: low-confidence candidates are dropped, the rest is
capped, and every write goes through Gate 3 (`sanitize`), either via the `MemoryRouter` or
the Fact supersede flow. A failure is retried once, then logged and dropped; it never raises.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from june.memory.application.recall import Recall
from june.memory.application.remember import RememberFact
from june.memory.application.route import MemoryRouter
from june.memory.domain import (
    ALLOWED_PROFILE_KEYS,
    DEFAULT_CANDIDATE_SOURCE,
    MAX_CANDIDATES_PER_TURN,
    MIN_EXTRACT_CONFIDENCE,
    SIMILAR_LIMIT,
    Episode,
    ExtractedCandidate,
    ExtractionAction,
    Fact,
    FeedbackSignal,
    MemoryCandidate,
    MemoryType,
    sanitize_profile_key,
)
from june.memory.ports import Exchange, Extractor, WriteGuard
from june.observability import content_digest, get_logger
from june.shared import AgentError, SafetyDenied

ATTEMPTS = 2
_SEMANTIC_TYPES = frozenset({MemoryType.FACT, MemoryType.PREFERENCE})
_REPLACING = frozenset({ExtractionAction.UPDATE, ExtractionAction.SUPERSEDE})
_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Counts of what one extraction did, by action; `failed` is true when the model gave up."""

    applied: dict[str, int] = field(default_factory=dict)
    denied: int = 0
    errored: int = 0
    failed: bool = False


class MemoryExtractor:
    """Proposes candidates for one exchange and stores the ones that pass the checks."""

    def __init__(
        self,
        extractor: Extractor,
        recall: Recall,
        router: MemoryRouter,
        remember_fact: RememberFact,
        guard: WriteGuard,
    ) -> None:
        self._extractor = extractor
        self._recall = recall
        self._router = router
        self._remember_fact = remember_fact
        self._guard = guard

    async def execute(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        reply: str,
        signals: Sequence[FeedbackSignal] = (),
    ) -> ExtractionResult:
        exchange = Exchange(user_message, reply)
        proposed = await self._propose_with_retry(user_id, exchange, signals)
        if proposed is None:
            return ExtractionResult(failed=True)
        similar, candidates = proposed
        facts = [item for item in similar if isinstance(item, Fact)]
        fact_ids = frozenset(fact.id for fact in facts)
        recalled_keys = frozenset(
            label for fact in facts if (label := sanitize_profile_key(fact.profile_key)) is not None
        )
        known_keys = {key: key for key in ALLOWED_PROFILE_KEYS}
        for fact in facts:
            label = sanitize_profile_key(fact.profile_key)
            if label is not None and fact.profile_key is not None:
                known_keys.setdefault(label, fact.profile_key)
        kept = [
            candidate
            for candidate in candidates
            if candidate.action is not ExtractionAction.NOOP
            and candidate.confidence >= MIN_EXTRACT_CONFIDENCE
        ][:MAX_CANDIDATES_PER_TURN]
        applied: Counter[str] = Counter()
        denied = errored = 0
        for candidate in kept:
            try:
                await self._apply(
                    candidate, user_id, session_id, fact_ids, known_keys, recalled_keys
                )
            except SafetyDenied:
                denied += 1
            except AgentError as exc:
                errored += 1
                _log.warning("memory.extract write failed: %s", exc.code)
            except Exception:
                errored += 1
                _log.exception("memory.extract write raised an unexpected exception")
            else:
                applied[candidate.action.value] += 1
        result = ExtractionResult(dict(applied), denied, errored)
        _log.info(
            "memory.extract",
            extra={
                "proposed": len(candidates),
                "applied": result.applied,
                "denied": denied,
                "errored": errored,
                **content_digest("exchange", user_message + reply),
            },
        )
        return result

    async def _similar(
        self, user_id: str, exchange: Exchange, signals: Sequence[FeedbackSignal]
    ) -> list[Fact | Episode] | None:
        """Look up similar active records once, without touching `last_accessed`.

        A correction note joins the query, so the record it corrects is found.
        """
        notes = "\n".join(s.note for s in signals if s.note)
        try:
            recalled = await self._recall.execute(
                user_id,
                f"{exchange.user_message}\n{exchange.reply}\n{notes}".strip(),
                limit=SIMILAR_LIMIT,
                touch=False,
            )
        except AgentError as exc:
            _log.warning("memory.extract similar lookup failed: %s", exc.code)
        except Exception:
            _log.exception("memory.extract similar lookup raised an unexpected exception")
        else:
            return [memory.item for memory in recalled]
        return None

    async def _propose_with_retry(
        self, user_id: str, exchange: Exchange, signals: Sequence[FeedbackSignal]
    ) -> tuple[list[Fact | Episode], list[ExtractedCandidate]] | None:
        similar = await self._similar(user_id, exchange, signals)
        if similar is None:
            return None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return similar, await self._extractor.propose(exchange, similar, signals)
            except AgentError as exc:
                _log.warning("memory.extract attempt %d failed: %s", attempt, exc.code)
            except Exception:
                _log.exception("memory.extract attempt %d raised an unexpected exception", attempt)
        return None

    async def _apply(
        self,
        candidate: ExtractedCandidate,
        user_id: str,
        session_id: str,
        fact_ids: frozenset[str],
        known_keys: dict[str, str],
        recalled_keys: frozenset[str],
    ) -> None:
        key = sanitize_profile_key(candidate.profile_key)
        profile_key = known_keys.get(key) if key is not None else None
        # An allow-listed key with no recalled Fact may only replace an extractor-sourced Fact.
        key_only_allowed = key is not None and key not in recalled_keys
        target = candidate.target_id if candidate.target_id in fact_ids else None
        replaces = candidate.action in _REPLACING and candidate.type in _SEMANTIC_TYPES
        if replaces and (target is not None or profile_key is not None):
            text = await self._guard.sanitize(candidate.text)
            await self._remember_fact.execute(
                user_id,
                text,
                DEFAULT_CANDIDATE_SOURCE,
                profile_key,
                session_id=session_id,
                type=candidate.type,
                importance=candidate.importance,
                supersede_id=target,
                key_supersedes_source=DEFAULT_CANDIDATE_SOURCE if key_only_allowed else None,
            )
            return
        await self._router.execute(
            MemoryCandidate(
                user_id,
                candidate.text,
                candidate.type,
                session_id,
                importance=candidate.importance,
                profile_key=profile_key,
                affect=candidate.appraisal,
                event_kind=candidate.event_kind,
            )
        )
