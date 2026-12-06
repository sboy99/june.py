# Reflection cycle, replaces Consolidate (SHIP-523, R1.9)

Status: closed
Source: Linear SHIP-523, milestone "Release 0.1.0"
Branch: `factory/SHIP-523-reflection-cycle`

## Problem Statement

Consolidation only distills Facts from pending Episodes. June does not learn lessons from failures and corrections, does not keep a user model, and passes no skill candidates on. This is where June should get better over time.

## Solution

Rename the `Consolidate` use case to `Reflect` (in place, `memory/application`). A new `Reflector` port (small model) reads a batch of pending Episodes, the user's newest active records and the Feedback signals of their Sessions, and proposes four kinds of output:

- **Facts** distilled from Episodes (as today).
- **Lessons** from failures and corrections (Memory type `lesson`, e.g. "API X needs pagination").
- **User model** updates: preferences, communication style, recurring goals, as `preference` records under reserved Profile keys.
- **Trajectory candidates**: candidate skill trajectories, handed to a new `TrajectorySink` port (R1.10 will consume it). Reflection never writes or promotes skills.

Every record output goes through Gate 3 (`MemoryRouter`, `RememberFact`) with `source_episode` provenance pointing at the source Episodes. The trigger is unchanged (N pending Episodes, or the idle Job). Runs stay locked per user and idempotent (design rule 5).

## User Stories

1. As a user, repeated failures and corrections become a stored lesson that Recall finds on the next similar task.
2. As a user, June keeps a current model of my preferences, communication style and recurring goals; a changed value supersedes the old one.
3. As an operator, running the cycle twice on the same input writes nothing new.
4. As an operator, two runs started at once for one user: one runs, the other returns an empty result at once without error.
5. As an operator, every written record carries `user_id`, `session_id` and `source_episode` of the Episode it came from.
6. As the skill miner (R1.10), I receive candidate trajectories through the `TrajectorySink` port, each with its source Episode ids.
7. As an operator, `JUNE_REFLECTOR_PROVIDER=none|openai` selects the model; with `none` the cycle marks Episodes consolidated and writes nothing, as today.
8. As an operator, existing `consolidate` Jobs and `JUNE_CONSOLIDATE_EVERY_N_EPISODES` keep working; `reflect` is an accepted Job kind alias.

## Implementation Decisions

- Rename `Consolidate` -> `Reflect`, `ConsolidationResult` -> `ReflectionResult` (adds counts: lessons, user-model updates, trajectories), `CONSOLIDATION_SOURCE` -> `REFLECTION_SOURCE = "reflection"`. Keep thin deprecated aliases for old names only where a stored value or env var needs them (Job kind `consolidate` stays valid and runs Reflect; `reflect` accepted; old env var read as fallback).
- Port `Reflector.reflect(episodes, known_records, signals) -> Reflection` replaces `Summarizer.distill` (ADR 0020 amended; `Summarizer.summarize` stays). `Reflection` holds validated candidate lists: facts, lessons, user_model, trajectories. Contract suite for adapters; `NoOpReflector` offline default; `OpenAICompatibleReflector` adapter (own model env `JUNE_REFLECTOR_MODEL`, key/URL default to the summarizer's), same hardening as the Extractor (ADR 0030): fenced quoted data with random tag suffix, JSON parsed and every field validated, confidence floor 0.5, caps per run (facts 10, lessons 5, user model 5, trajectories 5), unknown fields dropped, secrets skipped.
- Reserved user-model Profile keys: `communication_style`, `recurring_goals`, `preferences`. A user-model candidate with another key is dropped. Written as `preference` records via Gate 3 and `RememberFact` (supersede by key).
- Lessons: Memory type `lesson` via `MemoryRouter` (pending Episode, ADR 0029) with `source_episode`. Dedupe by normalized text. Lessons must be recallable: a newly written lesson is found by Recall for a similar query.
- Signals input: `FeedbackRecorder.list_for_session` for the Sessions of the batch, fenced as data.
- `TrajectorySink` port (`memory/ports.py`): `offer(user_id, candidates)`; `InMemoryTrajectorySink` bounded adapter (200 per user). A candidate: summary text, ordered tool names, source Episode ids. No write path to skills.
- Idempotency and concurrency: per-user in-process lock as today; a second concurrent call for the same user returns an empty `ReflectionResult` immediately (no waiting). Batch marked consolidated only after all outputs are stored; rerun dedupes by id, Profile key and normalized lesson text. Model output is never trusted for ids.
- Wiring: agent builder, Session closer, scheduled `consolidate` Job and CLI jobs use `Reflect`; config adds the provider/model settings.
- Docs: new ADR 0035 (reflection cycle; amends 0020, extends 0029 and 0030); glossary entries Reflection, Reflector, Lesson, User model, Trajectory candidate, Trajectory sink (Consolidation entries updated or marked replaced); ARCHITECTURE.md updated.
- Evals: case where a failure repeats, a lesson is written, and the next similar task recalls it (`make eval`).

## Testing Decisions

- Reflect: twice on same input writes nothing new; concurrent runs (one wins, other empty); failure mid-batch leaves batch pending and rerun dedupes; secrets and Gate 3 denials skipped; provenance on every record; user scoping.
- Reflector adapters: contract suite for NoOp, OpenAI-compatible with a fake client; invalid JSON, unknown keys, caps, confidence floor, injection text in episodes stays data.
- User model: reserved keys only; supersede on change.
- Trajectories: offered with source ids; bounded sink; no skill store writes.
- Rename compatibility: `consolidate` Job kind and old env var still work; `reflect` alias.
- `make check` and `make arch` pass; coverage of touched modules >= 80%.

## Out of Scope

Writing or promoting skills (R1.10, R1.11); changing SOUL.md or the personality core; reflecting across users; a dedicated user model store.

## Decisions

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Grill | Base branch | `origin/main` (SHIP-522 merged in #63) | user | PR already merged |
| Grill | Relation to Consolidate | Rename in place to Reflect; old env var deprecated alias | user | Matches "replaces" |
| Grill | Where the user model lives | `preference` records under reserved Profile keys | user | No new store or migration |
| Grill | Skill trajectory handoff | New `TrajectorySink` port, in-memory adapter | user | R1.10 absent; no skill writes |
| Grill | Tickets, concurrency, idempotency, merge | 1 ticket; in-process lock, second caller returns empty; needs-human-review | user | Approved defaults |
| Grill | Reflector provider, caps, reserved keys | `JUNE_REFLECTOR_PROVIDER=none|openai`; caps 10/5/5/5; keys communication_style, recurring_goals, preferences | user | Approved defaults |
| Spec | Port shape | `Reflector.reflect` replaces `Summarizer.distill` | auto | One model call per batch, avoids two ports |
| Spec | Job kind | `consolidate` stays stored value, `reflect` accepted | auto | No Job migration |
| Spec | Lesson dedupe | Normalized text | auto | Lessons have no Profile key |
| Build | Reflector provider default | `auto` (follows summarizer provider), plus `none` and `openai` | auto | Keeps an openai summarizer producing Facts as today |
| Build | Reflector model fallback | `JUNE_REFLECTOR_MODEL`, then distill model, then summarizer model | auto | Distill setting stays useful |
| Build | Old env var | `JUNE_REFLECT_EVERY_N_EPISODES` wins; `JUNE_CONSOLIDATE_EVERY_N_EPISODES` fallback | auto | Spec: deprecated alias |
| Build | `source_episode` value | Newest Episode of the batch; trajectories get all batch ids | auto | Field holds one id; model ids never trusted |
| Build | Lesson Episodes in reflection | Excluded from input and `pending_count`; stay pending | auto | Avoids reflecting on own output |
| Build | Lesson dedupe | Normalized text vs pending lessons and this run | auto | Spec |
| Build | Reserved key on fact candidate | Key removed, plain Fact stored | auto | Keys exclusive to user model |
| Build | `facts_skipped` | Counts skipped candidates of all kinds | auto | No JobRun schema change |
| Build | Lesson and user-model importance | 0.7 named constant | auto | Judgement call |
| Build | Signal read failure | Warn, continue without signals; newest 50 | auto | Signals are context only |
| Build | Sink offer failure | Propagates, batch stays pending | auto | Sink is a store |
| Build | Job kind alias | `JobKind.REFLECT`; `consolidate` stays stored value | auto | No migration |
| Build | Eval driver | `reflect_before` case flag; Reflector on only with openai provider | auto | Matches extractor eval flag |

## Review 1

Found (fresh reviewer, read-only; `make check` green): no blockers, 3 should-fix.
- Should-fix 1: trajectory candidates skip the secret check and Gate 3 (`reflect.py` `_offer`); a secret or injected text in a summary would sit in the sink for R1.10.
- Should-fix 2: lesson Episodes stay pending forever and every run loads all of them for dedupe and `known`; unbounded growth and slower runs.
- Should-fix 3: the `TrajectorySink` port docs and contract test do not require an idempotent `offer`; a rerun after a failure re-offers candidates.
- Nits (no ticket): provenance is the newest Episode of a batch (note as known limitation in the ADR); `_locks` never pruned; lock is in-process only, so two processes can duplicate lessons (document in ADR); lesson dedupe compares unsanitized text; `facts_skipped` mixes kinds; signal notes go to the model unredacted (same as the Extractor).

Decided: all three should-fix go in ticket 02. Should-fix 2: cap the lesson dedupe and `known` window at the newest 200 pending lessons and record the no-expiry trade-off in ADR 0035 (no retention-policy change). The nit items about provenance and the in-process lock go into ADR 0035 as known limitations.

Changed: ticket 02 opened.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 1 | Trajectory secrets | Drop secret candidates, sanitize through Gate 3 guard | auto | Summaries become skills later |
| Review 1 | Lesson growth | Cap window at newest 200, document no expiry | auto | Avoids a retention-policy data-model change |
| Review 1 | Sink idempotency | Port docs and contract test require duplicate offer is a no-op | auto | Rerun safety |
| Fix 1 | Where `Reflect` gets its guard | New required `guard: WriteGuard` constructor argument | auto | Same Gate 3 instance already built in the composition root |
| Fix 1 | Capping lessons | List pending, keep newest 200 lessons in memory | auto | `VectorIndex.list` has no limit; port change out of scope |
| Fix 1 | Trajectory checks | `contains_secret`, then `guard.sanitize` | auto | Same pair as fact and lesson paths |

## Review 2

Found (fresh reviewer, read-only; `make check` green): no blockers, no should-fix. Review 1 items verified fixed. Nits (no ticket):
- Batch 2+ `known` records omit lessons stored by batch 1 in the same run (a non-exact re-proposal could near-duplicate).
- After a failed run, a rerun counts re-offered trajectories in `trajectories_offered` though the sink drops them (count only).
- Lesson dedupe compares raw candidate text with the sanitized stored summary (a rerun after a mid-batch failure could store a PII-redacted lesson twice).
- `_locks` never pruned.

Decided: no ticket for nits; loop ends after round 2.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 2 | Nits | Left, listed in PR | auto | None breaks an acceptance criterion |
