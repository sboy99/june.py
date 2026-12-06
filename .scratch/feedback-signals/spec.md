# Feedback signals into the Extractor (SHIP-522, R1.8)

Status: closed
Source: Linear SHIP-522, milestone "Release 0.1.0"
Branch: `factory/SHIP-522-feedback-signals`

## Problem Statement

June cannot tell whether an answer worked. A user who says "no, I meant Pune" or gives a thumbs-down leaves no trace, so wrong Facts stay, useless Skills keep being loaded, and nothing is learned.

## Solution

A `Feedback signal` (memory module) records how the user reacted to a Turn: explicit (thumbs up, thumbs down, correction) or implicit (re-ask, rephrase, abandon). Each signal carries `user_id`, `session_id`, the turn id and, when known, the Episode id. A `FeedbackRecorder` port is the one entry point; the CLI and any other interface call it. Signals are passed to the Extractor as extra input for that Turn. They change importance, lessons and Skill success rates, never the model.

## User Stories

1. As a user, `/up` and `/down` in the CLI rate the last answer (or a given turn id).
2. As a user, "no, I meant Pune" is recorded as a correction and supersedes the wrong Fact.
3. As a user, asking the same thing again within 3 Turns, or rephrasing it, is recorded as an implicit signal without me doing anything.
4. As a user, ending a Session right after an unresolved Turn is recorded as an abandon signal.
5. As a user, a thumbs-down on an answer where a Skill was loaded lowers that Skill's success rate; a thumbs-up raises it.
6. As a user, a thumbs signal raises or lowers the importance of the memories recalled for that Turn.
7. As an operator, every signal row has `user_id`, `session_id`, turn id and kind.
8. As an operator, another interface can record signals through the same port.

## Implementation Decisions

- Turn gets an `id` (UUID string, required). The SQLite session store migrates (versioned, additive) and old rows get a deterministic legacy id (`legacy-<session_id>-<index>`). `Session.with_turn` unchanged apart from the id.
- Domain (`memory/domain/feedback.py`): `FeedbackKind` closed enum (`thumbs_up`, `thumbs_down`, `correction`, `re_ask`, `rephrase`, `abandon`); `FeedbackSignal` frozen value (id, kind, user_id, session_id, turn_id, episode_id optional, created_at, optional note text for corrections, bounded length). Pure rules `detect_implicit(recent_turns, new_turn)`: re_ask = word-overlap (Jaccard, lowercased words) >= `REASK_OVERLAP = 0.6` with a Turn in the last `REASK_WINDOW = 3` Turns; rephrase = overlap between `REPHRASE_MIN = 0.3` and `REASK_OVERLAP` with the previous Turn; abandon = Session closed with the last Turn flagged unresolved (last user message is a question-or-correction signal with no later Turn). Thresholds are named constants.
- Correction detection: a deterministic prefix/phrase rule ("no,", "that's wrong", "I meant", "actually") marks a user message as a correction signal; the Extractor still decides the SUPERSEDE.
- Port `FeedbackRecorder` (memory/ports.py): `record(signal)`, `list_for_turn(user_id, session_id, turn_id)`, `list_for_session(user_id, session_id)`. Adapters: in-memory and SQLite (same database file as the memory index, new table, versioned migration per ADR 0026). Shared contract suite. All queries scoped by `user_id`.
- Application `RecordFeedback` use case: validates the turn belongs to the user's Session, builds the signal, stores it, and applies effects: thumbs update importance of the records recalled for that Turn (step 0.1, clamped to [0, 1], via the index) and Skill stats for the Skill loaded on that Turn. Effects are best effort: a failure is logged and never raised to the user.
- Skill stats: new port `SkillStatsStore` (`record_outcome(skill_name, success)`, `get(skill_name)`) with in-memory and SQLite adapters. Counts live in the memory database, not in skill files (`skills/` is a protected path). `success_rate` = successes / uses, `None` with no uses. Thumbs-down = failure, thumbs-up = success; implicit re_ask, rephrase and abandon count as failure for the loaded Skill; a correction counts as failure.
- Which Skill: `ChatService` records, per Turn, the name of the Skill the Context builder loaded in full (best word match) in a small per-turn record kept with the Turn id (`TurnContext`: turn id, loaded skill name, recalled record ids). `RecordFeedback` reads it.
- Extractor input: `Extractor.propose(exchange, similar, signals=())` gains an optional `signals` argument. The prompt adds the signals as fenced quoted data (random tag, same as the exchange). A correction signal tells the model to prefer SUPERSEDE of the matching similar Fact. With signals the model may emit a `lesson` candidate (Memory type `lesson`, routed as pending Episode per ADR 0029). `NoOpExtractor` ignores signals. Signals for a Turn are loaded by `TurnExtraction` before the call. Validation, Gate 3 and the confidence floor are unchanged.
- Explicit thumbs after the Turn: `RecordFeedback` for `thumbs_*` and `correction` also schedules a fresh extraction for that Turn through `TurnExtraction`, so the Extractor sees the signal.
- CLI: chat commands `/up` and `/down` (optional turn id argument; default last Turn). Exit codes and streams follow ADR 0019. Interfaces call the port through the agent object.
- Agent builder wires the recorder, stats store and use case. Composition stays in the one composition root.
- New ADR 0034 (feedback signals; extends 0030, 0026). Glossary: Feedback signal, Feedback kind, Feedback recorder, Skill stats, Success rate, Turn id. ARCHITECTURE.md updated.
- Evals: new `evals/cases` (correction supersedes the wrong Fact; thumbs-down lowers the Skill rate), reported by `make eval`.

## Testing Decisions

- Domain rules: each implicit rule, boundaries at the thresholds, window of 3, non-ASCII text.
- Contract suite for `FeedbackRecorder` and `SkillStatsStore`, run against in-memory and SQLite; user scoping; migration from an old session database.
- `RecordFeedback`: each kind stored with user_id, session_id, turn id; foreign Session or unknown turn id rejected; effects best effort; importance clamped.
- Extractor: signals reach the prompt fenced; correction yields SUPERSEDE of the wrong Fact with the mock model; injected text in a note stays data.
- CLI: `/up`, `/down`, default last turn, bad turn id, exit codes.
- `make check` and `make arch` pass; coverage of touched modules >= 80%.

## Out of Scope

Reward model or RL, web UI thumbs, dashboards, editing skill files, changing the model.

## Decisions

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Grill | Turn id and Skill success rate model | Add `id` to Turn (migration); Skill stats in a sidecar store | user | skills/ is protected |
| Grill | How to know a Skill drove an answer | Record the Skill loaded in context per Turn | user | Smallest change |
| Grill | Implicit signal detection | Deterministic rules, N=3 | user | Testable, no model call |
| Grill | What signals change | Importance, lessons, Skill stats | user | Matches issue |
| Grill | Tickets, branch, merge | 2 tickets, `factory/SHIP-522-feedback-signals`, needs-human-review | user | Approved defaults |
| Grill | Thresholds | Overlap 0.6, importance step 0.1, thumbs default last Turn | user | Approved defaults |
| Spec | Rephrase band | Overlap 0.3 to 0.6 with previous Turn | auto | Needs a rule distinct from re-ask |
| Spec | Signal on extraction schedule | Explicit signals re-run extraction for that Turn | auto | Extractor must see them |
| Spec | Legacy turn ids | `legacy-<session_id>-<index>` | auto | Deterministic migration |
| Build | Turn `id` position and value | Last field, required, UUID hex | auto | Keeps existing argument order |
| Build | Where `RecordFeedback` lives | `runtime/application` | auto | Needs Sessions and memory; same-level modules can't import each other |
| Build | `detect_implicit` input | Strings, not Turns | auto | memory domain can't import conversation |
| Build | Implicit signal target Turn | re_ask/rephrase: earlier Turn; correction: own Turn; abandon: last Turn | auto | Extraction sees its own signal |
| Build | Abandon rule | Session end, last user message is a question or correction, no thumbs-up | auto | Spec's "unresolved" |
| Build | `TurnContext` storage | Bounded in-memory (1000) | auto | CLI is single-process |
| Build | Skill stats scope | Per skill name, global | auto | Port has no user argument |
| Build | Feedback storage | Same `memory.db`, migration v5 | auto | ADR 0026 |

## Review 1

Found (fresh reviewer, read-only; `make check` green): no blockers, 4 should-fix.
- Should-fix 1: no dedupe per (turn, kind); repeated `/down` drives importance to 0 and counts repeated Skill failures; abandon after thumbs double-counts.
- Should-fix 2: `is_correction` too loose ("No, thanks", "Actually, add X", mid-sentence "I meant").
- Should-fix 3: thumbs-up re-runs extraction on an unchanged exchange; possible duplicate memories and double scheduling.
- Should-fix 4: Skill stats are global, not scoped by `user_id`; one user can spam another's Skill rate.
- Nits (no ticket): `INSERT OR REPLACE` on id alone; `RecordFeedback` accepts non-explicit kinds; newline in correction note can forge a signal line (fenced, harmless); silent drop on TurnContext eviction; unlocked read-modify-write of importance.

Decided: all four should-fix go in ticket 03. Should-fix 4 reverses the Build decision "Skill stats global": stats are now per user.

Changed: ticket 03 opened.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 1 | Skill stats scope | Per `user_id` (reverses Build decision) | auto | Matches "every query scoped by user" |
| Review 1 | Merge block | No blockers; fix loop round 1 | auto | No security or data-loss risk |

## Review 2

Found (fresh reviewer, read by hand; `make check` green): no blockers. Review 1 items 1, 3, 4 verified fixed; item 2 only partly.
- Should-fix S1: `is_correction` still true for "No, that's all", "No, it's fine", "No, I'm good thanks", "No, my pleasure", "Actually, it's fine"; "that's wrong" and "that's not right" match anywhere in the text.
- Nits (no ticket): explicit `correction` not deduped per (turn, kind); revert drifts when importance was clamped; `_extracted` set unbounded and key added before `schedule()`; thumb ordering can tie on equal `created_at`.

Decided: S1 goes in ticket 04. Fix: the correcting clause must carry content (closed list of closers excluded; anchor "that's wrong"/"that's not right" to the start of the message or after "no,"); add negative tests.

Changed: ticket 04 opened.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 2 | Correction false positives | Should-fix, ticket 04 | auto | Misattributes feedback; no data loss |

## Review 3

Found (fresh reviewer, read by hand; `make check` green): no blockers. S1 from Review 2 is fixed. One should-fix:
- Should-fix (unresolved): the 2-word rule in `_CONTENT` (`memory/domain/feedback.py:24-30`) makes the most common correction undetectable: "No, it's Pune", "No, it is Pune", "Actually it is Pune". Cost: no CORRECTION signal, no SUPERSEDE hint to the Extractor, no Skill-failure or abandon effect. The explicit path and "no, I meant X" still work. Suggested fix: allow one non-closer word after `it's`/`it is`/`that's`, extend the closers list (late, enough, nothing, cool, sure, right, true, hard, easy, fine), add positive and negative tests.
- Nits: "No, Pune" (no clause) is not detected; the closer list is closed and English only.

Decided: the loop limit (3 rounds) is reached, so no ticket 05. Left unresolved and reported in the PR; classified needs-human-review.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 3 | Single-word corrections missed | Unresolved; stop loop, draft PR | auto | Factory rule: 3 rounds max |

## Review 3 follow-up

Fixed after the PR opened, at the user's request ("fix it"): `_CONTENT` now needs one word, not two, that is not a closer; the closer list gained late, enough, nothing, cool, sure, right, true, hard, easy, sorry. "No, it's Pune", "No, it is Pune", "Actually it is Pune" are corrections again; "No, it's late/ok/enough/cool" and "No, I'm sorry" are not. Tests added.

| Phase | Question | Answer | By | Why |
|---|---|---|---|---|
| Review 3 | Single-word corrections missed | Fixed: one non-closer word, closers extended | user | "fix it" |
