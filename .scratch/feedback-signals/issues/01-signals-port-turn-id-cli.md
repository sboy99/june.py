# 01: Feedback signals, recorder port, Turn id, Skill stats and CLI

Status: closed
Blocked by: none

Implement Turn id and its SQLite migration, `FeedbackSignal` and the implicit rules, the `FeedbackRecorder` and `SkillStatsStore` ports with in-memory and SQLite adapters and contract suites, `TurnContext` recording in `ChatService`, `RecordFeedback` (effects on importance and Skill stats), the `/up` and `/down` CLI commands and agent wiring, from `.scratch/feedback-signals/spec.md` (SHIP-522). Stories 1, 3-8.

Done when: `make check` passes; every signal kind is stored with user_id, session_id, turn id; a thumbs-down on a Turn with a loaded Skill lowers its rate.
