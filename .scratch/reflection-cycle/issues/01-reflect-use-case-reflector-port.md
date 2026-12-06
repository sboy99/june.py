# 01: Reflect use case, Reflector port, user model, lessons and trajectory sink

Status: ready-for-agent
Blocked by: none

Implement everything in `.scratch/reflection-cycle/spec.md` (SHIP-523): rename Consolidate to Reflect, `Reflector` port with NoOp and OpenAI-compatible adapters and contract suite, lessons, user model under reserved Profile keys, `TrajectorySink` port with in-memory adapter, idempotent and non-waiting concurrent runs, wiring (builder, closer, Job, config), ADR 0035, glossary, ARCHITECTURE.md, and the lesson-recall eval. One slice: the rename, port and behavior cannot be verified apart.

Done when: `make check` passes; all acceptance criteria hold: second run writes nothing new, concurrent runs one wins and the other exits cleanly, repeated-failure eval writes a lesson and recalls it next time.
