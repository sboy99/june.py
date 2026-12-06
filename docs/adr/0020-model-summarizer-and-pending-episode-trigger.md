# ADR 0020: Model summarizer, known facts in `distill`, and a pending-Episode trigger

- Status: accepted, amended by [0035](0035-reflection-cycle.md) (`distill` is replaced by the `Reflector` port; `Consolidate` is now `Reflect`)

## Context
Consolidation was wired but inert. The only Summarizer was `ExtractiveSummarizer`, whose `distill` returns no Facts, so every run marked Episodes consolidated and stored nothing. The trigger counted ended Sessions in memory, so it reset on restart and ignored Episodes from any other source. `distill` also saw no existing Facts, so a rephrased duplicate got a new id and was stored again.

## Decision
- Add `OpenAICompatibleSummarizer` behind the existing `Summarizer` port. `summarize` and `distill` may use different models (`JUNE_SUMMARIZER_MODEL`, `JUNE_SUMMARIZER_DISTILL_MODEL`). `ExtractiveSummarizer` stays the offline default and the test double; `JUNE_SUMMARIZER_PROVIDER` selects.
- Change the port: `distill(episodes, known_facts)`. `Consolidate` passes the user's newest active Facts, capped at 100. Dedupe by id and the Write guard stay in the use case; the model is advised, never trusted.
- The Session closer runs Consolidation when `Consolidate.pending_count(user) >= N` instead of counting ended Sessions. `Consolidate` splits pending Episodes into batches of at most 8000 characters of summary, so none is cut off before the model sees it; each batch is marked consolidated only after its Facts are stored. A failed batch and every later one stay pending. After a failed run the Session closer waits a per-user cooldown before the next attempt: 30 seconds doubling per consecutive failure up to one hour, and the full hour for a permanent adapter error. The cooldown is in memory, so a restart clears it.
- Prompts fence untrusted text in tags with a random per-call suffix, so content cannot close the fence.
- `entries` stays one table. Read-only SQL views `facts` and `episodes` expose typed columns for inspection.

## Consequences
Facts now appear after N Episodes when the model summarizer is configured. The trigger survives restarts. Each Consolidation sends Episode summaries and up to 100 Fact texts to the model vendor, so both are data leaving the machine; the Memory-write gate still checks every candidate. A permanently failing endpoint costs at most one model call per hour per user until it works again, and the backlog is then drained in batches.

## Alternatives considered
- Split `entries` into `facts` and `episodes` tables: loses the single cosine pass over both kinds and needs a migration; views give the same readability.
- Keep counting Sessions: simple, but resets on restart and misses Episodes from other sources.
- Dedupe by asking the model only: rejected; the use case still dedupes by id and Profile key.
