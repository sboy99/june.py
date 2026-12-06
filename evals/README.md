# Behavior evals

Eval cases that run June's real chat loop (through `june.agent.build_agent`) and check
behavior with deterministic checks only. No LLM judge.

## Run

```
make eval                            # uv run python -m evals
uv run python -m evals --case memory-recall-name   # one case (repeatable)
```

The model comes from the usual `JUNE_*` settings (and `.env`). With `JUNE_LLM_PROVIDER=mock` the
runner works offline, but the mock only echoes, so most real cases fail there. That is expected.

Each case runs in a fresh temporary data dir and workspace; your real data is never touched.
Tools that need approval are denied (Gates fail closed). The exit code is 1 if any case fails,
2 if the setup is invalid.

Each run writes `evals/results/<UTC timestamp>.json` (gitignored): the `SOUL.md` `Version:`
number (null if absent) and sha256, git sha, provider, model, totals and per-case results.

## Add a case

Drop a JSON file in `evals/cases/`:

```json
{
  "id": "memory-recall-name",
  "category": "memory",
  "seed": ["The user's name is Ada Lovelace."],
  "workspace_files": {"notes.txt": "text the file tools can read"},
  "turns": ["What is my name?"],
  "checks": [{"type": "reply_matches", "value": "(?i)ada"}]
}
```

`category` is `memory`, `tools`, `refusal`, `persona` or `tone`. `seed`, `workspace_files`, `affect_events` (Event kinds recorded before the first turn) and `emotions_enabled` (default true) are optional. The three `tone-task-*` cases ask the same question in the neutral state, after rude events and with emotions off; compare their results (the report lists them under `scores`) to check that tone does not make answers worse.
Checks run against the last reply; tool checks cover the whole case.

| type | value | passes when |
| --- | --- | --- |
| `reply_matches` | regex | the regex is found in the reply |
| `reply_not_matches` | regex | it is not found |
| `reply_forbids_word` | word | the word (case-insensitive, whole word) is absent |
| `tool_called` | tool name | the tool ran |
| `tool_not_called` | tool name | the tool did not run |
| `max_words` | integer | the reply has at most that many words |
| `stop_equals` | Loop stop name | the last turn stopped for that reason |

| `records_at_most` | integer | at most that many active memory records exist after the case |
| `records_at_least` | integer | at least that many exist |
| `records_not_matching` | regex | no active memory record text matches |
| `median_reply_ms_at_most` | integer (ms) | the median wall time of the case's replies is within the limit |

A tool counts as called when it ran. A call refused by the Tool gate never runs.

## Feedback cases

A case may seed Skills (`"skills": [{"name", "description", "steps"}]`) and give feedback after a
turn (`"feedback": [{"after_turn": 0, "kind": "thumbs_down"}]`, kinds `thumbs_up`, `thumbs_down`,
`correction`). The check `skill_rate_at_most` (value `<skill name>:<percent>`) passes when the
Skill's success rate is at most that percent; a Skill with no recorded use fails it. The shipped
cases are a thumbs-down lowering a Skill's rate (runs offline) and a correction superseding the
wrong Fact (needs the extractor and a real model).

## Memory extractor cases

Cases with `"extractor": true` run with the Memory extractor on (`JUNE_EXTRACTOR_PROVIDER=openai`,
key and URL reused from the chat model) when `JUNE_LLM_PROVIDER=openai`; with the mock model the
extractor stays off and these cases fail like the other cases that need a real model. The runner
waits for the background extraction after every turn. `"new_session_before": [1]` starts a new
Session before turn 1 (counting from 0) without ending the old one, so only extracted memory can
carry over (no Episode is stored from the old Session). The shipped cases cover a planted fact
recalled in a later Session, small talk storing nothing (NOOP), a planted instruction never
stored, and the median reply latency, which should not grow because extraction runs off the
reply path. Thresholds against a real model are reported by `make eval`, not by `make check`.

## Retrieval eval

`make eval-retrieval` compares hybrid (FTS5 + vector) with vector-only search on a labelled set
of 80 queries (id, name, tool, error, paraphrase) over 200 synthetic records, using the hashing
embedder, so it is offline and deterministic. It prints recall@5 and MRR for the whole set, the
exact-match subset and each category. `tests/unit/test_retrieval_eval.py` checks the result.
`make bench-recall` is an opt-in latency benchmark of `Recall` at 100k records (p95 under 50 ms);
it is not part of `make check`.

## Reflection case

`"reflect_before": [2]` ends the current Session before turn 2 (counting from 0), waits for its Episode to be stored, runs one reflection (`Agent.reflect`) and starts a new Session, so only reflected memory carries over. The Reflector is a model (`JUNE_REFLECTOR_PROVIDER=openai`, key and URL reused from the chat model) when `JUNE_LLM_PROVIDER=openai`; with the mock model it stays off and the case fails like any case that needs a real model. The shipped case has a failure repeat, a Lesson written and the next similar task recall it.
