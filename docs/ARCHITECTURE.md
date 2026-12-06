# Architecture

## Goals
A modular agent whose boundaries are enforced by tooling, so vendors can change and core logic stays testable.

## Diagrams

Design diagrams (v1 and v1.1) and their text descriptions are in [diagrams.md](diagrams.md). Read it only when you need the intended overall shape; the Status table below is the source of truth for what is built.

## Module map
- `memory`: facts, episodes, skills (domain, application, adapters inside)
- `runtime`: laid out as `domain` (Budget, `LoopStop`, `LoopResult`), `application` (loop, chat, context, persona state, compaction, session closer, Sub-agent runner, gated tools) and `adapters` (`RegistryToolRunner`, which wraps the Tool registry in a `ToolExecutor` and records tool-call latency)
- `safety`: laid out like `memory`. Ports (`ports.py`): `Classifier`, `Judge`, `Approver`, plus `Decision`, `Verdict`, `GateName` and `RiskLevel`.
  - `domain`: the gate policy table (`policy`, `GATE_POLICIES`), and `protected_paths`. Pure, no I/O.
  - `application`: the four Gates (`input_gate`, `tool_gate`, `memory_write_gate`, `end_loop_gate`) and `decide`, the shared decision step that runs the classifier and judge, applies the policy and logs.
  - `adapters`: pattern, secret, protected-text and reply-size (`LengthClassifier`) classifiers. Tone: `ToneClassifier` (insult and threat rules) and `ModelToneJudge` (a plain `complete(prompt)` callable, so `safety` never imports `llm`); `domain.tone` holds the closed `ToneCategory` list and the `ToneCap` ladder.
- `conversation`: sessions and turns. `domain` holds the pure immutable `Session` and `Turn` (`session`), `ports.py` holds `SessionStore`, `adapters` holds the SQLite and in-memory stores. No `application` layer yet (no orchestration to put there)
- `tooling`: laid out like `memory` (`domain`, `application`, `adapters`, `ports.py`). Ports: `Tool`, `ToolRegistry`, `Sandbox`, `McpTransport`, `Fetcher`, `WorkspaceFiles`, `FactSaver` and `SubAgentRunner`.
  - `domain`: argument validation (`validation`), the SSRF URL and address policy (`net_policy`), what counts as fetched text (`web_content`) and the MCP tool naming and schema rules (`mcp_naming`, `mcp_schema`). Pure, no I/O.
  - `application`: `ToolExecutor` (looks a tool up in any `ToolRegistry`, validates arguments, runs it, wraps unexpected failures as `ToolError`) and `application/tools`, every `Tool`: `read_file`, `write_file`, `web_fetch` (Risk `medium`, output framed as untrusted), `run_command` (Risk `high`; see [ADR 0014](adr/0014-sandbox-backends.md)), the MCP tools (`mcp__<server>__<tool>`, Risk `high`, output framed as untrusted; see [ADR 0015](adr/0015-mcp-client.md)), `remember` (stores a Fact through `FactSaver`, which the agent builder fills from `RememberFact` with source `agent`; Risk `low`, guarded by the Memory-write gate; not a Sub-agent default) and `delegate` (parallel Sub-agents, Risk `low`, output framed as untrusted; see [ADR 0016](adr/0016-sub-agents.md)). `application/helpers` holds functions shared by tools that are not tools themselves (`arguments`, `sub_agent_output`), and `application/mcp_tools` builds the MCP tools of one server. A tool validates its arguments, calls a port and frames the result; it never touches a vendor or the filesystem itself.
  - `adapters`: `InMemoryToolRegistry`, `LocalWorkspaceFiles` (confined, atomic file I/O; `workspace_resolver` and `atomic_write` hold its two parts), `HttpxFetcher` (httpx; checks every hop and connects to the validated address), `LocalSandbox` and `DockerSandbox`, and `mcp_stdio` (JSON-RPC to a server subprocess; servers start in `agent.start_mcp_servers`, not in `build_agent`). A file-based registry would be another `ToolRegistry` adapter
- `scheduling`: laid out like `memory`. Domain (`domain/`): `Job`, `Schedule`, `JobRun` and `SchedulerConfig`. Application (`application/`): the Tick and the `JobRunner`. Ports (`ports.py`) and `adapters/` stay. Cron and `@every` Schedules (UTC), Jobs, the `JobStore` port (SQLite and in-memory adapters) and the idempotent Tick that claims due Jobs with a compare-and-set; the `JobRunner`, which runs claimed Jobs (`prompt` Jobs through the Chat service under a scheduled Budget, `consolidate` (alias `reflect`) Jobs through Reflection) and records each as a `JobRun` in the `RunStore`, started by `june scheduler` (see [ADR 0017](adr/0017-scheduling-semantics.md), [ADR 0018](adr/0018-scheduled-runs-through-the-runtime.md))
- `llm`: `ports.py` (`ChatModel` and its message types) and `adapters` (mock, OpenAI-compatible, and `MeteredChatModel`, a decorator that times each call and records its Usage under `model` and `purpose`) only; there is no domain or application code, so the `Inside every module` contract does not cover it
- `interfaces`: one package per interface, `interfaces/<name>/` with its own entry point (see [ADR 0022](adr/0022-interfaces-one-package-per-interface.md)). Today that is the CLI in `interfaces/cli/`: `chat` (many turns on one Session), `ask` (one request, the reply alone on stdout), `jobs` and `scheduler`. Stdout carries only the conversation, errors are one stderr line, exit codes come from one table, and Ctrl-C (130) and SIGTERM (143) cancel the work and run the same cleanup (see [ADR 0019](adr/0019-cli-contract-exit-codes-and-streams.md)). When stderr is a terminal, `interfaces/cli/activity.py` renders live tool-call notes and a thinking spinner from the Activity reporter, and `chat` styles its banner and prompt (see [ADR 0024](adr/0024-activity-reporter-and-terminal-notes.md))
- `observability`: structured logging, Request context, redaction and Metrics (see [ADR 0023](adr/0023-metrics-via-context-variables.md)). The `Metrics` port (`metrics.py`) records model-call latency and tokens, tool-call latency and Gate decision counts, with labels and numbers only. The active `Metrics` and the current Run's accumulator sit in context variables (default no-op), so Sub-agent usage rolls into the delegating Run and concurrent Runs stay apart. `recording.py` holds the `record_*` functions, `cost.py` the pure cost from operator-set Prices, `run_scope.py` the Run scope that logs one `run_metrics` line when a Run ends, and `adapters/in_memory_metrics.py` the in-memory adapter with `snapshot()` (built only by the agent builder). Spans: `observability` also holds request context and spans: the interface edge (CLI `ask`, each `chat` turn, each scheduler job run) binds a `trace_id` with `ensure_trace`, `ChatService.chat` reuses it, and the agent loop and Gate decisions log one `span` line each (`model.call`, `tool.call`, `gate.decision`) with `span_id` and `parent_span_id`. The Activity reporter (`activity.py`, [ADR 0024](adr/0024-activity-reporter-and-terminal-notes.md)) is a second context-variable port: the agent loop reports model and tool events (tool name, redacted argument preview, outcome, duration) for an interface to render. Stdlib only, no OpenTelemetry; prompts and tool data appear as size and hash only
- `shared`: errors, ids, clock
- `config.py`: the only reader of environment variables
- `agent.py`: the only place where wiring happens (`build_agent`, `Agent`, MCP start and stop). Two sibling helper modules hold cohesive groups it calls, as [ADR 0025](adr/0025-one-agent-builder.md) allows: `agent_tooling.py` (the Tool gate, `delegate` and the main loop) and `agent_scheduling.py` (the Job runner). `build_agent` stays the single entry point, and the helpers follow the same import rules

## Status

What is built, read from `src/june/` and `agent.py`. Status is `done` (works end to end from the CLI), `partial` (built, with a stated gap) or `not built`.

| Module or interface | Status | What ships | ADR |
|---------------------|--------|------------|-----|
| `memory` | partial | Feedback signals (explicit thumbs and corrections, implicit re-ask, rephrase and abandon) stored through the `FeedbackRecorder` port and fed to the Extractor, with Skill stats and importance effects applied by `RecordFeedback` in `runtime`; Facts, Episodes and Skills; SQLite index with hybrid search (FTS5 keyword + `sqlite-vec` vectors merged by Reciprocal Rank Fusion; Python cosine fallback if the extension is missing); hashing and OpenAI-compatible embedders; extractive and model summarizers; Recall, Remember, Reflection (the `Reflect` use case replaced Consolidation, ADR 0035: a `Reflector` port proposes Facts, Lessons, user model updates under reserved Profile keys and Trajectory candidates, which go to the `TrajectorySink` port and never to Skills), file-based Skill store with FTS5 Skill search (`skills` table in the memory database). Records carry the schema v2 fields (type, importance, confidence, affect, supersession and source links, last accessed, required session id) and the SQLite index migrates old databases when it opens; `MemoryRouter` sanitizes candidates and routes them by Memory type to Facts, pending Episodes or the `AffectStore` (a relationship event is saved as a pending Episode first, then recorded by closed Event kind; `SqliteAffectStore` in its own `affect.db` keeps rapport, trust and a mood that decays on read, with every change linked to its source Episodes; exposed as `Agent.affect`; nothing yet reads it into replies, R1.6); it is built by the agent builder and exposed on `Agent`; the `MemoryExtractor` calls it after each answered Turn (one `Extractor` call, off the reply path, started by `ChatService` through the runtime `TurnExtraction`; the default `NoOpExtractor` proposes nothing, `JUNE_EXTRACTOR_PROVIDER=openai` turns it on), and reconciles supersede and update through `RememberFact`; Recall ranks by one Recall score (relevance, recency from last accessed, importance) and marks the returned records as accessed (`VectorIndex.touch`); nothing yet fills Importance beyond its default. Gap: `Forget` (Retention) is built and held by `Agent` but nothing calls it, so no memory expires | [0002](adr/0002-ddd-lite.md), [0020](adr/0020-model-summarizer-and-pending-episode-trigger.md), [0026](adr/0026-versioned-sqlite-index-migration.md), [0027](adr/0027-hybrid-fts5-vector-retrieval.md), [0028](adr/0028-combined-recall-score.md), [0029](adr/0029-gate-3-redacts-secrets-and-routes-by-memory-type.md), [0030](adr/0030-automatic-memory-extraction.md), [0031](adr/0031-affect-and-relationship-store.md), [0034](adr/0034-feedback-signals.md), [0035](adr/0035-reflection-cycle.md) |
| `runtime` | done | Agent loop with Budget and Loop guard, Chat service, context builder, Compaction, Session closer, Sub-agent runner, gated tool runner | [0009](adr/0009-tool-runner-port-lives-in-runtime.md), [0016](adr/0016-sub-agents.md) |
| `safety` | partial | The four Gates, decision step and policy table; pattern, secret, protected-text and reply-size classifiers; fail-closed. Gap: no `Judge` or `Approver` adapter is wired, so a Tool gate `ask` is denied | [0011](adr/0011-gates-fail-closed.md) |
| `conversation` | done | Session and Turn (each Turn has an id; the SQLite store migrates old rows), SQLite and in-memory stores (no application layer) | [0021](adr/0021-domain-application-adapters-in-every-module.md) |
| `tooling` | done | `read_file`, `write_file`, `web_fetch` (SSRF-safe), `run_command` (Docker or local sandbox), MCP client tools, `remember`, `delegate` | [0012](adr/0012-tool-definition-and-registry-adapter.md), [0013](adr/0013-ssrf-safe-web-fetch-connection-policy.md), [0014](adr/0014-sandbox-backends.md), [0015](adr/0015-mcp-client.md) |
| `scheduling` | done | Cron and `@every` Schedules, Jobs, idempotent Tick, Job runner with `prompt` and `consolidate`/`reflect` Jobs, Job runs, graceful shutdown | [0017](adr/0017-scheduling-semantics.md), [0018](adr/0018-scheduled-runs-through-the-runtime.md) |
| `llm` | partial | Mock and OpenAI-compatible Chat models, metering decorator. Gap: no adapter for a non-OpenAI-compatible API | none |
| `observability` | done | JSON logging, Request context, redaction, Spans, Metrics and the `run_metrics` line (stdlib only, no export to an external backend) | [0007](adr/0007-observability-above-shared-layer.md), [0023](adr/0023-metrics-via-context-variables.md), [0024](adr/0024-activity-reporter-and-terminal-notes.md) |
| `interfaces/cli` | done | `ask`, `chat` (with `/up` and `/down` to rate an answer), `jobs`, `scheduler`, one exit-code table, live notes on a terminal stderr | [0019](adr/0019-cli-contract-exit-codes-and-streams.md), [0022](adr/0022-interfaces-one-package-per-interface.md), [0024](adr/0024-activity-reporter-and-terminal-notes.md) |
| `shared`, `config.py`, `agent.py` | done | Errors, ids, clock; the one settings reader; the one agent builder | [0025](adr/0025-one-agent-builder.md), [0008](adr/0008-shared-domain-helpers-in-helper-py.md) |
| Docker image and compose | done | Non-root image, compose Scheduler service and CLI profile, see [DEPLOY](DEPLOY.md) | none |

Not built yet:
- Any interface other than the CLI (no HTTP API, chat bot or web UI).
- A way to approve a Tool gate `ask` interactively, and a model-based `Judge`.
- Automatic or manual forgetting of expired memory.
- A command to list Job runs (they are stored; read them from `jobs.db` or the logs, see the [runbook](RUNBOOK.md)).
- Metrics export (the `run_metrics` log line is the only output) and OpenTelemetry.

## Dependency rule and the five contracts
Higher layers import lower ones, never the reverse. Layers, top to bottom: interfaces and scheduling; runtime; conversation, memory, safety, tooling and llm (independent of each other); observability; shared (observability may import shared, never the reverse; see [ADR 0007](adr/0007-observability-above-shared-layer.md)). The contracts in `.importlinter`, run by `make arch`:

1. **Module layers**: the ordering above; same-level modules never import each other.
2. **Inside every module**: one rule applied to `memory`, `tooling`, `runtime`, `safety`, `scheduling` and `conversation`: adapters over application over domain. A module may lack a layer (`conversation` has no application), so those layers are optional in the contract. A single-layer module such as `llm` is left out.
3. **Pure domain**: `memory.domain`, `tooling.domain`, `safety.domain`, `runtime.domain`, `scheduling.domain` and `conversation.domain` import no pydantic, sqlite3, httpx, anthropic, openai, asyncio or adapters.
4. **Adapters private**: only the agent builder and tests import adapters.
5. **Vendor SDKs stay in adapters**: anthropic, openai, httpx, sqlite3 and docker only appear inside adapters.

Same-level modules cannot call each other, so a cross-module need becomes a port that the agent builder fills. Known cases: memory reflection needs a model (`memory.ports.Reflector`, filled by an OpenAI-compatible adapter; `Summarizer` for Episode summaries); safety judges need a model (`safety.ports.Judge`); sub-agent delegation needs the loop (`tooling.ports.SubAgentRunner`, filled by runtime).

## Gate policy

What each safety Gate checks, which Decisions it may return, and what happens when its checker fails (see [ADR 0011](adr/0011-gates-fail-closed.md)). The table is mirrored in code by `june.safety.GATE_POLICIES` (defined in `june.safety.domain.policy`).

| Gate | Checks | Decisions | On checker error |
|------|--------|-----------|------------------|
| `input` | user message text | `allow`, `deny` | `deny` |
| `tool` | tool call name and arguments | `allow`, `deny`, `ask` | `deny` |
| `memory_write` | text about to be remembered | `allow`, `deny` | `deny` |
| `end_loop` | final assistant answer | `allow`, `deny` | `allow` |

Gate 4 also checks tone ([ADR 0033](adr/0033-gate-4-rewrites-tone-violations.md)): `EndLoopGate.check_tone` runs the rules, then the judge on every reply, and fails open. A blocked reply is rewritten once, the turn is regenerated once in the neutral Persona state, then a fixed neutral reply is returned (`runtime.application.reply_tone`); every step is logged as an `end_loop` decision with the category as the reason.

Gates are wired in `agent.py`: the Input and End-loop gates guard `ChatService`, the Memory-write gate guards memory writes and the Skill store, and `Agent.tool_runner` is `GatedToolRunner(RegistryToolRunner(ToolRegistry))`, with `ToolGate` rating tools from the registry's Risk levels (see [ADR 0012](adr/0012-tool-definition-and-registry-adapter.md)). `delegate` is registered after the built-in tools; its Sub-agents get an allowlist over a gated runner, so their calls pass the Tool gate too, and the main `AgentLoop` is given the gated runner. MCP tools are added to the registry and gate by `start_mcp_servers`, which re-wires `delegate` and the loop (see [ADR 0016](adr/0016-sub-agents.md)). A blocked turn ends as `safety_denied`.

Gate 3 also has `sanitize`, which redacts secrets with the log redaction patterns and then runs the same classifier on the redacted text, so poisoning and injection are still denied; the Memory router uses it ([ADR 0029](adr/0029-gate-3-redacts-secrets-and-routes-by-memory-type.md)). `check` still denies secrets.

Every decision is also counted in Metrics by `gate` and `decision` (after policy normalisation, so an `ask` turned into `deny` counts as `deny`). Every decision logs `gate`, `decision`, `risk`, `reason` and `subject_digest` (a Content digest, never the raw text). `ask` is treated as `deny` until a confirmation flow exists.

## Coding standards

How code is shaped inside a module. The layer contracts above say where code may import from; these say what goes in a file. Reviewers check them, and `make check` enforces the ones it can.

- **Layout.** Each module has `ports.py`, `domain/`, `application/` and `adapters/` (a folder with nothing to hold is not created; see [ADR 0021](adr/0021-domain-application-adapters-in-every-module.md)). All protocols and interfaces live in the module's `ports.py`. Implementers of a port live in `adapters/`. Logic that combines several ports lives in `application/`. Pure types and rules live in `domain/`: no I/O, no logging, no vendor SDK.
- **Adapters do the external calls.** Anything that touches the filesystem, the network, a subprocess, a database or a vendor SDK is an adapter behind a port. Application code, including every tool's `run`, calls the port and never the outside world.
- **One concept per file.** A file holds one tool, one adapter, one use case or one family of rules, named after it (`read_file.py`, `httpx_fetcher.py`, `net_policy.py`). When a file grows a second concept, split it.
- **One tool per file.** `tooling/application/tools/` holds only tools, each in its own file. A tool's `run` validates its arguments, calls ports and frames the result.
- **Tool definitions are data at the top of the file.** Each tool declares `TOOL_NAME`, `TOOL_DESCRIPTION` and `TOOL_PARAMETERS` (or a template where a value comes from configuration, as in `delegate`) as module constants, then builds its `ToolDefinition` from them. Changing a name, description or schema is a one-line edit; the definition is never written inline in the class.
- **Helpers live apart from the thing they help.** A function used by several files, or that is not the file's one concept, moves out. Shared application functions go in `application/helpers/`; pure rules go in `domain/`; the parts of an adapter go in their own adapter files (`workspace_resolver`, `atomic_write`). A small private function that serves only its own file stays there with a leading underscore.
- **Named constants.** Limits, timeouts, notes and message templates are module constants at the top of the file, not literals in the body.
- **Immutability.** Value types are frozen dataclasses; functions return new objects rather than changing their arguments.
- **Errors.** Expected failures raise an `AgentError` subclass (`ToolError`, `SafetyDenied`, ...) with a safe message that never holds secrets, file contents or response bodies. Unexpected exceptions are never swallowed.
- **Size.** Functions stay under about 50 lines and files under 800; deeper than four levels of nesting is a reason to use early returns.
- **Tests.** Application code is tested against fake ports; adapters have their own tests, and a port with several implementers has a contract suite under `tests/contract/`. A change that moves code keeps every existing assertion.

## One request, end to end
1. `june` (CLI) builds `Settings` from `JUNE_*` environment variables.
2. `build_agent(settings)` reads the persona file and returns an `Agent`; a missing or empty file stops startup with a one-line error.
3. With no command, the CLI prints `june <version> ready (persona: <n> chars)` and exits 0.
4. `june chat` and `june ask` validate their arguments, start the MCP servers, start a Session and send each message through the Chat service, whose runtime loop calls ports (`ChatModel`, memory ports, tools) and returns a reply. Adapters behind those ports are the only code that touches vendors.
5. The reply goes to stdout, any failure to stderr as one line, and the exit code comes from the table in [ADR 0019](adr/0019-cli-contract-exit-codes-and-streams.md).
6. Each Chat service turn is a Run: it binds a Run scope and the in-memory `Metrics` built by the agent builder, and ends with one `run_metrics` log line (tokens, cost from `JUNE_LLM_INPUT_PRICE_PER_MTOK` and `JUNE_LLM_OUTPUT_PRICE_PER_MTOK`, call counts, latency per model and tool, Gate decision counts), also on error or cancel. Scheduled prompt Jobs run through the same Chat service, so they emit it too.
7. On exit, including Ctrl-C (130) and SIGTERM (143), the CLI ends the Session through the Session closer, waits for it (bounded), and stops the MCP servers so no server subprocess outlives the command.

## Where to add things
- **Adapter**: add a file under the module's `adapters/`, implement the port, and register it in `agent.py`. For example a Qdrant memory adapter goes in `memory/adapters/qdrant.py`, implements `VectorIndex` and is registered in `agent.py`.
- **Tool**: implement the `tooling.Tool` port in `tooling/application/tools/`, calling a port for anything external, and add it to the registry built in `agent.py`.
- **Module**: create a package with a docstring, `__all__`, `ports.py` and `domain/`, `application/` and `adapters/` as needed (see [ADR 0021](adr/0021-domain-application-adapters-in-every-module.md)). Add it to the layers contract, to the `containers` of `Inside every module`, and its `domain` to `Pure domain` and its `application`, `domain` and `ports` to `Adapters private` and `Vendor SDKs stay in adapters`.

## Deliberately not here
Microservices, a DI container, an event bus.
