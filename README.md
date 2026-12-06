# june

![coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fsboy99%2Fjune%2Fmain%2Fbadges%2Fcoverage.json)

A modular AI agent built as a hexagonal modular monolith. It talks to a chat model, remembers Facts and Episodes between Sessions, runs gated tools, and can run Jobs on a Schedule. Architecture rules are enforced by tooling (`make arch`, `make check`).

June runs on an offline mock provider out of the box, so you can try everything below without an API key.

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker (optional): only for the container path and the default `run_command` sandbox

## Quickstart

```
git clone <repo-url> june
cd june
uv sync
uv run python -m june      # june 0.1.0 ready (persona: <n> chars)
make check                 # lint, format, types, architecture contracts, tests
```

`uv run june` is the same as `uv run python -m june`. If you activate `.venv` you can drop `uv run`. Runtime data goes to `.june/` (git-ignored).

## Try it on the mock provider

```
uv run june ask "hello"                  # prints: echo: hello (with no .env)
echo "hello" | uv run june ask           # message from stdin
uv run june chat                         # many turns on one Session; /exit or Ctrl-D to leave
```

The mock model only echoes. The reply is the only thing on stdout; when stderr is a terminal, `ask` and `chat` also show a note per tool call (`● read_file  path=README.md  ✓ 12 ms`) there, plus a thinking spinner when `JUNE_LOG_LEVEL` is WARNING or higher (at INFO the JSON log lines would collide with it), with no colour if `NO_COLOR` is set, and nothing when output is piped or redirected; logs are JSON lines on stderr (set `JUNE_LOG_LEVEL=WARNING` to quiet them).

## Use a real provider

Copy `.env.example` to `.env` (untracked; June reads it from the working directory) and set:

```
JUNE_LLM_PROVIDER=openai
JUNE_LLM_MODEL=<model name>
JUNE_LLM_API_KEY=<your key>
JUNE_LLM_BASE_URL=<optional, any OpenAI-compatible endpoint>
```

`.env.example` lists every `JUNE_*` setting with comments (embedder, summarizer, sandbox, MCP servers, Sub-agents, Scheduler). Without a model Reflector (`JUNE_REFLECTOR_PROVIDER=openai`, or `auto` with `JUNE_SUMMARIZER_PROVIDER=openai`) Reflection never stores Facts, Lessons or user model updates. A missing key or model stops startup with exit code 3.

## CLI

| Command | What it does |
|---------|--------------|
| `june` | boot and print a readiness line |
| `june ask [--user U] [message]` | one request, the reply alone on stdout (message from stdin if omitted) |
| `june chat [--user U]` | interactive Session |
| `june jobs add\|list\|remove\|enable\|disable --user U ...` | manage scheduled Jobs |
| `june scheduler` | run the Job runner until SIGTERM or Ctrl-C |

Add a Job and run the Scheduler:

```
uv run june jobs add --user default --name morning --schedule "0 8 * * *" --prompt "Summarise my day"
uv run june jobs list --user default
uv run june scheduler
```

Schedules are 5-field cron or `@every <n><s|m|h|d>` (at least 60 seconds), in UTC. Every command ends with an exit code (0 success, 2 usage, 3 configuration, 4 safety denied, 5 budget, and so on); the full table is in [ADR 0019](docs/adr/0019-cli-contract-exit-codes-and-streams.md) and `june --help`.

## Docker

```
docker build -t june:local .
docker compose up -d scheduler
```

See [DEPLOY](docs/DEPLOY.md) for configuration, volumes, secrets and the sandbox trade-off.

## Docs

- [Architecture](docs/ARCHITECTURE.md): module map, layer rules, status of what is built
- [Glossary](docs/GLOSSARY.md)
- [Decision records](docs/adr/)
- [Deploy (Docker and compose)](docs/DEPLOY.md)
- [Runbook](docs/RUNBOOK.md): operate and troubleshoot a deployed June
- [Contributing](CONTRIBUTING.md)
