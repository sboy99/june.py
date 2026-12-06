"""Operator-only `june jobs` commands: manage scheduled Jobs from the command line.

Deliberately not exposed as an agent tool or HTTP route (ADR 0018).
"""

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from june.interfaces.cli.errors import command_parser, exit_code_for, parse_args, render_error
from june.scheduling import Job, JobKind, JobStore
from june.shared import AgentError, Clock, DomainError, IdGenerator

_USER_HELP = "owner of the Job"


def _parser() -> argparse.ArgumentParser:
    parser = command_parser("june jobs", "Manage scheduled Jobs.")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="create a Job")
    add.add_argument("--user", required=True, help=_USER_HELP)
    add.add_argument("--name", required=True)
    add.add_argument("--schedule", required=True, help="5-field cron or '@every <n><s|m|h|d>'")
    what = add.add_mutually_exclusive_group(required=True)
    what.add_argument("--prompt", help="prompt to run on each occurrence")
    what.add_argument("--reflect", action="store_true", help="reflect on memory instead")
    what.add_argument(
        "--consolidate", action="store_true", help="same as --reflect (stored as consolidate)"
    )

    listing = commands.add_parser("list", help="list a user's Jobs")
    listing.add_argument("--user", required=True, help=_USER_HELP)

    for verb in ("remove", "enable", "disable"):
        command = commands.add_parser(verb, help=f"{verb} a Job")
        command.add_argument("--user", required=True, help=_USER_HELP)
        command.add_argument("job_id")
    return parser


def parse_jobs_args(argv: Sequence[str], stdout: TextIO, stderr: TextIO) -> argparse.Namespace:
    """Parse `jobs` arguments; exits via `SystemExit` on `--help` or bad arguments."""
    return parse_args(_parser(), argv, stdout, stderr)


async def run_jobs(
    store: JobStore,
    argv: Sequence[str],
    *,
    clock: Clock,
    ids: IdGenerator,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run one `jobs` subcommand; returns the process exit code."""
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    args = parse_jobs_args(argv, out, err)
    try:
        if args.command == "add":
            return await _add(store, args, clock, ids, out)
        if args.command == "list":
            return await _list(store, args.user, out)
        return await _change(store, args, clock, out)
    except AgentError as exc:
        print(render_error(exc), file=err)
        return exit_code_for(exc)


def _job_kind(args: argparse.Namespace) -> JobKind:
    if args.reflect:
        return JobKind.REFLECT
    return JobKind.CONSOLIDATE if args.consolidate else JobKind.PROMPT


async def _add(
    store: JobStore, args: argparse.Namespace, clock: Clock, ids: IdGenerator, out: TextIO
) -> int:
    kind = _job_kind(args)
    job = Job.create(
        user_id=args.user,
        name=args.name,
        prompt=args.prompt or "",
        schedule=args.schedule,
        clock=clock,
        ids=ids,
        kind=kind,
    )
    await store.add(job)
    print(f"added {job.id}", file=out)
    return 0


async def _list(store: JobStore, user: str, out: TextIO) -> int:
    for job in await store.list_for_user(user):
        state = "enabled" if job.enabled else "disabled"
        print(
            f"{job.id}\t{job.name}\t{job.kind.value}\t{job.schedule.text}\t{state}"
            f"\tnext {job.next_run_at.isoformat()}",
            file=out,
        )
    return 0


async def _change(store: JobStore, args: argparse.Namespace, clock: Clock, out: TextIO) -> int:
    if args.command == "remove":
        done = await store.remove(args.user, args.job_id)
    else:
        job = await store.set_enabled(args.user, args.job_id, args.command == "enable", clock.now())
        done = job is not None
    if not done:
        raise DomainError(f"no job {args.job_id!r} for user {args.user!r}")
    past = "removed" if args.command == "remove" else f"{args.command}d"
    print(f"{past} {args.job_id}", file=out)
    return 0
