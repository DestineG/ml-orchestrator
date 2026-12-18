"""ml-orch console entry point."""

from __future__ import annotations

import argparse
import math
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from typing import NoReturn

from ml_orch.cli.commands import dispatch
from ml_orch.cli.output import Output
from ml_orch.contracts.errors import (
    BudgetExceededError,
    MlOrchError,
    StorageRateLimitError,
    TargetUnavailableError,
)


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)

    def print_help(self, file: object = None) -> None:
        raise Help(self.format_help())


class Help(Exception):
    pass


def parser() -> Parser:
    common = Parser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true")
    common.add_argument("--agent-mode", action="store_true")
    common.add_argument("-c", "--config")
    root = Parser(prog="ml-orch", parents=[common], allow_abbrev=False)
    sub = root.add_subparsers(required=True)
    commands = {}
    for name in [
        "init",
        "doctor",
        "plan",
        "run",
        "status",
        "logs",
        "policy",
        "stop",
        "resume",
        "advise",
        "reconcile",
        "cleanup",
        "conformance",
        "agent-skill",
        "grant",
        "workflow",
    ]:
        p = sub.add_parser(name, parents=[common], allow_abbrev=False)
        p.set_defaults(command=name)
        commands[name] = p
        if name in ("grant", "workflow"):
            group = p.add_subparsers(required=True)
            for verb in (
                "create list show revoke" if name == "grant" else "run status tick stop"
            ).split():
                q = group.add_parser(verb, parents=[common], allow_abbrev=False)
                q.set_defaults(command=name + " " + verb)
                commands[name + " " + verb] = q
    commands["init"].add_argument("--dir", default=".")
    for name in ("plan", "run", "workflow run", "grant create"):
        commands[name].add_argument("file")
    for name in (
        "grant show",
        "grant revoke",
        "workflow status",
        "workflow tick",
        "workflow stop",
        "logs",
        "policy",
        "stop",
        "resume",
        "advise",
    ):
        commands[name].add_argument("id")
    p = commands["grant create"]
    p.add_argument("--max-spend", type=float)
    p.add_argument("--ttl-s", type=float, default=86400)
    p.add_argument("--allow-warm-reuse", action="store_true")
    p.add_argument("--allow-resume", action="store_true")
    commands["grant revoke"].add_argument("--stop-active", action="store_true")
    for name in ("run", "workflow run", "resume", "workflow tick"):
        p = commands[name]
        p.add_argument("--watch", action="store_true")
        p.add_argument("--auto-resume", action="store_true")
        p.add_argument("--interval-s", type=float, default=5.0)
        if name != "workflow tick":
            p.add_argument("--grant")
        if name in ("run", "workflow run"):
            p.add_argument("--idempotency-key")
    commands["resume"].add_argument("--allow-restart-from-scratch", action="store_true")
    commands["resume"].add_argument("--target")
    for name in ("logs", "status"):
        commands[name].add_argument("--live", action="store_true")
        commands[name].add_argument("--state-dir")
    p = commands["logs"]
    p.add_argument("--tail-lines", type=int, default=80)
    p.add_argument("--max-bytes", type=int, default=8192)
    p.add_argument("--offset", type=int)
    p = commands["policy"]
    p.add_argument("--authorized-duration-s", type=int, required=True)
    p.add_argument("--hard-deadline-s", type=int, required=True)
    p.add_argument("--max-cu", type=float)
    p.add_argument("--max-usd", type=float)
    for name in ("cleanup", "reconcile"):
        commands[name].add_argument("--abandon-unknown")
    commands["cleanup"].add_argument("--stop-running", action="store_true")
    commands["cleanup"].add_argument("--purge-cache", action="store_true")
    commands["reconcile"].add_argument("--track")
    choice = commands["conformance"].add_mutually_exclusive_group()
    choice.add_argument("--target")
    choice.add_argument("--builtin-mock", action="store_true")
    return root


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Output("--json" in args)
    try:
        a = parser().parse_args(args)
        out.command = a.command
        if getattr(a, "state_dir", None) and (hasattr(a, "config") or a.live):
            raise ValueError("--state-dir is only for offline reads without -c")
        a.config = getattr(a, "config", "targets.json")
        a.agent = (
            getattr(a, "agent_mode", False)
            or os.getenv("ML_ORCH_AGENT_MODE") == "1"
            or not sys.stdin.isatty()
        )
        for value in vars(a).values():
            if isinstance(value, float) and (not math.isfinite(value) or value < 0):
                raise ValueError("expected finite nonnegative number")
        # Only Output may write to the original streams. Adapters can be noisy.
        with (
            open(os.devnull, "w", encoding="utf8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            return dispatch(a, out)
    except Help as exc:
        out.data = str(exc)
        return out.finish()
    except KeyboardInterrupt:
        out.actions.append("ml-orch status --json")
        return out.finish(
            1, "INTERRUPTED", "Watch interrupted. Remote work may still be running."
        )
    except BudgetExceededError as exc:
        return out.finish(3, "GRANT_REQUIRED", str(exc))
    except (ValueError, TypeError, KeyError, FileNotFoundError, FileExistsError) as exc:
        return out.finish(4, "INVALID_CONFIG", str(exc))
    except Exception as exc:  # noqa: BLE001 - redact opaque provider failures
        retry = (
            isinstance(
                exc,
                (
                    TargetUnavailableError,
                    StorageRateLimitError,
                    TimeoutError,
                    ConnectionError,
                ),
            )
            or (isinstance(exc, MlOrchError) and exc.retryable)
            or "429" in str(exc)
        )
        return out.finish(
            5 if retry else 1, "RETRYABLE" if retry else "FAILED", str(exc)
        )


if __name__ == "__main__":
    raise SystemExit(main())
