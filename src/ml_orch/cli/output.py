"""One output boundary for diagnostics, prompts and command results."""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, TextIO

from ml_orch.ops.redact import SecretRedactor, detect_suspicious_secrets


@dataclass
class Output:
    machine: bool
    stdout: TextIO = field(default_factory=lambda: sys.stdout)
    stderr: TextIO = field(default_factory=lambda: sys.stderr)
    command: str = ""
    data: Any = None
    warnings: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    redactor: SecretRedactor = field(default_factory=SecretRedactor)

    def __post_init__(self) -> None:
        self.redactor.register(
            *(v for k, v in os.environ.items() if detect_suspicious_secrets({k: v}))
        )

    def confirm(self, message: str) -> bool:
        if self.machine:
            return False
        print(
            self.redactor.text(message + " [y/N] "),
            file=self.stderr,
            end="",
            flush=True,
        )
        return sys.stdin.readline().strip().lower() in ("y", "yes")

    def finish(self, status: int = 0, code: str = "", message: str = "") -> int:
        payload = self.redactor.data(
            {
                "schema_version": "cli.v1",
                "ok": status == 0,
                "command": self.command,
                "data": self.data,
                "error": {"code": code, "message": message} if status else None,
                "warnings": self.warnings,
                "next_actions": self.actions,
            }
        )
        if self.machine:
            print(json.dumps(payload, allow_nan=False), file=self.stdout)
        else:
            data = payload["data"]
            if data is not None:
                print(
                    data
                    if isinstance(data, str)
                    else json.dumps(data, indent=2, allow_nan=False),
                    file=self.stdout,
                )
            if status:
                print(payload["error"]["message"], file=self.stderr)
            for item in payload["warnings"] + payload["next_actions"]:
                print(item, file=self.stderr)
        return status
