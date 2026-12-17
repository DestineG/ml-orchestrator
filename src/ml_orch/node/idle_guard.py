"""Lease-wide watchdog. All deadlines are absolute UTC seconds."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ml_orch.contracts.errors import GenerationConflictError
from ml_orch.contracts.runtime_api import GenerationFence

from .job_supervisor import acquire_lock, atomic_write


class IdleGuard:
    def __init__(
        self,
        guard_dir: Path,
        lease_id: str,
        *,
        clock: Callable[[], float] = time.time,
        boot_id: str | None = None,
        require_process: bool = False,
    ):
        self.root = Path(guard_dir)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = self.root / "lock"
        self.path = self.root / "state.json"
        self.lease_id = lease_id
        self.clock = clock
        self.boot_id = boot_id
        self.require_process = require_process

    def _read(self, epoch: int | None = None) -> dict[str, Any]:
        state: dict[str, Any] = json.loads(self.path.read_bytes())
        if state["lease_id"] != self.lease_id or (
            epoch is not None and state["epoch"] != epoch
        ):
            raise GenerationConflictError("stale guard")
        return state

    def _save(self, state: dict[str, Any], **changes: Any) -> None:
        atomic_write(
            self.path, json.dumps({**state, **changes}, allow_nan=False).encode()
        )

    def _deadline(self, timeout: float, expiry: float | None) -> float:
        if not math.isfinite(timeout):
            raise ValueError("invalid timeout")
        deadline = self.clock() + timeout
        return deadline if expiry is None else min(deadline, expiry - 30)

    def arm(
        self, epoch: int, timeout_s: float, *, lease_expires_at_s: float | None = None
    ) -> float:
        with acquire_lock(self.lock, wait=True):
            state: dict[str, Any] = {
                "lease_id": self.lease_id,
                "boot_id": self.boot_id,
                "bound_fence": None,
                "backstop_deadline_s": None,
            }
            if self.path.exists():
                state = self._read()
                if epoch < state["epoch"] or state["phase"] == "RELEASING":
                    raise GenerationConflictError()
                if state["phase"] == "BUSY":
                    if epoch != state["epoch"]:
                        raise GenerationConflictError()
                    return float(state["backstop_deadline_s"])
                if state.get("lease_expires_at_s") is not None:
                    lease_expires_at_s = min(
                        state["lease_expires_at_s"],
                        lease_expires_at_s
                        if lease_expires_at_s is not None
                        else math.inf,
                    )
            deadline = self._deadline(timeout_s, lease_expires_at_s)
            if state.get("idle_deadline_s") is not None:
                deadline = min(deadline, state["idle_deadline_s"])
            self._save(
                state,
                epoch=epoch,
                phase="IDLE",
                idle_deadline_s=deadline,
                lease_expires_at_s=lease_expires_at_s,
            )
            return deadline

    def claim(self, epoch: int, fence: GenerationFence, backstop_s: float) -> None:
        with acquire_lock(self.lock, wait=True):
            state = self._read(epoch)
            now = self.clock()
            if state["phase"] == "BUSY" and state.get("bound_fence") == fence.to_dict():
                if (
                    state.get("backstop_deadline_s") is None
                    or now >= state["backstop_deadline_s"]
                ):
                    raise GenerationConflictError("lease expired")
                return
            if (
                fence.lease_id != self.lease_id
                or state["phase"] not in ("IDLE", "ROTATING")
                or now >= state["idle_deadline_s"]
            ):
                raise GenerationConflictError("lease unavailable")
            self._save(
                state,
                phase="BUSY",
                bound_fence=fence.to_dict(),
                idle_deadline_s=None,
                backstop_deadline_s=now + backstop_s,
            )

    def update_backstop(self, epoch: int, backstop_s: float) -> None:
        with acquire_lock(self.lock, wait=True):
            state = self._read(epoch)
            now = self.clock()
            if state["phase"] != "BUSY" or now >= state["backstop_deadline_s"]:
                raise GenerationConflictError()
            self._save(state, backstop_deadline_s=now + backstop_s)

    def terminal(
        self, epoch: int, *, retain: bool, idle_timeout_s: float | None
    ) -> bool:
        with acquire_lock(self.lock, wait=True):
            state = self._read(epoch)
            if state["phase"] == "RELEASING":
                return True
            if state["phase"] == "IDLE":
                return False  # replay after a committed manifest
            if state["phase"] != "BUSY":
                raise GenerationConflictError()
            if retain and idle_timeout_s and idle_timeout_s > 0:
                self._save(
                    state,
                    phase="IDLE",
                    bound_fence=None,
                    backstop_deadline_s=None,
                    idle_deadline_s=self._deadline(
                        idle_timeout_s, state.get("lease_expires_at_s")
                    ),
                )
                return False
            self._save(state, phase="RELEASING")
            return True

    def begin_rotation(self, from_epoch: int, to_epoch: int) -> None:
        with acquire_lock(self.lock, wait=True):
            state = self._read()
            if state["phase"] not in ("IDLE", "ROTATING") or to_epoch <= from_epoch:
                raise GenerationConflictError()
            if state["epoch"] == to_epoch:
                return
            if state["epoch"] != from_epoch:
                raise GenerationConflictError()
            self._save(state, phase="ROTATING", epoch=to_epoch)

    def running(self) -> bool:
        try:
            with acquire_lock(self.root / "process.lock"):
                return False
        except BlockingIOError:
            return True
        except PermissionError:
            if os.name == "nt":
                return True
            raise

    def status(self) -> tuple[bool, float | None]:
        with acquire_lock(self.lock, wait=True):
            if not self.path.exists():
                return False, None
            state = self._read()
            deadline = state["idle_deadline_s"]
            remaining = None if deadline is None else max(0.0, deadline - self.clock())
            ready = (
                state["phase"] != "RELEASING"
                and remaining != 0
                and (not self.require_process or self.running())
            )
            return ready, remaining

    def poll_once(
        self, on_release: Callable[[], None], *, job_lock_path: Path | None = None
    ) -> bool:
        with acquire_lock(self.lock, wait=True):
            if not self.path.exists():
                return False
            state = self._read()
            if state["phase"] != "RELEASING":
                busy = state["phase"] == "BUSY"
                deadline = state["backstop_deadline_s" if busy else "idle_deadline_s"]
                if deadline is None or self.clock() < deadline:
                    return False
                if not busy and job_lock_path:
                    try:
                        acquire_lock(job_lock_path).close()
                    except OSError:
                        return False
                self._save(state, phase="RELEASING")
        for attempt in range(3):
            try:
                on_release()
                return True
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.2 * 2**attempt)
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-dir", type=Path, required=True)
    parser.add_argument("--lease-id", required=True)
    parser.add_argument("--job-lock", type=Path)
    parser.add_argument("--release-cmd", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    guard = IdleGuard(args.guard_dir, args.lease_id)
    os.environ["ML_ORCH_IDLE_GUARD"] = args.lease_id

    def release() -> None:
        subprocess.run(args.release_cmd, check=True, timeout=30)

    with acquire_lock(guard.root / "process.lock"):
        delay = 0.5
        while True:
            try:
                if guard.poll_once(release, job_lock_path=args.job_lock):
                    return
                delay = 0.5
            except Exception:  # noqa: BLE001 - the watchdog must survive provider errors
                # Keep the release intent alive across transient provider failures.
                delay = min(30.0, delay * 2)
            time.sleep(delay)


if __name__ == "__main__":
    main()
