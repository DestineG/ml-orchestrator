"""Independent watchdog. Run with python -m ml_orch.node.job_supervisor config.json."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, BinaryIO

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl
    import signal


def acquire_lock(path: Path) -> BinaryIO:
    handle = path.open("a+b")
    try:
        handle.seek(0)
        if sys.platform == "win32":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


def read_state(path: Path) -> bytes:
    # Windows can deny opens briefly while the other process replaces the file.
    if sys.platform == "win32":
        for _ in range(9):
            try:
                return path.read_bytes()
            except PermissionError:
                time.sleep(0.005)
    return path.read_bytes()


def atomic_write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        for retry in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if retry == 9:
                    raise
                time.sleep(0.005)
    finally:
        tmp.unlink(missing_ok=True)


def start_ticks(pid: int) -> int | None:
    with suppress(OSError, ValueError, IndexError):
        return int(
            Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19]
        )
    return None


def supervise(config: dict[str, Any]) -> int:
    try:
        lock = acquire_lock(Path(config["lock_path"]))
    except OSError:
        return 1
    with lock:
        return _run(config)


def _run(config: dict[str, Any]) -> int:
    control = Path(config["control_path"])
    snapshot = Path(config["state_path"])
    stop = Path(config["env"]["JOB_STOP_FILE"])
    status: dict[str, Any] = {
        "fence": config["fence"],
        "supervisor_pid": os.getpid(),
        "workload_pid": None,
        "workload_pgid": None,
        "workload_start_time_ticks": None,
        "exit_code": None,
        "exit_signal": None,
        "stopped_before_launch": False,
        "error_signature": None,
    }

    def save(state: str) -> None:
        status.update(state=state, updated_at_mono_s=time.monotonic())
        atomic_write(snapshot, json.dumps(status, allow_nan=False).encode())

    def refresh() -> bool:
        policy = json.loads(read_state(control))
        for key in (
            "policy_rev",
            "authorized_deadline_mono_s",
            "hard_deadline_mono_s",
            "kill_deadline_mono_s",
            "stop_reason",
        ):
            status[key] = policy.get(key)
        return bool(
            policy["stop_requested"]
            or time.monotonic() >= status["authorized_deadline_mono_s"]
        )

    if refresh() or stop.exists():
        status.update(stopped_before_launch=True)
        save("STOPPED")
        return 0
    if sys.platform.startswith("linux"):
        with suppress(OSError, AttributeError):
            ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    try:
        with (
            open(config["stdout_path"], "ab") as out,
            open(config["stderr_path"], "ab") as err,
        ):
            proc = subprocess.Popen(
                config["argv"],
                env=config["env"],
                cwd=config["cwd"],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out if config["stderr_path"] == config["stdout_path"] else err,
                start_new_session=os.name == "posix",
            )
    except (OSError, ValueError):
        status.update(error_signature="launch_failed")
        save("FAILED")
        return 1
    with suppress(OSError):
        Path(f"/proc/{proc.pid}/oom_score_adj").write_text("500")
    status.update(
        workload_pid=proc.pid,
        workload_pgid=proc.pid if os.name == "posix" else None,
        workload_start_time_ticks=start_ticks(proc.pid),
    )
    draining = killed = False
    save("RUNNING")
    while proc.poll() is None:
        previous = status.copy()
        draining = refresh() or draining
        if draining:
            stop.touch(exist_ok=True)
            status["stop_reason"] = status["stop_reason"] or "authorization_expired"
        state = "DRAINING" if draining else "RUNNING"
        if previous != status or status["state"] != state:
            save(state)
        hard = status["hard_deadline_mono_s"]
        kill = status["kill_deadline_mono_s"]
        deadline = min(hard, kill) if kill is not None else hard
        if time.monotonic() >= deadline:
            with suppress(ProcessLookupError):
                if sys.platform == "win32":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
                killed = True
            break
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    code = proc.wait()
    if code < 0:
        status["exit_signal"] = -code
    elif code <= 255:
        status["exit_code"] = code
    state = "FAILED" if killed else {0: "SUCCEEDED", 75: "STOPPED"}.get(code, "FAILED")
    if state == "FAILED":
        status["error_signature"] = "drain_timeout_killed" if killed else f"exit_{code}"
    save(state)
    return 0


if __name__ == "__main__":
    sys.exit(supervise(json.loads(Path(sys.argv[1]).read_bytes())))
