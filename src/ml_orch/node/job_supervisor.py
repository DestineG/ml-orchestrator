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

def acquire_lock(path: Path, wait: bool = False) -> BinaryIO:
    handle = path.open("a+b")
    try:
        handle.seek(0)
        if sys.platform == "win32":
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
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
                if os.name == "posix":
                    fd = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                return
            except PermissionError:
                if retry == 9:
                    raise
                time.sleep(0.005)
    finally:
        tmp.unlink(missing_ok=True)

def start_ticks(pid: int) -> int | None:
    with suppress(OSError, ValueError, IndexError):
        return int(Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19])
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
    status: dict[str, Any] = {"fence": config["fence"], "supervisor_pid": os.getpid(),
        "workload_pid": None, "workload_pgid": None, "workload_start_time_ticks": None,
        "exit_code": None, "exit_signal": None, "stopped_before_launch": False, "error_signature": None}
    claim = snapshot.with_name("launch_claim.json")
    token = config.get("launch_token")

    def save(state: str) -> None:
        status.update(state=state, updated_at_mono_s=time.monotonic())
        with suppress(OSError):
            atomic_write(snapshot, json.dumps(status, allow_nan=False).encode())

    def refresh() -> bool:
        policy = json.loads(read_state(control))
        if policy.get("launch_token") != token or (token and (
                policy["body"]["fence"] != config["fence"] or
                policy["state"] not in ("STARTING", "RUNNING", "DRAINING"))):
            return True
        for key in ("policy_rev", "authorized_deadline_mono_s", "hard_deadline_mono_s",
                    "kill_deadline_mono_s", "stop_reason"):
            status[key] = policy.get(key)
        return bool(policy["stop_requested"] or time.monotonic() >= status["authorized_deadline_mono_s"])

    def protect() -> None:
        with suppress(OSError):
            Path("/proc/self/oom_score_adj").write_text("500")

    emergency = snapshot.with_name("emergency")
    with acquire_lock(snapshot.with_name("claim.lock"), wait=True):
        if claim.exists() or snapshot.exists():
            return 1
        if refresh() or stop.exists() or (emergency.exists() and read_state(emergency) == b"1"):
            if "policy_rev" not in status:
                return 1
            status.update(stopped_before_launch=True)
            save("STOPPED")
            return 0
        atomic_write(claim, json.dumps({"launch_token": token, "supervisor_pid": os.getpid()}).encode())
    if sys.platform.startswith("linux"):
        with suppress(OSError, AttributeError):
            ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    try:
        with open(config["stdout_path"], "ab") as out, open(config["stderr_path"], "ab") as err:
            proc = subprocess.Popen(
                config["argv"], env=config["env"], cwd=config["cwd"],
                stdin=subprocess.DEVNULL, stdout=out,
                stderr=out if config["stderr_path"] == config["stdout_path"] else err,
                preexec_fn=protect if os.name == "posix" else None,  # noqa: PLW1509 - dedicated single-threaded supervisor
                start_new_session=os.name == "posix",
            )
    except (OSError, ValueError):
        status.update(error_signature="launch_failed")
        save("FAILED")
        return 1
    ticks = start_ticks(proc.pid)
    status.update(workload_pid=proc.pid, workload_pgid=proc.pid if os.name == "posix" else None,
                  workload_start_time_ticks=ticks)

    def terminate() -> None:
        with suppress(ProcessLookupError):
            if sys.platform == "win32":
                proc.kill()
            elif ticks is None or start_ticks(proc.pid) in (None, ticks):
                os.killpg(proc.pid, signal.SIGKILL)

    draining = killed = False
    emergency_deadline = float("inf")
    try:
        save("RUNNING")
        while proc.poll() is None:
            previous = status.copy()
            with suppress(OSError, ValueError, KeyError):
                if emergency.exists() and read_state(emergency) == b"1":
                    draining = True
                    emergency_deadline = min(emergency_deadline, time.monotonic() + config["grace"])
                draining = refresh() or draining
            if draining:
                with suppress(OSError):
                    stop.touch(exist_ok=True)
                reason = "control_disk_full" if emergency_deadline < float("inf") else "authorization_expired"
                status["stop_reason"] = status["stop_reason"] or reason
            state = "DRAINING" if draining else "RUNNING"
            if previous != status or status["state"] != state:
                save(state)
            hard = status["hard_deadline_mono_s"]
            kill = status["kill_deadline_mono_s"]
            deadline = min(emergency_deadline, hard, kill if kill is not None else hard)
            if time.monotonic() >= deadline:
                killed = True
                break
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    finally:
        terminate()
        code = proc.wait()
        if sys.platform != "win32":
            until = time.monotonic() + 0.5
            with suppress(ChildProcessError):
                while time.monotonic() < until:
                    if not os.waitpid(-1, os.WNOHANG)[0]:
                        time.sleep(0.01)
    if code <= 255:
        status["exit_signal" if code < 0 else "exit_code"] = abs(code)
    state = "FAILED" if killed else {0: "SUCCEEDED", 75: "STOPPED"}.get(code, "FAILED")
    if state == "FAILED":
        status["error_signature"] = "drain_timeout_killed" if killed else f"exit_{code}"
    save(state)
    return 0

if __name__ == "__main__":
    sys.exit(supervise(json.loads(Path(sys.argv[1]).read_bytes())))
