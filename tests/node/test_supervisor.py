from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ml_orch.contracts.runtime_api import SupervisorStateSnapshot
from ml_orch.node import job_supervisor


def test_size_and_dependencies() -> None:
    source = Path(job_supervisor.__file__).read_text()
    assert len(source.splitlines()) < 200
    assert "storage" not in source.lower()


@pytest.mark.parametrize(
    "mode", ["early", "timeout", "clean", "graceful", "failed", "signal", "authorized"]
)
def test_watchdog(tmp_path: Path, mode: str) -> None:
    if mode == "signal" and os.name != "posix":
        pytest.skip("POSIX signal")
    control = tmp_path / "control"
    snap = tmp_path / "state"
    config = tmp_path / "config"
    stop = tmp_path / "stop"
    now = time.monotonic()
    policy: dict[str, object] = {
        "policy_rev": 0,
        "authorized_deadline_mono_s": now + (0.8 if mode == "authorized" else 10),
        "hard_deadline_mono_s": now + 12,
        "stop_requested": mode == "early",
        "stop_reason": None,
        "kill_deadline_mono_s": None,
    }
    control.write_text(json.dumps(policy))
    scripts = {
        "clean": "pass",
        "early": "open('launched','w').close()",
        "graceful": "raise SystemExit(75)",
        "failed": "raise SystemExit(78)",
        "signal": "import os,signal; os.kill(os.getpid(),signal.SIGTERM)",
        "authorized": "import time,os\nwhile not os.path.exists('stop'): time.sleep(.01)\nraise SystemExit(75)",
    }
    config.write_text(
        json.dumps(
            {
                "fence": {"lease_id": "l", "attempt_id": "a", "generation": 1},
                "cwd": str(tmp_path),
                "env": {"JOB_STOP_FILE": str(stop)},
                "argv": [
                    sys.executable,
                    "-c",
                    scripts.get(mode, "import time; time.sleep(30)"),
                ],
                "state_path": str(snap),
                "control_path": str(control),
                "lock_path": str(tmp_path / "lock"),
                "stdout_path": str(tmp_path / "stdout"),
                "stderr_path": str(tmp_path / "stderr"),
            }
        )
    )
    cmd = [sys.executable, "-m", "ml_orch.node.job_supervisor", str(config)]
    with subprocess.Popen(cmd) as supervisor:
        if mode == "timeout":
            end = time.monotonic() + 5
            while not snap.exists():
                assert time.monotonic() < end
                time.sleep(0.01)
            running = SupervisorStateSnapshot.from_json(snap.read_bytes())
            if sys.platform == "linux":
                assert running.workload_start_time_ticks
                assert running.workload_pgid == running.workload_pid
            assert subprocess.run(cmd, timeout=3, check=False).returncode != 0
            policy.update(
                policy_rev=1,
                stop_requested=True,
                stop_reason="stop",
                kill_deadline_mono_s=time.monotonic() + 0.25,
            )
            job_supervisor.atomic_write(control, json.dumps(policy).encode())
        assert supervisor.wait(timeout=6) == 0
    state = SupervisorStateSnapshot.from_json(snap.read_bytes())
    if mode == "timeout":
        assert (
            state.error_signature == "drain_timeout_killed"
            and stop.exists()
            and state.policy_rev == 1
        )
        if os.name == "posix":
            assert state.exit_signal == 9
    elif mode == "early":
        assert state.stopped_before_launch and state.workload_pid is None
        assert not (tmp_path / "launched").exists()
    elif mode == "signal":
        assert state.exit_signal == 15 and state.exit_code is None
    else:
        assert (
            state.exit_code
            == {"clean": 0, "failed": 78, "graceful": 75, "authorized": 75}[mode]
        )


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups")
@pytest.mark.parametrize("broken", [False, True])
def test_descendants_and_io_failure(tmp_path: Path, broken: bool) -> None:
    control = tmp_path / "control"
    snap = tmp_path / "state"
    stop = tmp_path / "stop"
    now = time.monotonic()
    control.write_text(
        json.dumps(
            {
                "policy_rev": 0,
                "authorized_deadline_mono_s": now + 0.7,
                "hard_deadline_mono_s": now + 1.2,
                "stop_requested": False,
                "stop_reason": None,
                "kill_deadline_mono_s": None,
            }
        )
    )
    script = """
import os,sys,time
from pathlib import Path
pid=os.fork()
if not pid:
    time.sleep(20)
    sys.exit(0)
Path("child").write_text(str(pid))
Path("score").write_text(Path(f"/proc/{pid}/oom_score_adj").read_text())
""" + ("time.sleep(20)" if broken else "")
    config = {
        "fence": {"lease_id": "l", "attempt_id": "a", "generation": 1},
        "cwd": str(tmp_path),
        "env": {"JOB_STOP_FILE": str(stop)},
        "argv": [sys.executable, "-c", script],
        "state_path": str(snap),
        "control_path": str(control),
        "lock_path": str(tmp_path / "lock"),
        "stdout_path": str(tmp_path / "out"),
        "stderr_path": str(tmp_path / "err"),
    }
    runner = """
from ml_orch.node import job_supervisor as j
import json,sys,errno
config=json.loads(sys.argv[1])
if sys.argv[2]=="True":
    original=j.atomic_write
    def write(path,data):
        if str(path)==config["state_path"]:
            raise OSError(errno.ENOSPC,"full")
        original(path,data)
    j.atomic_write=write
    j.Path.touch=lambda *a,**kw: (_ for _ in ()).throw(OSError(errno.ENOSPC,"full"))
sys.exit(j.supervise(config))
"""
    subprocess.run(
        [sys.executable, "-c", runner, json.dumps(config), str(broken)],
        check=True,
        timeout=5,
    )
    assert int((tmp_path / "score").read_text()) == 500
    assert not Path("/proc", (tmp_path / "child").read_text()).exists()
    if broken:
        assert time.monotonic() >= now + 1.2 and not snap.exists()
    else:
        assert SupervisorStateSnapshot.from_json(snap.read_bytes()).exit_code == 0


def test_stale_launch_fence(tmp_path: Path) -> None:
    control = tmp_path / "control"
    control.write_text(
        json.dumps(
            {
                "launch_token": "current",
                "body": {"fence": {"generation": 2}},
                "state": "STARTING",
            }
        )
    )
    config = {
        "launch_token": "current",
        "fence": {"generation": 1},
        "lock_path": str(tmp_path / "lock"),
        "control_path": str(control),
        "state_path": str(tmp_path / "state"),
        "env": {"JOB_STOP_FILE": str(tmp_path / "stop")},
    }
    assert job_supervisor.supervise(config) == 1
    config["launch_token"] = "stale"
    assert job_supervisor.supervise(config) == 1
    assert not (tmp_path / "launch_claim.json").exists()
