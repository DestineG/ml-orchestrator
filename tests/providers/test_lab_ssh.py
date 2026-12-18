"""Offline SSH harness. Execute the transmitted Python against real slot files."""

import base64
import builtins
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ml_orch.contracts.compute import HardwareRequirement, NodeBootstrapConfig
from ml_orch.contracts.enums import (
    BillingUnit,
    ProviderInstanceState,
    ResourceOwnership,
)
from ml_orch.contracts.errors import (
    AllocationAmbiguousError,
    HardwareIncompatibleError,
    TargetUnavailableError,
)
from ml_orch.providers.compute.lab_ssh import (
    LabHostConfig,
    LabSSHProvider,
    _wait_for_bind,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contract.compute_contract import run_compute_provider_contract

sys.path.pop(0)

GPU = HardwareRequirement()
CPU = HardwareRequirement(gpu_count=0)
MODEL = "NVIDIA GeForce RTX 4090"
FREE = f"0, GPU-a, {MODEL}, 24563, 24564\n"
BOTH = FREE + f"1, GPU-b, {MODEL}, 24562, 24564\n"
BUSY = FREE + f"1, GPU-b, {MODEL}, 8384, 24564\n"


def _local_safe_mid() -> str:
    import re

    try:
        mid = Path("/etc/machine-id").read_text().strip()
    except OSError:
        mid = ""
    mid = mid or socket.gethostname()
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", mid) or "host"


class Remote:
    def __init__(self, root: Path):
        self.base_root = root
        self.root = root / _local_safe_mid()
        self.apps = ""
        self.states = "loaded\nactive\n"
        self.launch_rc = 0
        self.host = LabHostConfig(
            "545server4",
            "172.27.87.34",
            "sixfunny",
            identity_file="C:\\Key Files\\lab",
            slot_dir=str(root),
        )
        self.gpus = BOTH
        self.nvml_rc = 0
        self.systemd = True
        self.stop_rc = 0
        self.fail_direct = False
        self.lose_reply = False
        self.configs: list[str] = []
        self.paths: list[Path] = []
        self.commands: list[list[str]] = []
        self.tunnels: list[Mock] = []
        self.mutex = threading.Lock()

    def provider(self, **changes: Any) -> LabSSHProvider:
        unsafe = changes.pop("unsafe", False)
        return LabSSHProvider(
            replace(self.host, **changes),
            ssh_runner=self.run,
            allow_unsafe_setsid_fallback=unsafe,
            tunnel_spawner=self.spawn,
            wait_for_bind=self.wait,
        )

    def config(self, argv: list[str]) -> str:
        assert argv[:2] == ["ssh", "-F"]
        path = Path(argv[2])
        self.paths.append(path)
        cfg = path.read_text(encoding="utf-8")
        self.configs.append(cfg)
        assert "RemoteForward" not in cfg and "ClearAllForwardings" not in cfg
        assert "ExitOnForwardFailure yes" in cfg
        assert "ServerAliveInterval 15" in cfg
        assert "ServerAliveCountMax 3" in cfg
        assert 'IdentityFile "C:/Key Files/lab"' in cfg
        return cfg

    def spawn(self, argv: list[str]) -> Mock:
        cfg = self.config(argv)
        assert argv[3:5] == ["-N", "-L"]
        assert argv[6:] == ["lab-target"]
        proc = Mock()
        proc.port = int(argv[5].split(":")[1])
        proc.remote_port = int(argv[5].split(":")[3])
        assert argv[5] == f"127.0.0.1:{proc.port}:127.0.0.1:{proc.remote_port}"
        proc.poll.return_value = None
        proc.failed = self.fail_direct and self.host.hostname in cfg
        self.tunnels.append(proc)
        return proc

    def wait(self, proc: Any, port: int) -> None:
        assert port == proc.port
        if proc.failed:
            raise ConnectionError

    def command(
        self, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        self.commands.append(args)
        rc = 0
        output: str | bytes = b""
        if args == [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid",
            "--format=csv,noheader",
        ]:
            output = self.apps
        elif args[0] == "nvidia-smi":
            assert args[1:3] == [
                "--query-gpu=index,uuid,name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ]
            rc, output = self.nvml_rc, self.gpus
        elif args[0] == "systemd-run":
            rc = self.launch_rc
        elif args[:3] == ["systemctl", "--user", "show"] and kwargs.get("text"):
            assert args[4:] == ["-p", "LoadState,ActiveState", "--value"]
            output = self.states
        elif args[:3] == ["systemctl", "--user", "stop"]:
            rc = self.stop_rc
            if "--no-block" in args and not rc:
                self.states = "not-found\ninactive"
        elif args[0] == "setsid" and sys.platform == "linux":
            return subprocess.run(args, check=kwargs.pop("check"), **kwargs)
        else:
            assert args[0] in ("systemctl", "systemd-run", "setsid")
        result = subprocess.CompletedProcess(args, rc, stdout=output)
        if kwargs.get("check"):
            result.check_returncode()
        return result

    def run(
        self, argv: list[str], source: str, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        cfg = self.config(argv)
        assert argv[3:] == ["lab-target", "python3", "-"]
        assert timeout > 0
        if self.fail_direct and self.host.hostname in cfg:
            return subprocess.CompletedProcess(argv, 255, "")

        def remote_path(value: str) -> Path:
            if value == "/sys/fs/cgroup/cgroup.controllers":
                return Path(__file__)
            return Path(value)

        modules = {
            "pathlib": SimpleNamespace(Path=remote_path),
            "shutil": SimpleNamespace(
                which=lambda name: self.systemd, rmtree=shutil.rmtree
            ),
            "subprocess": SimpleNamespace(
                run=self.command,
                DEVNULL=subprocess.DEVNULL,
                SubprocessError=subprocess.SubprocessError,
            ),
        }
        if sys.platform == "win32":
            modules["fcntl"] = SimpleNamespace(LOCK_EX=2, flock=lambda file, op: None)

        def load(name: str, *args: Any) -> Any:
            if name in modules:
                return modules[name]
            return builtins.__import__(name, *args)

        result: list[str] = []
        namespace = {
            "__builtins__": dict(vars(builtins), __import__=load),
            "print": result.append,
        }
        try:
            # Windows lacks flock. Linux exercises the script's own mutex.
            with self.mutex if sys.platform == "win32" else threading.Lock():
                exec(source, namespace)  # noqa: S102 - local provider source
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return subprocess.CompletedProcess(argv, 1, "")
        if self.lose_reply:
            self.lose_reply = False
            return subprocess.CompletedProcess(argv, 255, "")
        return subprocess.CompletedProcess(argv, 0, result[0])


@pytest.fixture
def lab(tmp_path: Path) -> Remote:
    return Remote(tmp_path)


def test_contract(lab: Remote) -> None:
    run_compute_provider_contract(lab.provider)
    assert all(p.terminate.called for p in lab.tunnels)
    assert not any(p.exists() for p in lab.paths)


def test_capabilities(lab: Remote) -> None:
    provider = lab.provider()
    assert provider.account_id == "sixfunny@172.27.87.34:22"
    caps = provider.capabilities()
    assert caps.provider_name == "lab_ssh"
    assert caps.resource_ownership is ResourceOwnership.SHARED_RESERVED
    assert caps.billing_unit is BillingUnit.NONE
    assert not (
        caps.preemptible or caps.supports_self_release or caps.supports_native_deadline
    )
    assert caps.max_session_s is None and not caps.supports_negative_oom_adj
    assert caps.supports_cgroup_v2_isolation and caps.supports_cgroup_v2_metrics
    assert caps.supports_port_forward and caps.max_concurrent_tunnels_per_lease == 8
    assert caps.supports_subreaper and all(caps.allocation.to_dict().values())


def test_busy_gpu_and_scoped_release(lab: Remote) -> None:
    lab.gpus = BUSY
    provider = lab.provider(memory_max_bytes=2**30)
    other = provider.acquire("cpu", CPU)
    lease = provider.acquire("train", HardwareRequirement(gpu_model="RTX 4090"))
    assert lease.gpu_ids == ("0",)
    with pytest.raises(HardwareIncompatibleError):
        provider.acquire("other", GPU)
    assert provider.get_billing().active_assignments == 2
    (gpu,) = provider.inspect(lease.lease_id).gpu_info
    assert gpu.device_id == "0" and gpu.model == MODEL and gpu.healthy
    assert gpu.free_memory_bytes == 24563 << 20
    assert lab.commands[-2][-1] == "--id=0"
    cfg = NodeBootstrapConfig(
        ("python3", "a b", "$(touch BAD)"),
        {"X": "$HOME; '", "CUDA_VISIBLE_DEVICES": "1"},
        "/tmp/a b",
    )
    provider.bootstrap(lease.lease_id, cfg)
    cmd = lab.commands[-1]
    unit = "ml-orch-" + lease.lease_id.rsplit(":", 1)[1] + ".service"
    assert cmd[:4] == ["systemd-run", "--user", "--unit=" + unit, "--collect"]
    assert "--property=MemoryMax=1073741824" in cmd
    assert "$(touch BAD)" not in " ".join(cmd)
    payload = Path(os.fsdecode(base64.b64decode(cmd[-1])))
    if sys.platform == "linux":
        assert payload.stat().st_mode & 0o077 == 0
    with (
        patch.dict(os.environ),
        patch("os.execvp") as execute,
        patch("os.chdir") as chdir,
        patch.object(sys, "argv", ["-c", cmd[-1]]),
    ):
        exec(cmd[-2], {})  # noqa: S102 - local launcher source
        execute.assert_called_once_with("python3", list(cfg.command))
        chdir.assert_called_once_with("/tmp/a b")
        assert os.environ["X"] == "$HOME; '"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert os.environ["ML_ORCH_GPU_IDS"] == "0"
        assert os.environ["ML_ORCH_ISOLATION_MODE"] == "CGROUP_V2"
    assert not payload.exists()
    assert provider.release(lease.lease_id)
    assert lab.commands[-1] == ["systemctl", "--user", "stop", unit]
    assert provider.list() == [other]
    assert provider.reconcile("train") is None


def test_nvml_failure_missing_gpu_and_cpu(lab: Remote) -> None:
    provider = lab.provider(name="545server2", hostname="172.27.30.245")
    lease = provider.acquire("first", GPU)
    lab.nvml_rc = 18
    with pytest.raises(HardwareIncompatibleError, match="nvidia-smi unhealthy"):
        provider.acquire("second", GPU)
    assert provider.inspect(lease.lease_id).state is ProviderInstanceState.UNHEALTHY
    assert provider.acquire("first", GPU) == lease
    cpu = provider.acquire("cpu", CPU)
    assert not cpu.gpu_ids
    assert provider.inspect(cpu.lease_id).state is ProviderInstanceState.RUNNING
    provider.bootstrap(cpu.lease_id, NodeBootstrapConfig(("true",)))
    payload = Path(os.fsdecode(base64.b64decode(lab.commands[-1][-1])))
    assert json.loads(payload.read_text())["env"]["CUDA_VISIBLE_DEVICES"] == ""
    provider.release(cpu.lease_id)
    assert not payload.exists()
    lab.nvml_rc = 0
    lab.gpus = BOTH[len(FREE) :]
    assert provider.inspect(lease.lease_id).state is ProviderInstanceState.UNHEALTHY


def test_atomic_selection(lab: Remote) -> None:
    provider = lab.provider(allowed_gpu_ids=("1",))
    for req in [
        HardwareRequirement(gpu_count=2),
        HardwareRequirement(gpu_model="A100"),
        HardwareRequirement(min_gpu_memory_bytes=24563 << 20),
    ]:
        with pytest.raises(HardwareIncompatibleError):
            provider.acquire("bad", req)
    assert provider.list() == []
    with ThreadPoolExecutor(4) as pool:
        leases = list(
            pool.map(
                lambda _: lab.provider(allowed_gpu_ids=("1",)).acquire("same", GPU),
                range(8),
            )
        )
    assert leases == [leases[0]] * 8
    assert leases[0].gpu_ids == ("1",)
    assert provider.list() == [leases[0]]
    provider.release(leases[0].lease_id)
    assert lab.provider().acquire(
        "multi", HardwareRequirement(gpu_count=2)
    ).gpu_ids == ("0", "1")


def test_fallback_force_cleanup(lab: Remote) -> None:
    lab.fail_direct = True
    provider = lab.provider(fallback_hostname="106.15.239.166", fallback_port=2204)
    key = provider.acquire("r", CPU).lease_id
    assert "HostName 172.27.87.34\nPort 22" in lab.configs[0]
    assert "HostName 106.15.239.166\nPort 2204" in lab.configs[1]
    assert provider.connect(key, 8080) == f"http://127.0.0.1:{lab.tunnels[-1].port}"
    provider.connect(key, 8080, force=True)
    # Preferred reachable fallback target is reused directly without wasted primary binds.
    assert len(lab.tunnels) == 2
    assert all(t.terminate.called for t in lab.tunnels[:-1])
    assert not lab.tunnels[-1].terminate.called
    provider.release(key)
    lab.tunnels[-1].terminate.assert_called_once()
    assert not any(p.exists() for p in lab.paths)


def test_bind_probe() -> None:
    proc = Mock()
    proc.poll.return_value = None
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        _wait_for_bind(proc, port)
        proc.poll.return_value = 255
        with pytest.raises(ConnectionError):
            _wait_for_bind(proc, port)


def test_unknown_is_not_absent(lab: Remote) -> None:
    provider = lab.provider()
    lab.lose_reply = True
    with pytest.raises(AllocationAmbiguousError):
        provider.acquire("lost", GPU)
    assert provider.reconcile("lost") == provider.acquire("lost", GPU)
    lab.fail_direct = True
    with pytest.raises(AllocationAmbiguousError):
        provider.reconcile("lost")
    lab.fail_direct = False
    next(lab.root.glob("*.json")).write_text("{")
    with pytest.raises(AllocationAmbiguousError):
        provider.reconcile("lost")


def test_stop_failure_retains_lock(lab: Remote) -> None:
    provider = lab.provider()
    cfg = NodeBootstrapConfig(("true",))
    with pytest.raises(TargetUnavailableError):
        provider.bootstrap("missing", cfg)
    lease = provider.acquire("test", CPU)
    provider.bootstrap(lease.lease_id, cfg)
    lab.stop_rc = 1
    with pytest.raises(TargetUnavailableError):
        provider.release(lease.lease_id)
    assert provider.list() == [lease]


def test_no_silent_memory_limit_loss(lab: Remote) -> None:
    lab.systemd = False
    provider = lab.provider(unsafe=True, memory_max_bytes=2**30)
    lease = provider.acquire("cpu", CPU)
    with pytest.raises(HardwareIncompatibleError):
        provider.bootstrap(lease.lease_id, NodeBootstrapConfig(("true",)))


@pytest.mark.skipif(sys.platform != "linux", reason="real Linux process group")
def test_detached_fallback(lab: Remote) -> None:
    lab.systemd = False
    provider = lab.provider(unsafe=True)
    lease = provider.acquire("cpu", CPU)
    path = next(lab.root.glob("*.json"))
    path.with_suffix(".launch").write_text("stale")
    ready = lab.root / "ready"
    script = lab.root / "parent.py"
    script.write_text("""
import os, subprocess, sys
clean_env = {k: v for k, v in os.environ.items() if k != "ML_ORCH_SLOT"}
child = subprocess.Popen(["sleep", "30"], start_new_session=True, env=clean_env)
with open(sys.argv[1], "w") as out:
    print(child.pid, os.environ["ML_ORCH_ISOLATION_MODE"], file=out)
child.wait()
""")
    try:
        provider.bootstrap(
            lease.lease_id,
            NodeBootstrapConfig(
                ("python3", str(script), str(ready)),
                {"ML_ORCH_ISOLATION_MODE": "CGROUP_V2", "ML_ORCH_SLOT": "wrong"},
            ),
        )
        assert lab.commands[-1][:2] == ["setsid", "-f"]
        assert provider.list() == [lease]
        for _ in range(200):
            if ready.exists() and ready.read_text().strip():
                break
            time.sleep(0.01)
        child, mode = ready.read_text().split()
        slot = json.loads(path.read_text())
        assert slot["isolation_mode"] == mode == "SUBREAPER_PGID"
        assert 18080 <= slot["runtime_port"] <= 18999
        assert Path(slot["managed_state_dir"]) == lab.root / "state" / path.stem
        if sys.platform == "linux":
            assert os.getpgid(slot["pid"]) == slot["pid"]
            assert os.getpgid(int(child)) == int(child)
    finally:
        provider.release(lease.lease_id)
    for pid in (slot["pid"], child):
        for _ in range(200):
            try:
                if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
                    break
            except FileNotFoundError:
                break
            time.sleep(0.01)
        else:
            pytest.fail(f"process {pid} survived release")
    assert provider.list() == []


@pytest.mark.parametrize(
    "field", ["hostname", "user", "identity_file", "fallback_hostname"]
)
def test_reject_config_injection(lab: Remote, field: str) -> None:
    with pytest.raises(ValueError):
        lab.provider(**{field: "lab\nRemoteForward 7890 localhost:7897"})


def test_connect_and_inspect_failure_modes(lab: Remote) -> None:
    provider = lab.provider()
    assert provider.inspect("missing").state is ProviderInstanceState.ABSENT
    with pytest.raises(ConnectionError, match="lease absent"):
        provider.connect("missing", 8080)
    key = provider.acquire("cpu", CPU).lease_id
    with (
        patch.object(provider, "_wait", side_effect=ConnectionError),
        pytest.raises(ConnectionError, match="SSH tunnel failed"),
    ):
        provider.connect(key, 8080)
    lab.tunnels[-1].terminate.assert_called_once()
    lab.fail_direct = True
    assert provider.inspect(key).state is ProviderInstanceState.UNKNOWN
    with pytest.raises(ConnectionError, match="SSH unavailable"):
        provider.connect(key, 8080)


def test_compute_apps_and_vram_ratio(lab: Remote) -> None:
    lab.apps = "GPU-a\n"
    lab.gpus = FREE + f"1, GPU-b, {MODEL}, 20000, 24564\n"
    with pytest.raises(HardwareIncompatibleError):
        lab.provider().acquire("busy", GPU)
    provider = lab.provider(free_vram_min_ratio=0.8)
    lease = provider.acquire("ok", GPU)
    assert lease.gpu_ids == ("1",)
    lab.apps += "GPU-b\n"
    assert provider.inspect(lease.lease_id).state is ProviderInstanceState.RUNNING


def test_systemd_required_by_default(lab: Remote) -> None:
    lab.systemd = False
    provider = lab.provider()
    key = provider.acquire("cpu", CPU).lease_id
    with pytest.raises(
        HardwareIncompatibleError, match="systemd --user cgroup isolation unavailable"
    ):
        provider.bootstrap(key, NodeBootstrapConfig(("true",)))
    assert not list(lab.root.glob("*.launch"))
    assert not (lab.root / "state").exists()
    assert not lab.commands


def test_reused_pid_is_not_signalled(lab: Remote) -> None:
    provider = lab.provider(unsafe=True)
    key = provider.acquire("cpu", CPU).lease_id
    path = next(lab.root.glob("*.json"))
    path.write_text(json.dumps(dict(json.loads(path.read_text()), pid=123)))
    with (
        patch.object(Path, "glob", return_value=[Path("/proc/123"), Path("/proc/456")]),
        patch.object(
            Path, "read_bytes", side_effect=[PermissionError, b"ML_ORCH_SLOT=other\0"]
        ),
        patch("os.killpg", create=True) as group,
        patch("os.kill") as kill,
    ):
        assert provider.release(key)
        group.assert_not_called()
        kill.assert_not_called()
    assert not path.exists()


def test_signal_permission_error_preserves_slot_and_descendants_killed(
    lab: Remote,
) -> None:
    provider = lab.provider(unsafe=True)
    key = provider.acquire("cpu", CPU).lease_id
    path = next(lab.root.glob("*.json"))
    path.write_text(json.dumps(dict(json.loads(path.read_text()), pid=123)))
    # Simulate seed 123 (tagged) -> child 124 (stripped env) where signalling fails
    stat_by_pid = {
        "123": "123 (python3) S 1 123 123",
        "124": "124 (worker) S 123 124 124",
    }
    orig_read_text = Path.read_text

    def _read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "stat" and self.parent.name in stat_by_pid:
            return stat_by_pid[self.parent.name]
        return orig_read_text(self, *args, **kwargs)

    with (
        patch.object(Path, "glob", return_value=[Path("/proc/123"), Path("/proc/124")]),
        patch.object(Path, "read_text", _read_text),
        patch.object(
            Path,
            "read_bytes",
            side_effect=[f"ML_ORCH_SLOT={key}\0".encode(), b"PATH=/usr/bin\0"],
        ),
        patch("signal.SIGKILL", 9, create=True),
        patch("os.getpgid", create=True, side_effect=[124, 123]),
        patch("os.killpg", create=True, side_effect=[PermissionError]),
        pytest.raises(TargetUnavailableError),
    ):
        provider.release(key)
    assert path.exists()

    # Now succeed: both stripped-env child 124 and tagged seed 123 are killed leaves-first
    with (
        patch.object(Path, "glob", return_value=[Path("/proc/123"), Path("/proc/124")]),
        patch.object(Path, "read_text", _read_text),
        patch.object(
            Path,
            "read_bytes",
            side_effect=[f"ML_ORCH_SLOT={key}\0".encode(), b"PATH=/usr/bin\0"],
        ),
        patch("signal.SIGKILL", 9, create=True),
        patch("os.getpgid", create=True, side_effect=[124, 123]),
        patch("os.killpg", create=True) as group,
        patch("os.kill") as kill,
    ):
        assert provider.release(key)
        assert [call.args[0] for call in group.call_args_list] == [124, 123]
        assert [call.args[0] for call in kill.call_args_list] == [124, 123]
    assert not path.exists()


def test_atomic_save_failure(lab: Remote) -> None:
    provider = lab.provider()
    with (
        patch("os.fsync", side_effect=OSError("disk full")),
        pytest.raises(AllocationAmbiguousError),
    ):
        provider.acquire("retry", CPU)
    assert list(lab.root.iterdir()) == [lab.root / ".mutex"]
    with patch("os.replace", wraps=os.replace) as swap:
        lease = provider.acquire("retry", CPU)
        swap.assert_called_once()
    assert provider.list() == [lease]


def test_host_aliases_share_machine_locks_and_reject_namespace_drift(
    lab: Remote, tmp_path: Path
) -> None:
    a, b = lab.provider(), lab.provider(name="second")
    first = a.acquire("req-a", GPU)
    second = b.acquire("req-b", GPU)
    # Two aliases pointing at the same physical machine share GPU locks (no double allocation)
    assert first.gpu_ids == ("0",) and second.gpu_ids == ("1",)
    assert {lease.lease_id for lease in a.list()} == {first.lease_id, second.lease_id}
    if sys.platform == "linux":
        assert lab.root.stat().st_mode & 0o777 == 0o700

    # Changing slot_dir (or connecting to an alternate empty machine) MUST NOT report ABSENT
    alt = lab.provider(slot_dir=str(tmp_path / "other_slots"))
    assert alt.inspect(first.lease_id).state is ProviderInstanceState.UNKNOWN
    with pytest.raises(AllocationAmbiguousError):
        alt.list()
    with pytest.raises(TargetUnavailableError):
        alt.release(first.lease_id)

    # Corrupting persisted machine_id blocks listing, inspect, and release
    path = next(
        p
        for p in lab.root.glob("*.json")
        if json.loads(p.read_text())["lease_id"] == first.lease_id
    )
    slot = json.loads(path.read_text())
    orig_mid = slot["machine_id"]
    slot["machine_id"] = "foreign"
    path.write_text(json.dumps(slot))
    with pytest.raises(AllocationAmbiguousError):
        a.list()
    assert a.inspect(first.lease_id).state is ProviderInstanceState.UNKNOWN
    with pytest.raises(TargetUnavailableError):
        a.release(first.lease_id)
    slot["machine_id"] = orig_mid
    path.write_text(json.dumps(slot))
    # Conflicting namespace pin on a live provider fails closed
    assert (
        a.inspect("545server4:deadbeefcafe:" + "0" * 32).state
        is ProviderInstanceState.UNKNOWN
    )
    with pytest.raises(TargetUnavailableError):
        a.release("545server4:deadbeefcafe:" + "0" * 32)
    assert a.release(first.lease_id) and b.release(second.lease_id)


@pytest.mark.parametrize(
    "states",
    [
        "active\nloaded",
        "loaded\nactivating",
        "not-found\ninactive",
        "loaded\ninactive",
        "loaded\nfailed",
    ],
)
@pytest.mark.parametrize("operation", ["inspect", "bootstrap", "release"])
def test_pending_recovery(lab: Remote, states: str, operation: str) -> None:
    provider = lab.provider()
    key = provider.acquire("pending", CPU).lease_id
    cfg = NodeBootstrapConfig(("true",))
    lab.launch_rc = 1
    with pytest.raises(TargetUnavailableError):
        provider.bootstrap(key, cfg)
    path = next(lab.root.glob("*.json"))
    assert not path.with_suffix(".launch").exists()
    assert json.loads(path.read_text())["pending"]
    lab.states = states
    lab.launch_rc = 0
    lab.commands.clear()
    running = bool({"active", "activating"}.intersection(states.splitlines()))
    if operation == "release":
        assert provider.release(key)
        assert not path.exists() and not path.with_suffix(".launch").exists()
        assert any(cmd[2] == "stop" for cmd in lab.commands) == running
        return
    if operation == "inspect":
        assert provider.inspect(key).state is ProviderInstanceState.RUNNING
        slot = json.loads(path.read_text())
        assert not slot.get("pending") and bool(slot["unit_name"]) == running
    provider.bootstrap(key, cfg)
    assert not json.loads(path.read_text()).get("pending")
    assert sum(cmd[0] == "systemd-run" for cmd in lab.commands) == int(not running)


@pytest.mark.parametrize(
    "field,value",
    [
        ("identity_file", "%h"),
        ("identity_file", "key\x7f"),
        ("slot_dir", ""),
        ("slot_dir", "  "),
        ("name", ".."),
        ("name", "gpu:1"),
    ],
)
def test_invalid_paths(lab: Remote, field: str, value: str) -> None:
    with pytest.raises(ValueError):
        lab.provider(**{field: value})


@pytest.mark.parametrize("alias", [False, True])
def test_concurrent_runtime_isolation(lab: Remote, alias: bool) -> None:
    first = lab.provider()
    providers = [first, lab.provider(name="alias") if alias else first]

    def launch(i: int) -> str:
        provider = providers[i]
        key = provider.acquire(str(i), GPU).lease_id
        provider.bootstrap(key, NodeBootstrapConfig(("true",)))
        return key

    with ThreadPoolExecutor(2) as pool:
        keys = list(pool.map(launch, range(2)))
    ports, dirs, gpus = set(), set(), set()
    for provider, key in zip(providers, keys):
        stem = key.rsplit(":", 1)[1]
        env = json.loads((lab.root / f"{stem}.launch").read_text())["env"]
        gpus.add(env["CUDA_VISIBLE_DEVICES"])
        port = int(env["ML_ORCH_PORT"])
        lo, hi = provider.host.runtime_port_range
        assert lo <= port <= hi
        ports.add(port)
        directory = Path(env["ML_ORCH_STATE_DIR"])
        assert directory == lab.root / "state" / stem and directory.is_dir()
        if sys.platform == "linux":
            assert directory.stat().st_mode & 0o777 == 0o700
        (directory / "data").touch()
        dirs.add(directory)
        provider.connect(key, 8080)
        assert lab.tunnels[-1].remote_port == port
        provider.connect(key, 6006)
        assert lab.tunnels[-1].remote_port == 6006
        restarted = lab.provider()
        restarted.connect(key, 8080)
        assert lab.tunnels[-1].remote_port == port
        restarted.disconnect(key)
    assert gpus == {"0", "1"}
    assert len(ports) == len(dirs) == 2
    for provider, key in zip(providers, keys):
        provider.release(key)
    assert not any(directory.exists() for directory in dirs)


def test_runtime_port_probe_and_exhaustion(lab: Remote) -> None:
    cfg = NodeBootstrapConfig(("true",))
    key = lab.provider().acquire("probe", CPU).lease_id
    path = next(lab.root.glob("*.json"))
    with socket.socket() as listener:
        # Bind the first candidate in a block outside the default range.
        offset = int(path.stem[:8], 16) % 16
        for lo in range(19000, 20000, 16):
            busy = lo + offset
            try:
                listener.bind(("127.0.0.1", busy))
                break
            except OSError:
                continue
        else:
            pytest.fail("could not bind a candidate port")
        with pytest.raises(TargetUnavailableError):
            lab.provider(runtime_port_range=(busy, busy)).bootstrap(key, cfg)
        assert not (lab.root / "state").exists()
        provider = lab.provider(runtime_port_range=(lo, lo + 15))
        provider.bootstrap(key, cfg)
        chosen = json.loads(path.read_text())["runtime_port"]
        assert lo <= chosen <= lo + 15 and chosen != busy
        other = lab.provider(runtime_port_range=(chosen, chosen))
        other_key = other.acquire("second", CPU).lease_id
        with pytest.raises(TargetUnavailableError):
            other.bootstrap(other_key, cfg)
        provider.release(key)
        other.bootstrap(other_key, cfg)
        other.release(other_key)


@pytest.mark.parametrize("style", ["env", "separate", "equals"])
def test_explicit_runtime_settings(lab: Remote, style: str) -> None:
    provider = lab.provider()
    key = provider.acquire("explicit", CPU).lease_id
    directory = lab.root / "state" / "user"
    directory.mkdir(parents=True)
    command: tuple[str, ...] = ("true",)
    env = {}
    if style == "env":
        env = {"ML_ORCH_PORT": "9010", "ML_ORCH_STATE_DIR": str(directory)}
    elif style == "separate":
        command += ("--port", "9010", "--state-dir", str(directory))
    else:
        command += ("--port=9010", f"--state-dir={directory}")
    provider.bootstrap(key, NodeBootstrapConfig(command, env))
    path = next(lab.root.glob("*.json"))
    cfg = json.loads(path.with_suffix(".launch").read_text())
    assert cfg["command"] == list(command)
    for name in ("ML_ORCH_PORT", "ML_ORCH_STATE_DIR"):
        assert cfg["env"].get(name) == env.get(name)
    slot = json.loads(path.read_text())
    assert slot["runtime_port"] is None and slot["managed_state_dir"] is None
    provider.connect(key, 8080)
    assert lab.tunnels[-1].remote_port == 8080
    provider.release(key)
    assert directory.is_dir()


@pytest.mark.parametrize("occupied", [False, True])
def test_pending_retry_probes_saved_port(lab: Remote, occupied: bool) -> None:
    provider = lab.provider(default_runtime_port=9090)
    key = provider.acquire("pending", CPU).lease_id
    cfg = NodeBootstrapConfig(("true",))
    lab.launch_rc = 1
    with pytest.raises(TargetUnavailableError):
        provider.bootstrap(key, cfg)
    path = next(lab.root.glob("*.json"))
    previous = json.loads(path.read_text())["runtime_port"]
    lab.states = "not-found\ninactive"
    lab.launch_rc = 0
    with socket.socket() as listener:
        if occupied:
            listener.bind(("127.0.0.1", previous))
        provider.bootstrap(key, cfg)
    chosen = json.loads(path.read_text())["runtime_port"]
    assert (chosen != previous) == occupied
    provider.connect(key, 9090)
    assert lab.tunnels[-1].remote_port == chosen
    provider.release(key)


@pytest.mark.skipif(sys.platform == "linux", reason="covered by real setsid test")
def test_detached_child_rewrites_saved_slot(lab: Remote) -> None:
    lab.systemd = False
    provider = lab.provider(unsafe=True)
    key = provider.acquire("fallback", CPU).lease_id
    provider.bootstrap(key, NodeBootstrapConfig(("true",)))
    args = lab.commands[-1]
    assert args[:4] == ["setsid", "-f", "python3", "-c"]
    path = Path(args[6])
    before = json.loads(path.read_text())
    with (
        patch.object(sys, "argv", ["-c", *args[5:]]),
        patch("os.set_inheritable"),
        patch("os.execvp"),
        patch.dict(os.environ),
    ):
        exec(args[4], {})  # noqa: S102 - local detached launcher
        assert before["runtime_port"] == int(os.environ["ML_ORCH_PORT"])
        assert before["managed_state_dir"] == os.environ["ML_ORCH_STATE_DIR"]
        assert before["isolation_mode"] == "SUBREAPER_PGID"
    assert json.loads(path.read_text()) == dict(before, pid=os.getpid())
    provider.release(key)


@pytest.mark.parametrize("port", [True, 8080.0, "8080", 0, 65536, None])
def test_invalid_default_runtime_port(lab: Remote, port: object) -> None:
    with pytest.raises(ValueError):
        lab.provider(default_runtime_port=port)


@pytest.mark.parametrize(
    "ports",
    [
        None,
        [1024, 1025],
        (),
        (1024,),
        (1024, 1025, 1026),
        (1023, 1024),
        (1025, 1024),
        (1024, 65536),
        (1024.0, 1025),
        (1024, 1025.0),
        (True, 1025),
    ],
)
def test_invalid_runtime_port_range(lab: Remote, ports: object) -> None:
    with pytest.raises(ValueError):
        lab.provider(runtime_port_range=ports)


def test_recycle_managed_slot(lab: Remote) -> None:
    provider = lab.provider()
    key = provider.acquire("warm", GPU).lease_id
    cfg = NodeBootstrapConfig(("true",))
    provider.bootstrap(key, cfg)
    slot = next(lab.root.glob("*.json"))
    old = json.loads(slot.read_text())
    state = Path(old["managed_state_dir"])
    (state / "stale").touch()
    cache = Path(
        json.loads(slot.with_suffix(".launch").read_text())["env"]["ML_ORCH_CACHE_DIR"]
    )
    (cache / "preserved").touch()
    provider.connect(key, 8080)
    cfg = replace(
        cfg, env={"ML_ORCH_LEASE_EPOCH": "1", "ML_ORCH_HANDOFF_TOKEN": "test"}
    )
    provider.recycle(key, cfg)
    provider.recycle(key, cfg)
    assert lab.tunnels[-1].terminate.called
    current = json.loads(slot.read_text())
    for name in ("unit_name", "runtime_port", "managed_state_dir", "gpu_ids"):
        assert current[name] == old[name]
    assert (cache / "preserved").exists() and not (state / "stale").exists()
    assert sum(cmd[0] == "systemd-run" for cmd in lab.commands) == 2
    lab.apps = "GPU-a"
    with (
        patch("time.monotonic", side_effect=[0, 0, 0, 0, 0, 6]),
        pytest.raises(HardwareIncompatibleError),
    ):
        provider.recycle(key, NodeBootstrapConfig(("true",)))
    assert provider.release(key)


def test_recycle_rejects_unmanaged(lab: Remote) -> None:
    from ml_orch.contracts.errors import UnsupportedCapabilityError

    provider = lab.provider()
    key = provider.acquire("unmanaged", CPU).lease_id
    cfg = NodeBootstrapConfig(("true", "--port=1234"))
    provider.bootstrap(key, cfg)
    with pytest.raises(UnsupportedCapabilityError):
        provider.recycle(key, cfg)
    assert provider.release(key)


def test_recycle_collected_cgroup(lab: Remote, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = lab.provider()
    key = provider.acquire("collect", CPU).lease_id
    provider.bootstrap(key, NodeBootstrapConfig(("true",)))
    command = lab.command
    read = Path.read_text
    vanished = []

    def show(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if "ControlGroup" in args:
            return subprocess.CompletedProcess(args, 0, ("/user/" + args[3]).encode())
        return command(args, **kwargs)

    def collected(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name == "cgroup.events":
            vanished.append(path)
            raise FileNotFoundError()
        return read(path, *args, **kwargs)

    monkeypatch.setattr(lab, "command", show)
    monkeypatch.setattr(Path, "read_text", collected)
    provider.recycle(
        key,
        NodeBootstrapConfig(
            ("true",), {"ML_ORCH_LEASE_EPOCH": "1", "ML_ORCH_HANDOFF_TOKEN": "next"}
        ),
    )
    assert len(vanished) == 1


def test_probe_stage_reuse_and_reject_corruption(lab: Remote) -> None:
    from ml_orch.bootstrap.pyz import get_runtime_bundle

    bundle = get_runtime_bundle()
    requests = []

    def record(
        argv: list[str], source: str, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        encoded = source.split('base64.b64decode("', 1)[1].split('"', 1)[0]
        requests.append(json.loads(base64.b64decode(encoded)))
        return lab.run(argv, source, timeout)

    provider = LabSSHProvider(lab.host, ssh_runner=record)
    key = provider.acquire("stage", CPU).lease_id
    directory = lab.root / "runtime"
    directory.mkdir()
    for i in range(4):
        old = directory / f"ml_orch-{i:016x}.pyz"
        old.touch()
        os.utime(old, (100 + i, 100 + i))
    cfg = NodeBootstrapConfig(
        ("python3", "-m", "ml_orch.node.runtime_service"), {"PYTHONPATH": "existing"}
    )
    provider.bootstrap(key, cfg)
    assert [q["op"] for q in requests[-3:]] == [
        "check_bundle",
        "stage_bundle",
        "bootstrap",
    ]
    assert base64.b64decode("".join(requests[-2]["chunks"])) == bundle.data
    target = directory / f"ml_orch-{bundle.sha256[:16]}.pyz"
    assert target.read_bytes() == bundle.data
    assert set(directory.iterdir()) == {
        target,
        directory / "ml_orch-0000000000000002.pyz",
        directory / "ml_orch-0000000000000003.pyz",
    }
    assert not target.stat().st_mode & 0o222
    if os.name == "posix":
        assert directory.stat().st_mode & 0o777 == 0o700
        assert target.stat().st_mode & 0o777 == 0o400
    launch = json.loads(next(lab.root.glob("*.launch")).read_text())
    assert launch["env"]["PYTHONPATH"] == str(target) + os.pathsep + "existing"
    assert launch["env"]["ML_ORCH_RUNTIME_BUNDLE_SHA256"] == bundle.sha256
    opts = lab.provider().runtime_client_options(key)
    assert opts["auth_token"] == launch["env"]["ML_ORCH_RUNTIME_TOKEN"]
    assert opts["expected_bundle_sha256"] == bundle.sha256
    assert "sys.path.insert(0," in launch["command"][2]
    assert opts["auth_token"] not in str(lab.commands)
    requests.clear()
    provider.recycle(key, cfg)
    assert [q["op"] for q in requests] == ["check_bundle", "recycle"]
    assert all("chunks" not in q for q in requests)
    assert (
        lab.provider().runtime_client_options(key)["auth_token"] != opts["auth_token"]
    )
    target.chmod(0o600)
    target.write_bytes(b"tampered")
    with pytest.raises(TargetUnavailableError):
        provider.recycle(key, cfg)
    assert requests[-1]["op"] == "check_bundle"
    target.write_bytes(bundle.data)
    os.link(target, directory / "alias")
    with pytest.raises(TargetUnavailableError):
        provider.bootstrap(key, cfg)


def test_bundle_symlink(lab: Remote) -> None:
    from ml_orch.bootstrap.pyz import get_runtime_bundle

    bundle = get_runtime_bundle()
    provider = LabSSHProvider(lab.host, ssh_runner=lab.run, bootstrap_mode="always")
    key = provider.acquire("link", CPU).lease_id
    directory = lab.root / "runtime"
    directory.mkdir()
    (directory / "other").write_bytes(bundle.data)
    try:
        (directory / f"ml_orch-{bundle.sha256[:16]}.pyz").symlink_to(
            directory / "other"
        )
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(TargetUnavailableError):
        provider.bootstrap(key, NodeBootstrapConfig(("true",)))


def test_bootstrap_replaces_stale_slot(lab):
    provider = lab.provider()
    key = provider.acquire("stale", CPU).lease_id
    provider.bootstrap(key, NodeBootstrapConfig(("true",)))
    old = provider.runtime_client_options(key)
    assert not old["expected_bundle_sha256"]
    provider.bootstrap(
        key, NodeBootstrapConfig(("python3", "-m", "ml_orch.node.runtime_service"))
    )
    opts = provider.runtime_client_options(key)
    assert opts["auth_token"] != old["auth_token"] and opts["expected_bundle_sha256"]
