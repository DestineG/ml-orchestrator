"""Offline SSH harness. Execute the transmitted Python against real slot files."""

import base64
import builtins
import json
import os
import socket
import subprocess
import sys
import threading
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
FREE = f"0, {MODEL}, 24563, 24564\n"
BOTH = FREE + f"1, {MODEL}, 24562, 24564\n"
BUSY = FREE + f"1, {MODEL}, 8384, 24564\n"


class Remote:
    def __init__(self, root: Path):
        self.root = root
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
        return LabSSHProvider(
            replace(self.host, **changes),
            ssh_runner=self.run,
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
        assert 'IdentityFile "C:/Key Files/lab"' in cfg
        return cfg

    def spawn(self, argv: list[str]) -> Mock:
        cfg = self.config(argv)
        assert argv[3:5] == ["-N", "-L"]
        assert argv[6:] == ["lab-target"]
        proc = Mock()
        proc.port = int(argv[5].split(":")[1])
        assert argv[5] == f"127.0.0.1:{proc.port}:127.0.0.1:8080"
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
        if args[0] == "nvidia-smi":
            assert args[1:3] == [
                "--query-gpu=index,name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ]
            rc, output = self.nvml_rc, self.gpus
        elif args[:3] == ["systemctl", "--user", "stop"]:
            rc = self.stop_rc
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
        modules = {
            "shutil": SimpleNamespace(which=lambda name: self.systemd),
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
        except (RuntimeError, ValueError, subprocess.SubprocessError):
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
    assert lab.commands[-1][-1] == "--id=0"
    cfg = NodeBootstrapConfig(
        ("python3", "a b", "$(touch BAD)"),
        {"X": "$HOME; '", "CUDA_VISIBLE_DEVICES": "1"},
        "/tmp/a b",
    )
    provider.bootstrap(lease.lease_id, cfg)
    cmd = lab.commands[-1]
    unit = "ml-orch-" + lease.lease_id.split(":")[1] + ".service"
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
    assert len(lab.tunnels) == 4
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
    provider = lab.provider(memory_max_bytes=2**30)
    lease = provider.acquire("cpu", CPU)
    with pytest.raises(HardwareIncompatibleError):
        provider.bootstrap(lease.lease_id, NodeBootstrapConfig(("true",)))


@pytest.mark.skipif(sys.platform != "linux", reason="real Linux process group")
def test_detached_fallback(lab: Remote) -> None:
    lab.systemd = False
    provider = lab.provider()
    lease = provider.acquire("cpu", CPU)
    try:
        provider.bootstrap(lease.lease_id, NodeBootstrapConfig(("sleep", "15")))
        assert lab.commands[-1][:2] == ["setsid", "-f"]
        assert provider.list() == [lease]
        pid = json.loads(next(lab.root.glob("*.json")).read_text())["pid"]
        if sys.platform == "linux":
            assert os.getpgid(pid) == pid
    finally:
        provider.release(lease.lease_id)
    assert provider.list() == []


@pytest.mark.parametrize(
    "field", ["hostname", "user", "identity_file", "fallback_hostname"]
)
def test_reject_config_injection(lab: Remote, field: str) -> None:
    with pytest.raises(ValueError):
        lab.provider(**{field: "lab\nRemoteForward 7890 localhost:7897"})
