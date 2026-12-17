"""User-owned GPU reservations and loopback tunnels on shared Ubuntu hosts."""

from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_orch.contracts.compute import (
    AllocationCapabilities,
    BillingSnapshot,
    ComputeCapabilities,
    GPUInfo,
    HardwareRequirement,
    LeaseDescriptor,
    LeaseInspection,
    NodeBootstrapConfig,
)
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


@dataclass(frozen=True)
class LabHostConfig:
    name: str
    hostname: str
    user: str
    port: int = 22
    identity_file: str | None = None
    fallback_hostname: str | None = None
    fallback_port: int | None = None
    slot_dir: str = "$HOME/.ml_orch/slots"
    allowed_gpu_ids: tuple[str, ...] | None = None
    memory_max_bytes: int | None = None
    free_vram_min_ratio: float = 0.85

    def __post_init__(self) -> None:
        for value in (self.name, self.user, self.hostname, self.fallback_hostname):
            if value is not None and not re.fullmatch(r"[a-zA-Z0-9_.:-]+", value):
                raise ValueError("invalid SSH target")
        for port in (self.port, self.fallback_port):
            if port is not None and (type(port) is not int or not 1 <= port <= 65535):
                raise ValueError("invalid SSH port")
        if self.identity_file is not None and re.search(
            r'["\x00-\x1f]', self.identity_file
        ):
            raise ValueError("invalid identity path")
        if not 0 < self.free_vram_min_ratio <= 1:
            raise ValueError("invalid VRAM ratio")
        if self.memory_max_bytes is not None and self.memory_max_bytes <= 0:
            raise ValueError("invalid MemoryMax")


_LIMIT = 8
_CAPS = ComputeCapabilities(
    provider_name="lab_ssh",
    resource_ownership=ResourceOwnership.SHARED_RESERVED,
    preemptible=False,
    max_session_s=None,
    billing_unit=BillingUnit.NONE,
    supports_self_release=False,
    supports_native_deadline=False,
    supports_port_forward=True,
    max_concurrent_tunnels_per_lease=_LIMIT,
    supports_cgroup_v2_isolation=True,
    supports_cgroup_v2_metrics=True,
    supports_subreaper=True,
    supports_negative_oom_adj=False,
    allocation=AllocationCapabilities(
        supports_idempotent_allocate=True,
        supports_lookup_by_request_id=True,
        supports_resource_tags=True,
        supports_authoritative_absence=True,
    ),
)

# Send source on stdin. Only the constant "python3 -" crosses the SSH shell.
# One exclusive file reserves the entire GPU set, so partial leases cannot occur.
_REMOTE = r'''
import base64, csv, fcntl, json, os, signal, shutil, subprocess, tempfile, time, uuid
from pathlib import Path

root = Path(os.path.expandvars(q["dir"])).expanduser().resolve()
root.mkdir(mode=0o700, parents=True, exist_ok=True)
host = q["host"]

def probe(ids=()):
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total",
           "--format=csv,noheader,nounits"]
    if ids:
        cmd.append("--id=" + ",".join(ids))
    try:
        rows = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        devices = {}
        for index, model, free, total in csv.reader(rows.stdout.splitlines(), skipinitialspace=True):
            free, total = int(free) << 20, int(total) << 20
            if not index.isdigit() or not model or not 0 <= free <= total or not total:
                return {}
            devices[index] = (model, free, total)
        return devices
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError):
        return {}

def save(path, slot):
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as out:
        json.dump(slot, out)
    os.replace(out.name, path)

def allocate(slots):
    hw = q["hw"]
    for slot in slots:
        if slot["request_id"] == q["request"]:
            return slot
    limit = q["memory"]
    if ((hw["min_ram_bytes"] and min(limit or float("inf"),
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) < hw["min_ram_bytes"])
        or (hw["min_disk_bytes"] and shutil.disk_usage(root).free < hw["min_disk_bytes"])
        or (hw["min_shm_bytes"] and shutil.disk_usage("/dev/shm").free < hw["min_shm_bytes"])):
        return {"hardware": "insufficient host capacity"}
    ids = []
    if hw["gpu_count"]:
        devices = probe()
        if not devices:
            return {"hardware": "nvidia-smi unhealthy"}
        taken = {i for slot in slots for i in slot["gpu_ids"]}
        for i, (model, free, total) in devices.items():
            if i in taken or (q["allowed"] is not None and i not in q["allowed"]):
                continue
            if (hw["gpu_model"] or "").casefold() not in model.casefold():
                continue
            if free >= max(hw["min_gpu_memory_bytes"], total * q["ratio"]) and total-free <= 1 << 30:
                ids.append(i)
        if len(ids) < hw["gpu_count"]:
            return {"hardware": "insufficient available GPUs"}
    key = uuid.uuid4().hex
    slot = dict(lease_id=host + ":" + key, request_id=q["request"],
                gpu_ids=ids[:hw["gpu_count"]], unit_name=None, host=host,
                created_at_s=time.time(), isolation_required=hw["requires_cgroup_v2_isolation"])
    with (root / (key + ".json")).open("x") as out:
        json.dump(slot, out)
    return slot

# Keep environment secrets out of process listings and systemd unit metadata.
# Only the encoded path of a private, one-use file crosses the command line.
launcher = """
import base64, json, os, sys
payload = os.fsdecode(base64.b64decode(sys.argv[1]))
with open(payload) as src:
    cfg = json.load(src)
os.unlink(payload)
if cfg["working_dir"]:
    os.chdir(cfg["working_dir"])
os.environ.update(cfg["env"])
os.execvp(cfg["command"][0], cfg["command"])
"""

def bootstrap(path, slot, lock):
    if slot.get("pending"):
        raise RuntimeError("previous launch outcome unknown")
    if slot["unit_name"] or slot.get("pid"):
        return True
    cfg = q["config"]
    cfg["env"].pop("ML_ORCH_SLOT", None)
    cfg["env"].update(CUDA_VISIBLE_DEVICES=",".join(slot["gpu_ids"]),
                      ML_ORCH_ISOLATION_MODE="CGROUP_V2")
    unit = "ml-orch-" + path.stem + ".service"
    opts = ["systemd-run", "--user", "--unit=" + unit, "--collect", "--property=Type=exec"]
    if q["memory"]:
        opts.append("--property=MemoryMax=" + str(q["memory"]))
    systemd = shutil.which("systemd-run") and shutil.which("systemctl") and subprocess.run(
        ["systemctl", "--user", "show-environment"], capture_output=True, timeout=5).returncode == 0
    if not systemd and (slot["isolation_required"] or q["memory"]):
        return {"hardware": "required cgroup isolation unavailable"}
    config_path = path.with_suffix(".launch")
    with os.fdopen(os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump(cfg, out)
    payload = base64.b64encode(os.fsencode(config_path)).decode()
    if systemd:
        slot["unit_name"] = unit
        slot["pending"] = True
        save(path, slot)  # persist ownership even if SSH drops during launch
        subprocess.run(opts + ["--", "python3", "-c", launcher, payload],
                       capture_output=True, check=True, timeout=cfg["startup_timeout_s"])
        slot.pop("pending")
        save(path, slot)
        return True
    # The detached child inherits the flock until its PID is durable. A release
    # arriving immediately after setsid exits must see this update before acting.
    detached = """
import json, os, sys, tempfile
path, fd = sys.argv[2:]
os.set_inheritable(int(fd), False)
with open(path) as src:
    slot = json.load(src)
slot["pid"] = os.getpid()
with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path), delete=False) as out:
    json.dump(slot, out)
os.replace(out.name, path)
"""
    subprocess.run(["setsid", "-f", "python3", "-c", detached + launcher, payload,
                    str(path), str(lock.fileno())], pass_fds=(lock.fileno(),),
                   env=dict(os.environ, ML_ORCH_SLOT=slot["lease_id"]),
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True, timeout=cfg["startup_timeout_s"])
    return True

def stop(path, slot):
    unit = slot["unit_name"]
    if unit:
        if unit != "ml-orch-" + path.stem + ".service":
            raise ValueError("invalid unit")
        result = subprocess.run(["systemctl", "--user", "stop", unit],
                                capture_output=True, timeout=100)
        if result.returncode:
            state = subprocess.run(["systemctl", "--user", "show", unit,
                                    "-p", "LoadState", "--value"], capture_output=True, timeout=5)
            if state.stdout.strip() != b"not-found":
                raise RuntimeError("unit stop failed")
    elif slot.get("pid"):
        pid = slot["pid"]
        if type(pid) is not int or pid <= 1:
            raise ValueError("invalid process group")
        marker = ("ML_ORCH_SLOT=" + slot["lease_id"]).encode()
        # A leader can exit before its children. Verify a live group member
        # still carries the lease token before signalling a possibly reused ID.
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                member = int(proc.name)
                if os.getpgid(member) == pid and os.getsid(member) == pid:
                    if marker in (proc / "environ").read_bytes().split(b"\0"):
                        os.killpg(pid, signal.SIGKILL)
                        break
            except ProcessLookupError:
                continue
            except FileNotFoundError:
                continue
        else:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("cannot verify process group ownership")
    path.with_suffix(".launch").unlink(missing_ok=True)
    path.unlink()
    return True

def main(lock):
    fcntl.flock(lock, fcntl.LOCK_EX)
    slots = {}
    for path in root.iterdir():
        if path.suffix != ".json":
            continue
        slot = json.loads(path.read_text())
        if slot["host"] != host:
            continue
        if uuid.UUID(hex=path.stem).hex != path.stem or slot["lease_id"] != host + ":" + path.stem:
            raise ValueError("invalid reservation")
        slots[path] = slot
    op = q["op"]
    if op == "list":
        return list(slots.values())
    if op == "acquire":
        return allocate(slots.values())
    for path, slot in slots.items():
        if slot["lease_id"] != q["lease"]:
            continue
        if op == "bootstrap":
            return bootstrap(path, slot, lock)
        if op == "release":
            return stop(path, slot)
        if op == "inspect":
            ids = slot["gpu_ids"]
            devices = probe(ids) if ids else {}
            if any(i not in devices for i in ids):
                return {"hardware": "nvidia-smi unhealthy"}
            return [[i, *devices[i][:2]] for i in ids]
        return True
    return None

with (root / ".mutex").open("a") as lock:
    print(json.dumps(main(lock)))
'''


def _run(
    argv: list[str], source: str, timeout: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, check=False, input=source, text=True, capture_output=True, timeout=timeout
    )


def _spawn(argv: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _terminate(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _wait_for_bind(proc: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + 12
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise ConnectionError("SSH forward unavailable")


def _descriptor(slot: dict[str, Any]) -> LeaseDescriptor:
    return LeaseDescriptor(
        slot["lease_id"],
        slot["request_id"],
        _CAPS.provider_name,
        _CAPS.resource_ownership,
        tuple(slot["gpu_ids"]),
    )


class LabSSHProvider:
    def __init__(
        self,
        host: LabHostConfig,
        *,
        ssh_runner: Callable[
            [list[str], str, int], subprocess.CompletedProcess[str]
        ] = _run,
        tunnel_spawner: Callable[[list[str]], subprocess.Popen[bytes]] = _spawn,
        wait_for_bind: Callable[[subprocess.Popen[bytes], int], None] = _wait_for_bind,
    ) -> None:
        self.host = host
        self.account_id = f"{host.user}@{host.hostname}:{host.port}"
        self._run = ssh_runner
        self._spawn = tunnel_spawner
        self._wait = wait_for_bind
        self._lock = threading.RLock()
        self._tunnels: dict[str, list[subprocess.Popen[bytes]]] = {}

    def capabilities(self) -> ComputeCapabilities:
        return _CAPS

    def _targets(self) -> Iterator[tuple[str, int]]:
        yield self.host.hostname, self.host.port
        if self.host.fallback_hostname:
            yield self.host.fallback_hostname, self.host.fallback_port or self.host.port

    @contextmanager
    def _ssh(self, address: str, port: int) -> Iterator[list[str]]:
        lines = [
            "Host lab-target",
            f"HostName {address}",
            f"Port {port}",
            f"User {self.host.user}",
            "ExitOnForwardFailure yes",
            "BatchMode yes",
            "ConnectTimeout 8",
        ]
        if self.host.identity_file:
            identity = self.host.identity_file.replace("\\", "/")
            lines.extend([f'IdentityFile "{identity}"', "IdentitiesOnly yes"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "config")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            yield ["ssh", "-F", str(path)]

    def _rpc(self, op: str, *, timeout: int = 120, **kwargs: object) -> Any:
        q = dict(
            op=op,
            host=self.host.name,
            dir=self.host.slot_dir,
            allowed=self.host.allowed_gpu_ids,
            ratio=self.host.free_vram_min_ratio,
            memory=self.host.memory_max_bytes,
            **kwargs,
        )
        data = base64.b64encode(json.dumps(q).encode()).decode()
        source = (
            f'import base64,json\nq=json.loads(base64.b64decode("{data}"))\n' + _REMOTE
        )
        error = (
            AllocationAmbiguousError
            if op in ("list", "acquire")
            else TargetUnavailableError
        )
        for target in self._targets():
            with self._ssh(*target) as ssh:
                try:
                    result = self._run(
                        [*ssh, "lab-target", "python3", "-"], source, timeout
                    )
                except (OSError, subprocess.TimeoutExpired):
                    continue
            if result.returncode == 255:
                continue
            if result.returncode:
                raise error(f"remote {op} failed (exit {result.returncode})")
            try:
                value = json.loads(result.stdout)
            except ValueError as exc:
                raise error("invalid SSH response") from exc
            if isinstance(value, dict) and "hardware" in value:
                raise HardwareIncompatibleError(value["hardware"])
            return value
        raise error(f"SSH unavailable for {self.account_id}")

    def acquire(self, request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        return _descriptor(
            self._rpc("acquire", request=request_id, hw=hw_req.to_dict())
        )

    def list(self) -> list[LeaseDescriptor]:
        return [_descriptor(slot) for slot in self._rpc("list")]

    def reconcile(self, request_id: str) -> LeaseDescriptor | None:
        return next((s for s in self.list() if s.request_id == request_id), None)

    def inspect(self, lease_id: str) -> LeaseInspection:
        try:
            devices = self._rpc("inspect", lease=lease_id)
        except HardwareIncompatibleError as exc:
            return LeaseInspection(
                lease_id,
                ProviderInstanceState.UNHEALTHY,
                time.time(),
                error_signature=str(exc),
            )
        if devices is None:
            return LeaseInspection(lease_id, ProviderInstanceState.ABSENT, time.time())
        return LeaseInspection(
            lease_id,
            ProviderInstanceState.RUNNING,
            time.time(),
            tuple(GPUInfo(i, model, free, True) for i, model, free in devices),
        )

    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        if not self._rpc(
            "bootstrap",
            lease=lease_id,
            config=config.to_dict(),
            timeout=config.startup_timeout_s + 20,
        ):
            raise TargetUnavailableError("lease absent")

    def estimate_rate_per_hour(self, hw_req: HardwareRequirement) -> float:
        return 0.0

    def get_billing(self) -> BillingSnapshot:
        return BillingSnapshot(
            BillingUnit.NONE, None, 0.0, time.time(), len(self.list())
        )

    def connect(self, lease_id: str, remote_port: int, *, force: bool = False) -> str:
        if type(remote_port) is not int or not 1 <= remote_port <= 65535:
            raise ValueError("invalid remote port")
        with self._lock:
            if force:
                self.disconnect(lease_id)
            tunnels = self._tunnels.setdefault(lease_id, [])
            tunnels[:] = [p for p in tunnels if p.poll() is None]
            if len(tunnels) >= _LIMIT:
                raise RuntimeError("429: lease tunnel limit reached")
            if not self._rpc("exists", lease=lease_id):
                raise TargetUnavailableError("lease absent")
            for target in self._targets():
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                forward = f"127.0.0.1:{port}:127.0.0.1:{remote_port}"
                with self._ssh(*target) as ssh:
                    try:
                        proc = self._spawn([*ssh, "-N", "-L", forward, "lab-target"])
                        try:
                            self._wait(proc, port)
                        except BaseException:
                            _terminate(proc)
                            raise
                    except (OSError, subprocess.TimeoutExpired):
                        continue
                    # OpenSSH has read its config by the time it starts listening.
                    tunnels.append(proc)
                    return f"http://127.0.0.1:{port}"
            raise TargetUnavailableError("SSH tunnel failed")

    def disconnect(self, lease_id: str) -> None:
        with self._lock:
            for proc in self._tunnels.pop(lease_id, []):
                _terminate(proc)

    def release(self, lease_id: str) -> bool:
        with self._lock:
            self.disconnect(lease_id)
            self._rpc("release", lease=lease_id)
            return True
