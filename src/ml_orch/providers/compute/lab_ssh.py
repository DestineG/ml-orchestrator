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

from ml_orch.bootstrap.pyz import (
    REMOTE_CACHE,
    BootstrapMode,
    RuntimeBundle,
    bundle_chunks,
    launch_bundle,
)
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
    UnsupportedCapabilityError,
)
from ml_orch.ops.redact import SecretRedactor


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
    default_runtime_port: int = 8080
    runtime_port_range: tuple[int, int] = (18080, 18999)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.name):
            raise ValueError("invalid SSH target")
        for value in (self.user, self.hostname, self.fallback_hostname):
            if value is not None and not re.fullmatch(r"[a-zA-Z0-9_.:-]+", value):
                raise ValueError("invalid SSH target")
        if self.name in (".", "..") or not self.slot_dir.strip():
            raise ValueError("invalid slot directory")
        for port in (self.port, self.fallback_port):
            if port is not None and (type(port) is not int or not 1 <= port <= 65535):
                raise ValueError("invalid SSH port")
        if self.identity_file is not None and re.search(
            r'["%\x00-\x1f\x7f]', self.identity_file
        ):
            raise ValueError("invalid identity path")
        if not 0 < self.free_vram_min_ratio <= 1:
            raise ValueError("invalid VRAM ratio")
        if self.memory_max_bytes is not None and self.memory_max_bytes <= 0:
            raise ValueError("invalid MemoryMax")
        if (
            type(self.default_runtime_port) is not int
            or not 1 <= self.default_runtime_port <= 65535
        ):
            raise ValueError("invalid default runtime port")
        if (
            not isinstance(self.runtime_port_range, tuple)
            or len(self.runtime_port_range) != 2
        ):
            raise ValueError("invalid runtime port range")
        lo, hi = self.runtime_port_range
        if type(lo) is not int or type(hi) is not int or not 1024 <= lo <= hi <= 65535:
            raise ValueError("invalid runtime port range")


_LIMIT = 8
_CAPS = ComputeCapabilities(
    provider_name="lab_ssh",
    resource_ownership=ResourceOwnership.SHARED_RESERVED,
    preemptible=False,
    max_session_s=None,
    billing_unit=BillingUnit.NONE,
    supports_self_release=False,
    supports_recycle=True,
    supports_input_cache=True,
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
_REMOTE = (
    REMOTE_CACHE
    + r'''
import secrets, base64, csv, fcntl, hashlib, json, os, re, signal, shutil, socket, subprocess, tempfile, time, uuid
from pathlib import Path

host = q["host"]
try:
    machine_id = Path("/etc/machine-id").read_text().strip()
except OSError:
    machine_id = ""
machine_id = machine_id or socket.gethostname()
safe_mid = re.sub(r"[^a-zA-Z0-9_.-]+", "_", machine_id) or "host"
root = Path(os.path.expandvars(q["dir"])).expanduser().resolve() / safe_mid
root.mkdir(mode=0o700, parents=True, exist_ok=True)
os.chmod(root, 0o700)
ns = hashlib.sha256((machine_id + "\0" + str(root)).encode()).hexdigest()[:12]

def probe(ids=(), deadline=None):
    def remaining():
        return 10 if deadline is None else max(.01, deadline - time.monotonic())
    cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.total",
           "--format=csv,noheader,nounits"]
    if ids:
        cmd.append("--id=" + ",".join(ids))
    try:
        rows = subprocess.run(cmd, capture_output=True, text=True, timeout=remaining(), check=True)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                               "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=remaining(), check=True)
        busy = {line.strip() for line in apps.stdout.splitlines()}
        devices = {}
        for index, gpu_uuid, model, free, total in csv.reader(rows.stdout.splitlines(), skipinitialspace=True):
            free, total = int(free) << 20, int(total) << 20
            if not index.isdigit() or not gpu_uuid or not model or not 0 <= free <= total or not total:
                return {}
            devices[index] = (model, free, total, gpu_uuid in busy)
        return devices
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError):
        return {}

def save(path, slot):
    out = tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False)
    try:
        with out:
            json.dump(slot, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)

def allocate(slots):
    hw = q["hw"]
    for slot in slots:
        if slot["request_id"] == q["request"]:
            return {k:v for k,v in slot.items() if k not in ("runtime_token","handoff_token")}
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
        # Only allocation excludes busy devices: a lease may run its own CUDA jobs.
        for i, (model, free, total, busy) in devices.items():
            if busy or i in taken or (q["allowed"] is not None and i not in q["allowed"]):
                continue
            if (hw["gpu_model"] or "").casefold() not in model.casefold():
                continue
            if free >= max(hw["min_gpu_memory_bytes"], total * q["ratio"]):
                ids.append(i)
        if len(ids) < hw["gpu_count"]:
            return {"hardware": "insufficient available GPUs"}
    key = uuid.uuid4().hex
    slot = dict(lease_id=host + ":" + ns + ":" + key, request_id=q["request"],
                gpu_ids=ids[:hw["gpu_count"]], unit_name=None, host=host, machine_id=machine_id,
                ns=ns, created_at_s=time.time(), isolation_required=hw["requires_cgroup_v2_isolation"])
    save(root / (key + ".json"), slot)
    return slot

# Keep environment secrets out of process listings and systemd unit metadata.
# Only the encoded path of a private, one-use file crosses the command line.
launcher = """
import base64, json, os, sys
payload = os.fsdecode(base64.b64decode(sys.argv[1]))
import stat
info = os.lstat(payload)
if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or (os.name == "posix" and info.st_mode & 0o077):
    raise ValueError("unsafe launch payload")
with os.fdopen(os.open(payload,os.O_RDONLY | getattr(os,"O_NOFOLLOW",0))) as src:
    if not os.path.samestat(info,os.fstat(src.fileno())):
        raise ValueError("launch payload replaced")
    cfg = json.load(src)
os.unlink(payload)
if cfg["working_dir"]:
    os.chdir(cfg["working_dir"])
if "bundle_path" in cfg:
    import hashlib, stat
    bundle = cfg["bundle_path"]
    info = os.lstat(bundle)
    if sys.version_info < (3, 10) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe runtime")
    with open(bundle, "rb") as src:
        if hashlib.sha256(src.read()).hexdigest() != cfg["env"]["ML_ORCH_RUNTIME_BUNDLE_SHA256"]:
            raise ValueError("runtime mismatch")
os.environ.update(cfg["env"])
os.execvp(cfg["command"][0], cfg["command"])
"""

def recover_pending(path, slot):
    unit = slot["unit_name"]
    if unit != "ml-orch-" + path.stem + ".service":
        raise ValueError("invalid pending unit")
    result = subprocess.run(["systemctl", "--user", "show", unit,
                             "-p", "LoadState,ActiveState", "--value"],
                            capture_output=True, text=True, timeout=5)
    # systemctl may print properties in either order.
    states = set(result.stdout.splitlines())
    if "not-found" in states or states.intersection({"inactive", "failed"}):
        slot["unit_name"] = None
    elif not ("loaded" in states and states.intersection({"active", "activating"})):
        raise RuntimeError("previous launch outcome unknown")
    slot.pop("pending")
    save(path, slot)

def _has_cli_flag(cmd, flag):
    return any(arg == flag or arg.startswith(flag + "=") for arg in cmd[1:])

def runtime_port(path, slot, slots):
    taken = {s.get("runtime_port") for p, s in slots.items() if p != path and s.get("runtime_port")}
    lo, hi = q["port_range"]
    size = hi - lo + 1
    offset = int(path.stem[:8], 16) % size
    previous = slot.get("runtime_port")

    def candidates():
        if type(previous) is int and lo <= previous <= hi:
            yield previous
        for i in range(size):
            port = lo + (offset + i) % size
            if port != previous:
                yield port

    for port in candidates():
        if port in taken:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
            try:
                probe_socket.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError("no free runtime port in configured range")

def bootstrap(path, slot, slots, lock):
    if slot["unit_name"] or slot.get("pid"):
        if slot.get("runtime_token") and slot.get("bundle_sha256") == q.get("sha256"):
            return True
        stop(path,slot,recycling=True)
        slot["unit_name"] = None
        slot.pop("pid",None)
        save(path,slot)
    cfg = q["config"]
    slot["runtime_token"] = cfg["env"]["ML_ORCH_RUNTIME_TOKEN"] = secrets.token_hex(24)
    slot["bundle_sha256"] = q.get("sha256")
    if cfg.get("bundle_path"):
        cfg["command"] = bundle_command(cfg["command"],cfg["bundle_path"])
    slot["bundle_path"] = cfg.get("bundle_path")
    cache = root / "cache" / "inputs"
    if cache.resolve() != cache:
        raise ValueError("unsafe cache")
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(cache, 0o700)
    cfg["env"]["ML_ORCH_CACHE_DIR"] = str(cache)
    cfg["env"].pop("ML_ORCH_SLOT", None)
    ids = ",".join(slot["gpu_ids"])
    cfg["env"].update(CUDA_VISIBLE_DEVICES=ids, ML_ORCH_GPU_IDS=ids)
    unit = "ml-orch-" + path.stem + ".service"
    opts = ["systemd-run", "--user", "--unit=" + unit, "--collect", "--property=Type=exec"]
    if q["memory"]:
        opts.append("--property=MemoryMax=" + str(q["memory"]))
    try:
        systemd = (Path("/sys/fs/cgroup/cgroup.controllers").is_file()
                   and shutil.which("systemd-run") and shutil.which("systemctl")
                   and subprocess.run(["systemctl", "--user", "show-environment"],
                                      capture_output=True, timeout=5).returncode == 0)
    except (OSError, subprocess.SubprocessError):
        systemd = False
    if systemd:
        slot["isolation_mode"] = "CGROUP_V2"
    elif not q["allow_unsafe_setsid_fallback"] or slot["isolation_required"] or q["memory"]:
        return {"hardware": "systemd --user cgroup isolation unavailable"}
    else:
        slot["isolation_mode"] = "SUBREAPER_PGID"
    cfg["env"]["ML_ORCH_ISOLATION_MODE"] = slot["isolation_mode"]
    if not cfg["env"].get("ML_ORCH_PORT") and not _has_cli_flag(cfg["command"], "--port"):
        chosen = slot["runtime_port"] if q["op"] == "recycle" else runtime_port(path, slot, slots)
        cfg["env"]["ML_ORCH_PORT"] = str(chosen)
        slot["runtime_port"] = chosen
    else:
        slot["runtime_port"] = None
    if not cfg["env"].get("ML_ORCH_STATE_DIR") and not _has_cli_flag(cfg["command"], "--state-dir"):
        state_dir = root / "state" / path.stem
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(state_dir, 0o700)
        cfg["env"]["ML_ORCH_STATE_DIR"] = str(state_dir)
        slot["managed_state_dir"] = str(state_dir)
    else:
        slot["managed_state_dir"] = None
    config_path = path.with_suffix(".launch")
    config_path.unlink(missing_ok=True)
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
slot["isolation_mode"] = "SUBREAPER_PGID"
with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path), delete=False) as out:
    json.dump(slot, out)
    out.flush()
    os.fsync(out.fileno())
os.replace(out.name, path)
"""
    save(path, slot)  # The detached child reloads this record before adding its PID.
    subprocess.run(["setsid", "-f", "python3", "-c", detached + launcher, payload,
                    str(path), str(lock.fileno())], pass_fds=(lock.fileno(),),
                   env=dict(os.environ, ML_ORCH_SLOT=slot["lease_id"]),
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True, timeout=cfg["startup_timeout_s"])
    return True

def stop_unit(unit):
    result = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"],
                            capture_output=True, timeout=5)
    group = result.stdout.decode().strip()
    if result.returncode:
        states = subprocess.run(["systemctl", "--user", "show", unit, "-p",
            "LoadState,ActiveState", "--value"], capture_output=True, text=True, timeout=5)
        if "not-found" in states.stdout.splitlines():
            return
        raise RuntimeError("cannot verify cgroup")
    if group and (not group.startswith("/") or Path(group).name != unit or ".." in Path(group).parts):
        raise ValueError("invalid cgroup")
    events = Path("/sys/fs/cgroup") / group.lstrip("/") / "cgroup.events"
    subprocess.run(["systemctl", "--user", "stop", unit, "--no-block"], capture_output=True, timeout=5)
    for delay in (5, 1):
        until = time.monotonic() + delay
        while time.monotonic() < until:
            states = subprocess.run(["systemctl", "--user", "show", unit, "-p",
                "LoadState,ActiveState", "--value"], capture_output=True, text=True, timeout=5)
            if {"inactive","failed","not-found"}.intersection(states.stdout.splitlines()):
                try:
                    if not group or "populated 0" in events.read_text().splitlines():
                        return
                except FileNotFoundError:  # --collect removed the cgroup
                    return
            time.sleep(.1)
        if delay == 5:
            subprocess.run(["systemctl","--user","kill","-s","SIGKILL",unit],capture_output=True, timeout=5)
    raise RuntimeError("unit still active")

def stop(path, slot, recycling=False):
    unit = slot["unit_name"]
    if unit:
        if unit != "ml-orch-" + path.stem + ".service":
            raise ValueError("invalid unit")
        if recycling:
            stop_unit(unit)
            return
        result = subprocess.run(["systemctl", "--user", "stop", unit],
                                capture_output=True, timeout=100)
        if result.returncode:
            state = subprocess.run(["systemctl", "--user", "show", unit,
                                    "-p", "LoadState", "--value"], capture_output=True, timeout=5)
            if state.stdout.strip() != b"not-found":
                raise RuntimeError("unit stop failed")
    elif slot.get("pid"):
        marker = ("ML_ORCH_SLOT=" + slot["lease_id"]).encode()
        # RuntimeService strips ML_ORCH_SLOT from child workload envs and JobSupervisor
        # creates a new session. Snapshot /proc/<pid>/stat PPid edges so descendants of
        # any tagged process are included in the kill set before signalling.
        gone = (ProcessLookupError, FileNotFoundError)
        children = {}
        seeds = set()
        for proc in Path("/proc").glob("[0-9]*"):
            pid = int(proc.name)
            try:
                stat_text = (proc / "stat").read_text()
                ppid = int(stat_text.rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(pid)
            except (OSError, IndexError, ValueError):
                pass
            try:
                if marker in (proc / "environ").read_bytes().split(b"\0"):
                    seeds.add(pid)
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                continue
        kill_order = []
        visited = set()
        def visit(pid):
            if pid in visited:
                return
            visited.add(pid)
            for child in sorted(children.get(pid, ())):
                visit(child)
            kill_order.append(pid)
        for pid in sorted(seeds):
            visit(pid)
        my_pid = os.getpid()
        my_pgrp = getattr(os, "getpgrp", lambda: -1)()
        for pid in kill_order:
            if pid == my_pid:
                continue
            try:
                pgid = os.getpgid(pid)
                if not recycling and pgid != my_pgrp:
                    os.killpg(pgid, signal.SIGKILL)
            except gone:
                pass
            try:
                os.kill(pid, signal.SIGKILL)
            except gone:
                pass
        if recycling:
            until = time.monotonic() + 5
            for pid in kill_order:
                proc = Path("/proc") / str(pid) / "stat"
                while proc.exists():
                    try:
                        if proc.read_text().rsplit(")",1)[1].split()[0] == "Z":
                            break
                    except FileNotFoundError:
                        break
                    if time.monotonic() >= until:
                        raise RuntimeError("slot descendants remain")
                    time.sleep(.05)
    if recycling:
        return
    path.with_suffix(".launch").unlink(missing_ok=True)
    path.unlink()
    managed = slot.get("managed_state_dir")
    if managed and Path(managed) == root / "state" / path.stem:
        if Path(managed).resolve().is_relative_to((root / "state").resolve()):
            shutil.rmtree(managed, ignore_errors=True)
    return True

def recycle(path, slot, slots, lock):
    cfg = q["config"]
    env = cfg["env"]
    state = root / "state" / path.stem
    if (not slot.get("runtime_port") or slot.get("managed_state_dir") != str(state)
        or state.resolve() != state or not state.resolve().is_relative_to(root / "state")
        or env.get("ML_ORCH_PORT") or env.get("ML_ORCH_STATE_DIR")
        or any(_has_cli_flag(cfg["command"], flag) for flag in ("--port","--state-dir"))):
        return {"unsupported":"recycle requires a managed port and state directory"}
    token = env.get("ML_ORCH_HANDOFF_TOKEN")
    epoch = int(env.get("ML_ORCH_LEASE_EPOCH", "0"))
    if token and slot.get("handoff_token") == token and (slot["unit_name"] or slot.get("pid")):
        if not slot.get("runtime_token") or slot.get("bundle_sha256") != q.get("sha256"):
            raise ValueError("runtime mismatch on handoff replay")
        return True
    if token and epoch <= slot.get("epoch", -1) and token != slot.get("handoff_token"):
        raise ValueError("stale handoff")
    stop(path, slot, recycling=True)
    slot["unit_name"] = None
    slot.pop("pid", None)
    save(path, slot)
    ids = slot["gpu_ids"]
    until = time.monotonic() + 5
    while ids:
        devices = probe(ids, until)
        if all(i in devices and not devices[i][3] and devices[i][1] >= devices[i][2]*q["ratio"] for i in ids):
            break
        if time.monotonic() >= until:
            return {"hardware":"assigned GPU missing, busy or low on free VRAM"}
        time.sleep(.2)
    if state.exists():
        if state.resolve() != state:
            raise ValueError("unsafe state directory")
        shutil.rmtree(state)
    slot.update(handoff_token=token, epoch=epoch)
    return bootstrap(path, slot, slots, lock)

def main(lock):
    fcntl.flock(lock, fcntl.LOCK_EX)
    expected_ns = q.get("expected_ns")
    if expected_ns and expected_ns != ns:
        return {"mismatch": "slot namespace or machine mismatch"}
    lease_q = q.get("lease")
    if isinstance(lease_q, str):
        parts = lease_q.rsplit(":", 2)
        if len(parts) == 3 and parts[1] != ns:
            return {"mismatch": "lease machine or slot namespace mismatch"}
    slots = {}
    for path in root.iterdir():
        if path.suffix != ".json":
            continue
        slot = json.loads(path.read_text())
        if slot.get("machine_id") != machine_id:
            raise ValueError("reservation machine mismatch")
        if uuid.UUID(hex=path.stem).hex != path.stem:
            raise ValueError("invalid reservation")
        expected_suffix = ":" + ns + ":" + path.stem
        if not slot.get("lease_id", "").endswith(expected_suffix):
            raise ValueError("invalid reservation")
        slots[path] = slot
    op = q["op"]
    if op == "list":
        return [{k:v for k,v in s.items() if k not in ("runtime_token","handoff_token")} for s in slots.values()]
    if op == "acquire":
        return allocate(slots.values())
    for path, slot in slots.items():
        if slot["lease_id"] != lease_q:
            continue
        if op in ("check_bundle", "stage_bundle"):
            active = {item.get("bundle_path") for item in slots.values()}
            return bool(cached_bundle(root, q["sha256"], q.get("chunks"), active))
        if op in ("bootstrap", "recycle") and q.get("sha256"):
            cfg = q["config"]
            cfg["bundle_path"] = cached_bundle(root, q["sha256"])
            inject_bundle(cfg["env"], cfg["bundle_path"], q["sha256"])
        if slot.get("pending") and op in ("bootstrap", "inspect", "release", "recycle"):
            recover_pending(path, slot)
        if op in ("bootstrap","recycle"):
            try:
                return (recycle if op == "recycle" else bootstrap)(path,slot,slots,lock)
            except Exception:
                path.with_suffix(".launch").unlink(missing_ok=True)
                raise
        if op == "runtime_options":
            return {"auth_token":slot.get("runtime_token"),"expected_bundle_sha256":slot.get("bundle_sha256")}
        if op == "exists":
            return {"exists": True, "runtime_port": slot.get("runtime_port")}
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
)


def _run(
    argv: list[str], source: str, timeout: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        check=False,
        input=source,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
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
        bootstrap_bundle: RuntimeBundle | None = None,
        bootstrap_mode: BootstrapMode = "auto",
        allow_unsafe_setsid_fallback: bool = False,
        ssh_runner: Callable[
            [list[str], str, int], subprocess.CompletedProcess[str]
        ] = _run,
        tunnel_spawner: Callable[[list[str]], subprocess.Popen[bytes]] = _spawn,
        wait_for_bind: Callable[[subprocess.Popen[bytes], int], None] = _wait_for_bind,
    ) -> None:
        self.redactor = SecretRedactor()
        self._bootstrap_bundle = bootstrap_bundle
        self._bootstrap_mode = bootstrap_mode
        self.host = host
        self._allow_unsafe_setsid_fallback = allow_unsafe_setsid_fallback
        self.account_id = f"{host.user}@{host.hostname}:{host.port}"
        self._run = ssh_runner
        self._spawn = tunnel_spawner
        self._wait = wait_for_bind
        self._lock = threading.RLock()
        self._tunnels: dict[str, list[subprocess.Popen[bytes]]] = {}
        self._expected_ns: str | None = None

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
            "ServerAliveInterval 15",
            "ServerAliveCountMax 3",
        ]
        if self.host.identity_file:
            identity = self.host.identity_file.replace("\\", "/")
            lines.extend([f'IdentityFile "{identity}"', "IdentitiesOnly yes"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "config")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            yield ["ssh", "-F", str(path)]

    def _record_ns(self, lease_id: str, error: type[Exception]) -> None:
        parts = lease_id.rsplit(":", 2)
        if len(parts) == 3 and parts[1]:
            with self._lock:
                if self._expected_ns is None:
                    self._expected_ns = parts[1]
                elif self._expected_ns != parts[1]:
                    raise error("conflicting lease namespace pin")

    def _rpc_with_target(
        self, op: str, *, timeout: int = 120, **kwargs: object
    ) -> tuple[Any, tuple[str, int]]:
        error = (
            AllocationAmbiguousError
            if op in ("list", "acquire")
            else TargetUnavailableError
        )
        lease = kwargs.get("lease")
        if isinstance(lease, str):
            self._record_ns(lease, error)
        with self._lock:
            expected_ns = self._expected_ns
        q = dict(
            op=op,
            host=self.host.name,
            dir=self.host.slot_dir,
            allowed=self.host.allowed_gpu_ids,
            ratio=self.host.free_vram_min_ratio,
            memory=self.host.memory_max_bytes,
            port_range=list(self.host.runtime_port_range),
            allow_unsafe_setsid_fallback=self._allow_unsafe_setsid_fallback,
            expected_ns=expected_ns,
            **kwargs,
        )
        data = base64.b64encode(json.dumps(q).encode()).decode()
        source = (
            f'import base64,json\nq=json.loads(base64.b64decode("{data}"))\n' + _REMOTE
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
            if isinstance(value, dict) and "unsupported" in value:
                raise UnsupportedCapabilityError(value["unsupported"])
            if isinstance(value, dict) and "hardware" in value:
                raise HardwareIncompatibleError(value["hardware"])
            if isinstance(value, dict) and "mismatch" in value:
                raise error(value["mismatch"])
            if isinstance(value, dict) and isinstance(value.get("lease_id"), str):
                self._record_ns(value["lease_id"], error)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and isinstance(item.get("lease_id"), str):
                        self._record_ns(item["lease_id"], error)
                        break
            return value, target
        raise error(f"SSH unavailable for {self.account_id}")

    def _rpc(self, op: str, *, timeout: int = 120, **kwargs: object) -> Any:
        return self._rpc_with_target(op, timeout=timeout, **kwargs)[0]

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
        except TargetUnavailableError:
            return LeaseInspection(lease_id, ProviderInstanceState.UNKNOWN, time.time())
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

    def runtime_client_options(self, lease_id: str) -> dict[str, str | None]:
        options = self._rpc("runtime_options", lease=lease_id)
        if not options or not options.get("auth_token"):
            raise TargetUnavailableError("runtime credentials unavailable")
        self.redactor.register(options["auth_token"])
        return {
            "auth_token": options["auth_token"],
            "expected_bundle_sha256": options["expected_bundle_sha256"],
        }

    def _bundle_args(
        self, lease_id: str, config: NodeBootstrapConfig
    ) -> dict[str, str]:
        # Legacy host:uuid leases have no machine namespace to pin a multi-RPC upload.
        if self._bootstrap_mode == "auto" and re.fullmatch(
            r"[^:]+:[0-9a-f]{32}", lease_id
        ):
            return {}
        bundle = launch_bundle(
            self._bootstrap_mode, config.command, self._bootstrap_bundle
        )
        if bundle is None:
            return {}
        hit = self._rpc("check_bundle", lease=lease_id, sha256=bundle.sha256)
        if hit is None or (
            not hit
            and not self._rpc(
                "stage_bundle",
                chunks=bundle_chunks(bundle),
                lease=lease_id,
                sha256=bundle.sha256,
            )
        ):
            raise TargetUnavailableError("runtime staging failed")
        return {"sha256": bundle.sha256}

    def recycle(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        with self._lock:
            self.disconnect(lease_id)
            if not self._rpc(
                "recycle",
                lease=lease_id,
                config=config.to_dict(),
                timeout=config.startup_timeout_s + 40,
                **self._bundle_args(lease_id, config),
            ):
                raise TargetUnavailableError("lease absent")

    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        if not self._rpc(
            "bootstrap",
            lease=lease_id,
            config=config.to_dict(),
            timeout=config.startup_timeout_s + 20,
            **self._bundle_args(lease_id, config),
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
            try:
                info, preferred = self._rpc_with_target("exists", lease=lease_id)
                if not info:
                    raise ConnectionError("lease absent")
            except TargetUnavailableError as exc:
                raise ConnectionError(str(exc)) from exc
            target_port = remote_port
            if isinstance(info, dict):
                recorded = info.get("runtime_port")
                if (
                    remote_port == self.host.default_runtime_port
                    and type(recorded) is int
                    and 1 <= recorded <= 65535
                ):
                    target_port = recorded
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            forward = f"127.0.0.1:{port}:127.0.0.1:{target_port}"
            with self._ssh(*preferred) as ssh:
                try:
                    proc = self._spawn([*ssh, "-N", "-L", forward, "lab-target"])
                    try:
                        self._wait(proc, port)
                    except BaseException:
                        _terminate(proc)
                        raise
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise ConnectionError("SSH tunnel failed") from exc
                # OpenSSH has read its config by the time it starts listening.
                tunnels.append(proc)
                return f"http://127.0.0.1:{port}"

    def disconnect(self, lease_id: str) -> None:
        with self._lock:
            for proc in self._tunnels.pop(lease_id, []):
                _terminate(proc)

    def release(self, lease_id: str) -> bool:
        with self._lock:
            self.disconnect(lease_id)
            self._rpc("release", lease=lease_id)
            return True
