"""Colab CLI compute leases and single-session OpenSSH forwarding."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import time
from builtins import list as List
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from threading import RLock
from typing import IO, Protocol
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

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
from ml_orch.contracts.storage import StorageProxyPolicy
from ml_orch.ops.redact import SecretRedactor

_OWNER = ResourceOwnership.EPHEMERAL_OWNED
_RATES = {"CPU": 0.08, "T4": 1.96, "L4": 4.82, "G4": 5.5, "A100": 13.08, "H100": 15.0}
_ENDPOINT = re.compile(r"(?<![\w-])(?:m|(?:gpu|tpu)-[a-z0-9]+)-s-[\w-]+")
_REFUSED = re.compile(
    r"Allocation refused|precondition failed|too many active sessions"
    r"|capacity unavailable|no capacity|out of capacity|cannot connect to gpu backend"
    r"|insufficient compute units|quota exceeded|not eligible"
    r"|\bHTTP\s*(?:412|429|503)\b",
    re.IGNORECASE,
)
_BUSY = "HTTP 429: Already-active SSH session"
_CAPS = ComputeCapabilities(
    provider_name="colab",
    resource_ownership=_OWNER,
    preemptible=True,
    max_session_s=86400,
    billing_unit=BillingUnit.CU,
    supports_self_release=True,
    supports_idle_watchdog=True,
    supports_recycle=True,
    supports_input_cache=True,
    supports_native_deadline=False,
    supports_port_forward=True,
    max_concurrent_tunnels_per_lease=1,
    supports_cgroup_v2_isolation=False,
    supports_cgroup_v2_metrics=True,
    supports_subreaper=True,
    supports_negative_oom_adj=False,
    allocation=AllocationCapabilities(False, False, False, False),
)


def discover_tbe_runtime_addr(
    environ_path: Path = Path("/proc/1/environ"),
) -> str | None:
    try:
        for entry in environ_path.read_bytes().split(b"\0"):
            if entry.startswith(b"TBE_RUNTIME_ADDR="):
                return entry.split(b"=", 1)[1].decode("ascii") or None
    except (OSError, UnicodeError):
        return None
    return None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> None:
        raise HTTPError(req.full_url, code, msg, headers, fp)


_SELF_RELEASE_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def colab_self_release(
    environ_path: Path = Path("/proc/1/environ"), timeout_s: float = 10.0
) -> bool:
    addr = discover_tbe_runtime_addr(environ_path)
    if not addr or not re.fullmatch(r"[0-9.]+:[0-9]{1,5}", addr):
        return False
    try:
        host, port_s = addr.split(":")
        port = int(port_s)
        ip = ipaddress.ip_address(host)
        if not (
            1 <= port <= 65535
            and ip.version == 4
            and any(ip in net for net in _SELF_RELEASE_NETS)
        ):
            return False
        req = Request(f"http://{ip}:{port}/unassign", method="POST")
        with build_opener(ProxyHandler({}), _NoRedirect()).open(
            req, timeout=timeout_s
        ) as response:
            return bool(response.status == 200)
    except HTTPError as exc:
        exc.close()
        return False
    except (OSError, HTTPException, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def _run(
    argv: list[str], timeout: float, input_text: str | None = None
) -> CommandResult:
    result = subprocess.run(
        argv,
        check=False,
        input=input_text,
        stdin=subprocess.DEVNULL if input_text is None else None,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return CommandResult(result.returncode, result.stdout, result.stderr)


class TunnelProcess(Protocol):
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


def _spawn(argv: list[str], stderr: IO[bytes]) -> TunnelProcess:
    return subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr
    )


@dataclass
class _Tunnel:
    process: TunnelProcess
    config: Path

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.config.unlink(missing_ok=True)

    def wait_ready(self, port: int, timeout: float, errors: IO[bytes]) -> None:
        deadline = time.monotonic() + timeout
        while self.process.poll() is None:
            if time.monotonic() >= deadline:
                raise ConnectionError("Colab SSH tunnel did not become ready")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.05)
        errors.seek(0)
        detail = errors.read().decode(errors="replace").strip()
        if re.search(r"\b429\b", detail):
            raise RuntimeError(_BUSY)
        raise ConnectionError(f"SSH exited: {detail}")


def _session_name(name: str) -> str:
    # ProxyCommand is interpreted by a shell, even when ssh itself uses argv.
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
        raise ValueError("unsafe Colab session name")
    return name


def _quoted(path: str) -> str:
    if not path or re.search(r'["\x00-\x1f\x7f%$\x60]', path):
        raise ValueError("unsafe SSH config path")
    return '"' + path.replace("\\", "/") + '"'


def _ssh_config(binary: str, session: str, key: Path, force: bool) -> str:
    identity = _quoted(str(key))
    proxy = f"{_quoted(binary)} ssh --proxy-mode"
    if force:
        proxy += " --force"
    return f"""Host colab-tunnel
    HostName colab-tunnel
    User root
    Port 2222
    IdentityFile {identity}
    IdentitiesOnly yes
    StrictHostKeyChecking no
    UserKnownHostsFile {os.devnull}
    ExitOnForwardFailure yes
    ServerAliveInterval 15
    ServerAliveCountMax 3
    ProxyCommand {proxy} -s {_session_name(session)} -i {identity}
"""


# Keep user input out of shell syntax. Popen reports exec failures synchronously.
# A short grace period catches early crashes while allowing successful one-shots.
_BOOTSTRAP = """import json,os,subprocess,sys
cmd,env,cwd=json.loads({payload})
os.umask(0o077)
env["ML_ORCH_LEASE_TAG"] = {lease}
env["ML_ORCH_CACHE_DIR"] = os.path.join(env.get("ML_ORCH_STATE_DIR","/content/ml-orch"),"cache","inputs")
{prepare}
import tempfile
private_dir = tempfile.mkdtemp(prefix="ml-orch-")
os.chmod(private_dir,0o700)
fd = os.open(os.path.join(private_dir,"runtime.log"),os.O_CREAT|os.O_WRONLY|os.O_EXCL|getattr(os,"O_NOFOLLOW",0),0o600)
with os.fdopen(fd,"wb") as log:
    p=subprocess.Popen(cmd,env={{**os.environ,**env}},cwd=cwd,start_new_session=True,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
try:
    sys.exit(p.wait(timeout=1))
except subprocess.TimeoutExpired:
    pass
"""


_ROTATION_LOCK = r"""
import fcntl,re,shutil,signal,time
from pathlib import Path
lease = env["ML_ORCH_LEASE_TAG"]
root = Path(env.get("ML_ORCH_STATE_DIR", "/content/ml-orch"))
if not root.is_absolute() or root.resolve() != root or root == Path("/"):
    raise ValueError("unsafe runtime directory")
root.mkdir(mode=0o700, parents=True, exist_ok=True)
rotation = (root / ".rotation.lock").open("a")
fcntl.flock(rotation, fcntl.LOCK_EX)
"""


_ROTATE_NODE = r"""
epoch = int(env.get("ML_ORCH_LEASE_EPOCH", "1"))
guard = root / "guard"
token = env.get("ML_ORCH_HANDOFF_TOKEN")

parents, tagged, excluded = {}, set(), {1, os.getpid()}
for proc in Path("/proc").glob("[0-9]*"):
    pid = int(proc.name)
    try:
        parents[pid] = int((proc/"stat").read_text().rsplit(")",1)[1].split()[1])
        entries = (proc/"environ").read_bytes().split(b"\0")
        if ("ML_ORCH_IDLE_GUARD="+lease).encode() in entries:
            excluded.add(pid)
        if ("ML_ORCH_LEASE_TAG="+lease).encode() in entries:
            if token and ("ML_ORCH_HANDOFF_TOKEN="+token).encode() in entries:
                # A lost SSH reply can cause replay after the new node started.
                sys.exit(0)
            tagged.add(pid)
    except (OSError,IndexError,ValueError):
        continue
if (guard / "state.json").exists():
    from ml_orch.node.idle_guard import IdleGuard
    IdleGuard(guard,lease).begin_rotation(epoch-1,epoch)
pid = os.getppid()
while pid and pid not in excluded:
    excluded.add(pid)
    pid = parents.get(pid)
tagged -= excluded
while extra := {pid for pid,parent in parents.items() if parent in tagged} - tagged - excluded:
    tagged.update(extra)
def alive(pid):
    try:
        return (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False
for sig,delay in ((signal.SIGTERM,3),(signal.SIGKILL,2)):
    for pid in tagged:
        try:
            os.kill(pid,sig)
        except ProcessLookupError:
            pass
    end = time.monotonic()+delay
    while tagged and time.monotonic()<end:
        tagged = {pid for pid in tagged if alive(pid)}
        if tagged:
            time.sleep(.05)
if tagged:
    raise RuntimeError("runtime still alive")
locks = []
for name in ("runtime.lock","job.lock"):
    lock = (root/name).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(lock)
if env.get("ML_ORCH_GPU_IDS") or Path("/dev/nvidia0").exists():
    end = time.monotonic()+5
    def query(option):
        return subprocess.check_output(["nvidia-smi",option,"--format=csv,noheader,nounits"],
            timeout=max(.01,end-time.monotonic()), text=True).strip()
    while True:
        try:
            rows = query("--query-gpu=memory.free,memory.total").splitlines()
            sizes = [tuple(map(int,row.split(","))) for row in rows]
            if sizes and all(0 < total*.85 <= free <= total for free,total in sizes) and not query("--query-compute-apps=gpu_uuid"):
                break
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
        if time.monotonic() >= end:
            sys.exit(42)
        time.sleep(.1)
for entry in root.iterdir():
    if entry.name == "runtime":
        continue
    if entry.name in ("runtime_wal.json","runtime.lock","job.lock"):
        entry.unlink()
    elif re.fullmatch("[0-9a-f]{32}",entry.name) and entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry)
"""


_RECYCLE = _ROTATION_LOCK + _ROTATE_NODE


def _inventory_details(output: str) -> dict[str, tuple[str, str]]:
    rows: dict[str, tuple[str, str]] = {}
    for line in output.splitlines():
        if line.startswith("[colab]") and re.search(
            r"\b(?:prun\w*|stale)\b", line, re.IGNORECASE
        ):
            continue
        match = _ENDPOINT.search(line)
        if match:
            prefix = line[: match.start()].strip(" \t|")
            named = re.fullmatch(r"\[([^\]]+)\]", prefix)
            name = named[1] if named else prefix.partition(" ")[0]
            endpoint = match.group()
            hardware = re.search(r"Hardware:\s*([^|]+)", line)
            rows[endpoint] = (
                name if name not in ("?", "colab", "Endpoint:") else "",
                hardware[1].strip() if hardware else "",
            )
        elif re.fullmatch(r"mlorch-[\w.-]+", line.strip()):
            rows[line.strip()] = (line.strip(), "")
    if not rows and not re.search(
        r"^(?:\[colab\] )?No active sessions found(?: on server)?\.?$",
        output.strip(),
        re.MULTILINE,
    ):
        raise RuntimeError("Unrecognized colab sessions output")
    return rows


def _inventory(output: str) -> dict[str, str]:
    return {ep: row[0] for ep, row in _inventory_details(output).items()}


def _alias(request_id: str) -> str:
    return "mlorch-" + hashlib.sha256(request_id.encode()).hexdigest()[:16]


class ColabProvider:
    def __init__(
        self,
        *,
        bootstrap_bundle: RuntimeBundle | None = None,
        bootstrap_mode: BootstrapMode = "auto",
        account_id: str | None = None,
        colab_bin: str = "colab",
        ssh_bin: str = "ssh",
        key_path: Path | None = None,
        runner: Callable[..., CommandResult] = _run,
        spawner: Callable[[List[str], IO[bytes]], TunnelProcess] = _spawn,
        rates: Mapping[str, float] | None = None,
        high_mem_multiplier: float = 2.0,
        timeout_s: float = 60,
    ) -> None:
        self.redactor = SecretRedactor()
        self._bootstrap_bundle = bootstrap_bundle
        self._bootstrap_mode = bootstrap_mode
        self.account_id = account_id
        self._binary = colab_bin
        self._ssh = ssh_bin
        self._key_path = key_path
        self._runner = runner
        self._spawner = spawner
        self._rates = {**_RATES, **(rates or {})}
        self._multiplier = high_mem_multiplier
        if any(not math.isfinite(v) or v <= 0 for v in self._rates.values()) or not (
            1 <= high_mem_multiplier < math.inf
        ):
            raise ValueError("invalid Colab rates")
        self._timeout = timeout_s
        self._sessions: dict[str, str] = {}  # endpoint -> CLI name
        self._models: dict[str, str] = {}  # stable acquired lease ID -> hardware
        self._tunnels: dict[str, _Tunnel] = {}
        self._lock = RLock()

    def capabilities(self) -> ComputeCapabilities:
        return _CAPS

    def _key(self) -> Path:
        keys = (
            [self._key_path]
            if self._key_path
            else [Path.home() / ".ssh" / name for name in ("id_ed25519", "id_ecdsa")]
        )
        for key in keys:
            if key.is_file() and Path(str(key) + ".pub").is_file():
                return key.resolve()
        raise FileNotFoundError(
            "Colab requires an ed25519 or ecdsa key and matching .pub"
        )

    def _call(self, *args: str, timeout: float | None = None) -> CommandResult:
        result = self._runner(
            [self._binary, *args], self._timeout if timeout is None else timeout
        )
        if result.returncode:
            detail = self.redactor.text((result.stderr or result.stdout).strip())
            raise RuntimeError(
                _BUSY
                if re.search(r"\b429\b", detail)
                else f"colab {args[0]} failed: {detail}"
            )
        return result

    @staticmethod
    def _hardware(hw: HardwareRequirement) -> tuple[str, bool]:
        if hw.requires_cgroup_v2_isolation:
            raise UnsupportedCapabilityError("Colab cannot create cgroup v2 subgroups")
        models = re.findall(
            r"\b(?:T4|L4|G4|A100|H100)\b", (hw.gpu_model or "T4").upper()
        )
        if hw.gpu_count > 1 or (hw.gpu_count and len(models) != 1):
            raise HardwareIncompatibleError("Colab supports CPU or one supported GPU")
        model = models[0] if hw.gpu_count else "CPU"
        return model, hw.min_ram_bytes >= 20 * 2**30

    def estimate_rate_per_hour(self, hw_req: HardwareRequirement) -> float:
        model, high = self._hardware(hw_req)
        return self._rates[model] * (self._multiplier if high else 1)

    def acquire(self, request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        model, high = self._hardware(hw_req)
        name = _alias(request_id)
        args = ["new", "-s", name]
        if hw_req.gpu_count:
            args.extend(["--gpu", model])
        if high:
            args.append("--high-mem")
        with self._lock:
            try:
                result = self._call(*args)
            except RuntimeError as exc:
                if _REFUSED.search(str(exc)):
                    raise TargetUnavailableError(self.redactor.text(str(exc))) from None
                raise AllocationAmbiguousError(request_id) from exc
            except (OSError, subprocess.SubprocessError) as exc:
                raise AllocationAmbiguousError(request_id) from exc
            match = _ENDPOINT.search(result.stdout + "\n" + result.stderr)
            key = match.group() if match else name
            if match:
                self._sessions[key] = name
            self._models[key] = model
            return LeaseDescriptor(
                key,
                request_id,
                "colab",
                _OWNER,
                ("0",) if hw_req.gpu_count else (),
                time.time() + 86400,
            )

    def _rows(self) -> dict[str, tuple[str, str]]:
        rows = _inventory_details(self._call("sessions").stdout)
        for endpoint, (name, _) in rows.items():
            if name:
                self._sessions[endpoint] = name
        return rows

    def _resolve(self, lease_id: str, rows: dict[str, tuple[str, str]]) -> str | None:
        if lease_id in rows:
            return lease_id
        for endpoint, (alias, _) in rows.items():
            if alias == lease_id:
                return endpoint
        for endpoint, (alias, _) in rows.items():
            if not alias and self._sessions.get(endpoint) == lease_id:
                return endpoint
        # A name-only listing has no endpoint to compare with the cached ID.
        cached = self._sessions.get(lease_id)
        if cached and cached in rows and rows[cached][0] == cached:
            return cached
        is_endpoint = bool(_ENDPOINT.fullmatch(lease_id))
        if not is_endpoint and any(not name for name, _ in rows.values()):
            raise ConnectionError("Anonymous Colab session may still be active")
        if is_endpoint and any(not _ENDPOINT.fullmatch(ep) for ep in rows):
            raise ConnectionError("Name-only Colab session may still be active")
        return None

    def _descriptor(
        self, endpoint: str, row: tuple[str, str], request_id: str | None = None
    ) -> LeaseDescriptor:
        alias, hardware = row
        name = alias or self._sessions.get(endpoint, "")
        key = name if name in self._models else endpoint
        model = hardware or self._models.get(key, "CPU")
        return LeaseDescriptor(
            key, request_id, "colab", _OWNER, ("0",) if model.upper() != "CPU" else ()
        )

    def list(self) -> List[LeaseDescriptor]:
        with self._lock:
            return [self._descriptor(ep, row) for ep, row in self._rows().items()]

    def inspect(self, lease_id: str) -> LeaseInspection:
        with self._lock:
            try:
                rows = self._rows()
                endpoint = self._resolve(lease_id, rows)
            except (OSError, subprocess.SubprocessError, RuntimeError):
                return LeaseInspection(
                    lease_id, ProviderInstanceState.UNKNOWN, time.time()
                )
            if endpoint is None:
                return LeaseInspection(
                    lease_id, ProviderInstanceState.ABSENT, time.time()
                )
            lease = self._descriptor(endpoint, rows[endpoint])
            model = rows[endpoint][1] or self._models.get(lease.lease_id, "CPU")
            info = tuple(GPUInfo(i, model, 0, True) for i in lease.gpu_ids)
            return LeaseInspection(
                lease_id, ProviderInstanceState.RUNNING, time.time(), info
            )

    def reconcile(self, request_id: str) -> LeaseDescriptor:
        name = _alias(request_id)
        with self._lock:
            try:
                rows = self._rows()
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                raise AllocationAmbiguousError(request_id) from exc
            matches = [ep for ep, row in rows.items() if row[0] == name]
            if len(matches) != 1:
                raise AllocationAmbiguousError(request_id)
            return self._descriptor(matches[0], rows[matches[0]], request_id)

    def release(self, lease_id: str) -> bool:
        _session_name(lease_id)
        with self._lock:
            self.disconnect(lease_id)
            rows = self._rows()
            endpoint = self._resolve(lease_id, rows)
            if endpoint:
                alias = rows[endpoint][0]
                self.disconnect(endpoint)
                if alias:
                    self.disconnect(alias)
                try:
                    self._call("stop", "-s", _session_name(alias or endpoint))
                except RuntimeError as exc:
                    if not re.search(
                        r"Session .*not found|No active sessions|already stopped",
                        str(exc),
                        re.IGNORECASE,
                    ):
                        raise
                    current = self._rows()
                    if (
                        endpoint in current
                        or self._resolve(lease_id, current)
                        or (alias and any(row[0] == alias for row in current.values()))
                    ):
                        raise ConnectionError(
                            "Colab stop failed: lease still active"
                        ) from exc
            session = self._sessions.get(endpoint or lease_id, lease_id)
            for ep, name in tuple(self._sessions.items()):
                if name == session:
                    self._sessions.pop(ep)
                    self._models.pop(ep, None)
            self._models.pop(session, None)
            self._metadata(lease_id).unlink(missing_ok=True)
            return True

    def _session(self, lease_id: str) -> str:
        # Proxy mode auto-creates a VM when -s is unknown. Check the current
        # local alias before handing a potentially stale name to the CLI.
        _session_name(lease_id)
        rows = self._rows()
        endpoint = self._resolve(lease_id, rows)
        name = rows[endpoint][0] if endpoint else ""
        if not name:
            raise ConnectionError("No active local Colab session for lease")
        return _session_name(name)

    def recycle(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        with self._lock:
            self.disconnect(lease_id)
            self._launch(lease_id, config, recycle=True)

    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        self._launch(lease_id, config, recycle=False)

    def _metadata(self, lease_id: str) -> Path:
        key = hashlib.sha256(
            json.dumps([self.account_id, lease_id]).encode()
        ).hexdigest()
        return Path.home() / ".ml_orch" / "runtime_credentials" / (key + ".json")

    def runtime_client_options(self, lease_id: str) -> dict[str, str | None]:
        path = self._metadata(lease_id)
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or (os.name == "posix" and info.st_mode & 0o077)
        ):
            raise ValueError("unsafe runtime credentials")
        row = json.loads(path.read_bytes())
        self.redactor.register(row["auth_token"])
        return {
            "auth_token": row["auth_token"],
            "expected_bundle_sha256": row["expected_bundle_sha256"],
        }

    def _launch(
        self, lease_id: str, config: NodeBootstrapConfig, *, recycle: bool
    ) -> None:
        env = dict(config.env)
        if (
            (recycle or float(env.get("ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S", "0")) > 0)
            and env.get("ML_ORCH_DRIVE_FILE")
            and env.get("ML_ORCH_DRIVE_UNLINK", "1") == "1"
        ):
            raise UnsupportedCapabilityError("warm reuse requires reusable credentials")
        bundle = launch_bundle(
            self._bootstrap_mode, config.command, self._bootstrap_bundle
        )

        path = self._metadata(lease_id)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        handoff = env.get("ML_ORCH_HANDOFF_TOKEN")
        # A lost launch response may cause replay of the same epoch. Reuse its
        # credentials so a surviving runtime remains reachable after restart.
        identity = handoff or (env.get("ML_ORCH_ATTEMPT_ID") if not recycle else None)
        epoch = hashlib.sha256(identity.encode()).hexdigest() if identity else None
        previous = json.loads(path.read_bytes()) if epoch and path.exists() else {}
        digest = bundle.sha256 if bundle else None
        if epoch and previous.get("epoch") == epoch:
            if previous["expected_bundle_sha256"] != digest:
                raise ValueError("bundle changed during recycle")
            token = str(previous["auth_token"])
        else:
            token = secrets.token_hex(24)
        self.redactor.register(token)
        env["ML_ORCH_RUNTIME_TOKEN"] = token
        payload = json.dumps([config.command, env, config.working_dir])

        def script(upload: bool) -> str:
            prepare = _ROTATION_LOCK if bundle else ""
            if bundle:
                chunks = bundle_chunks(bundle) if upload else None
                prepare += (
                    REMOTE_CACHE
                    + f"""
digest = {bundle.sha256!r}
bundle_path = cached_bundle(root, digest, {chunks!r})
if bundle_path is None:
    sys.exit(43)
sys.path.insert(0, bundle_path)
inject_bundle(env, bundle_path, digest)
cmd = bundle_command(cmd,bundle_path)
"""
                )
            if recycle:
                prepare += _ROTATE_NODE if bundle else _RECYCLE
            return _BOOTSTRAP.format(
                lease=repr(lease_id), prepare=prepare, payload=repr(payload)
            )

        with self._lock:
            try:
                session = self._session(lease_id)
                self.disconnect(lease_id)
                argv = [
                    self._binary,
                    "ssh",
                    "-s",
                    session,
                    "--force",
                    "-i",
                    str(self._key()),
                    "--",
                    "python3",
                    "-",
                ]
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, mode="w", delete=False
                ) as out:
                    json.dump(
                        {
                            "auth_token": token,
                            "expected_bundle_sha256": digest,
                            "epoch": epoch,
                        },
                        out,
                    )
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(out.name, path)
                result = self._runner(
                    argv, config.startup_timeout_s, script(not recycle)
                )
                if recycle and bundle and result.returncode == 43:
                    result = self._runner(argv, config.startup_timeout_s, script(True))
                if recycle and result.returncode == 42:
                    raise HardwareIncompatibleError("GPU unavailable after recycle")
                if not result.returncode:
                    return
            except (OSError, subprocess.SubprocessError, RuntimeError):
                # CLI errors may include an echo of stdin. Discard the exception chain.
                pass
            raise RuntimeError(
                "Colab recycle failed" if recycle else "Colab bootstrap failed"
            )

    def connect(self, lease_id: str, remote_port: int, *, force: bool = False) -> str:
        if type(remote_port) is not int or not 1 <= remote_port <= 65535:
            raise ValueError("invalid remote port")
        _session_name(lease_id)
        try:
            return self._connect(lease_id, remote_port, force)
        except RuntimeError as exc:
            if str(exc) == _BUSY:
                raise
            raise ConnectionError(str(exc)) from exc
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise ConnectionError(str(exc)) from exc

    def _connect(self, lease_id: str, remote_port: int, force: bool) -> str:
        with self._lock:
            old = self._tunnels.get(self._sessions.get(lease_id, lease_id))
            if old and not force and old.process.poll() is None:
                raise RuntimeError(_BUSY)
            session = self._session(lease_id)
            old = self._tunnels.get(session)
            if old and not force and old.process.poll() is None:
                raise RuntimeError(_BUSY)
            self.disconnect(lease_id)
            config = _ssh_config(self._binary, session, self._key(), force)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            forward = f"127.0.0.1:{port}:127.0.0.1:{remote_port}"
            # The child keeps its own stderr handle after startup. A pipe
            # could fill and stall a long-running forward.
            with tempfile.TemporaryFile() as errors:
                with tempfile.NamedTemporaryFile(delete=False) as file:
                    path = Path(file.name)
                try:
                    path.write_text(config, encoding="utf-8")
                    process = self._spawner(
                        [
                            self._ssh,
                            "-F",
                            str(path),
                            "-N",
                            "-L",
                            forward,
                            "colab-tunnel",
                        ],
                        errors,
                    )
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
                tunnel = _Tunnel(process, path)
                try:
                    tunnel.wait_ready(port, self._timeout, errors)
                except BaseException:
                    tunnel.close()
                    raise
            self._tunnels[session] = tunnel
            return f"http://127.0.0.1:{port}"

    def disconnect(self, lease_id: str) -> None:
        with self._lock:
            tunnel = self._tunnels.pop(self._sessions.get(lease_id, lease_id), None)
            if tunnel:
                tunnel.close()

    def get_billing(self) -> BillingSnapshot:
        output = self._call("usage").stdout
        balance = re.search(r"Current balance:\s*(-?[\d.]+)\s+compute units", output)
        rate = re.search(r"Usage rate:\s*([\d.]+)/hr", output)
        active = re.search(r"Active assignments:\s*(\d+)", output)
        if not (balance and rate and active):
            raise RuntimeError("Unrecognized colab usage output")
        try:
            amount, hourly, count = float(balance[1]), float(rate[1]), int(active[1])
            if not math.isfinite(amount) or not math.isfinite(hourly):
                raise ValueError
        except ValueError:
            raise RuntimeError("Unrecognized colab usage output") from None
        return BillingSnapshot(
            BillingUnit.CU,
            amount,
            hourly,
            time.time(),
            count,
        )


def colab_self_release_or_raise(_state: object = None) -> None:
    if not colab_self_release():
        raise RuntimeError("Colab self-release failed")


def colab_node_bootstrap_config(
    *,
    root_folder_id: str,
    policy: StorageProxyPolicy,
    credentials_json: str | None = None,
    credentials_file: Path | None = None,
    unlink_credentials_file: bool = True,
    state_dir: Path = Path("/content/ml-orch"),
    port: int = 18080,
) -> NodeBootstrapConfig:
    """Use GoogleDriveCredentials JSON inline or a single-use file on the VM.

    Defaults to port 18080 because Colab's built-in runtime server occupies
    8080; pass matching ``remote_port`` to :class:`ExecutionTarget`.
    For a reusable target, set policy.active_attempt_id to "{attempt_id}" and
    remote_write_prefix to "tracks/{track_id}/attempts/{attempt_id}". The node
    fills these from the controller's environment before starting the service.
    """
    if (credentials_json is None) == (credentials_file is None):
        raise ValueError("provide exactly one OAuth credential source")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid port")
    env = {
        "ML_ORCH_DRIVE_FOLDER": root_folder_id,
        "ML_ORCH_STORAGE_POLICY": policy.to_json().decode(),
        "ML_ORCH_STATE_DIR": state_dir.as_posix(),
        "ML_ORCH_CACHE_DIR": (state_dir / "cache" / "inputs").as_posix(),
        "ML_ORCH_PORT": str(port),
    }
    if credentials_json is not None:
        env["ML_ORCH_DRIVE_JSON"] = credentials_json
    else:
        assert credentials_file is not None
        env["ML_ORCH_DRIVE_FILE"] = credentials_file.as_posix()
        env["ML_ORCH_DRIVE_UNLINK"] = "1" if unlink_credentials_file else "0"
    return NodeBootstrapConfig(
        ("python3", "-m", "ml_orch.providers.compute.colab"), env
    )


def run_colab_node() -> None:
    from ml_orch.node.idle_guard import IdleGuard
    from ml_orch.node.input_cache import InputCache
    from ml_orch.node.runtime_service import RuntimeService, _boot_id
    from ml_orch.node.storage_proxy import StorageProxyCore, bind_policy
    from ml_orch.providers.storage.gdrive import (
        GoogleDriveBackend,
        GoogleDriveCredentials,
    )

    if Path("/usr/lib64-nvidia").is_dir():
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [p for p in ld.split(":") if p]
        if "/usr/lib64-nvidia" not in parts:
            os.environ["LD_LIBRARY_PATH"] = ":".join(["/usr/lib64-nvidia", *parts])
    raw = os.environ.pop("ML_ORCH_DRIVE_JSON", None)
    filename = os.environ.pop("ML_ORCH_DRIVE_FILE", None)
    timeout = float(os.getenv("ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S", "0"))
    epoch = int(os.getenv("ML_ORCH_LEASE_EPOCH", "0"))
    if filename:
        unlink = os.getenv("ML_ORCH_DRIVE_UNLINK", "1") == "1"
        if unlink and (timeout > 0 or epoch > 0):
            raise UnsupportedCapabilityError("warm reuse requires reusable credentials")
        path = Path(filename)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            mode = os.fstat(stream.fileno()).st_mode
            if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
                raise PermissionError("OAuth file must be a regular 0600 file")
            if unlink:
                path.unlink()
            raw = stream.read().decode()
    if not raw:
        raise ValueError("missing Drive credentials")
    try:
        credentials = GoogleDriveCredentials(**json.loads(raw))
    except (TypeError, ValueError):
        raise ValueError("invalid Drive credentials") from None
    policy = StorageProxyPolicy.from_json(os.environ["ML_ORCH_STORAGE_POLICY"])
    attempt = os.getenv("ML_ORCH_ATTEMPT_ID")
    track = os.getenv("ML_ORCH_TRACK_ID")
    root = Path(os.environ["ML_ORCH_STATE_DIR"])
    was_template = policy.active_attempt_id == "{attempt_id}"
    if attempt and track:
        policy = bind_policy(policy, track, attempt)
        if was_template:
            attempt_dir = (root / attempt).resolve()
            if not any(
                attempt_dir.is_relative_to(Path(p).resolve())
                for p in policy.local_path_allowlist
            ):
                policy = replace(
                    policy,
                    local_path_allowlist=(
                        *policy.local_path_allowlist,
                        str(attempt_dir),
                    ),
                )
    elif not was_template and epoch:
        raise ValueError("recycle requires an attempt policy template")
    deferred = policy.active_attempt_id == "{attempt_id}"
    backend = GoogleDriveBackend(credentials, os.environ["ML_ORCH_DRIVE_FOLDER"])
    guard = None
    if timeout > 0:
        lease = os.environ["ML_ORCH_LEASE_ID"]
        guard = IdleGuard(
            root / "guard", lease, boot_id=_boot_id(), require_process=True
        )
        expiry = os.getenv("ML_ORCH_LEASE_EXPIRES_AT_S")
        guard.arm(epoch, timeout, lease_expires_at_s=float(expiry) if expiry else None)
        if not guard.running():
            child_env = {
                k: v for k, v in os.environ.items() if not k.startswith("ML_ORCH_")
            }
            child_env["ML_ORCH_IDLE_GUARD"] = lease
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "ml_orch.node.idle_guard",
                    "--lease-id",
                    lease,
                    "--guard-dir",
                    str(guard.root),
                    "--job-lock",
                    str(root / "job.lock"),
                    "--release-cmd",
                    sys.executable,
                    "-c",
                    "from ml_orch.providers.compute.colab import colab_self_release_or_raise as release; release()",
                ],
                start_new_session=True,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            until = time.monotonic() + 5
            while not guard.running():
                if child.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError("idle guard did not start")
                time.sleep(0.05)
    service = RuntimeService(
        root,
        StorageProxyCore(backend, policy, input_cache=InputCache.from_env()),
        expected_attempt_id=None if deferred else policy.active_attempt_id,
        remote_prefix=None if deferred else policy.remote_write_prefix,
        lease_epoch=epoch,
        handoff_token=os.getenv("ML_ORCH_HANDOFF_TOKEN"),
        idle_guard=guard,
        idle_watchdog_timeout_s=timeout,
        supports_self_release=True,
        on_terminal=colab_self_release_or_raise,
    )
    try:
        with service.http_server(port=int(os.environ["ML_ORCH_PORT"])) as server:
            server.serve_forever()
    finally:
        service.close()


if __name__ == "__main__":
    run_colab_node()
