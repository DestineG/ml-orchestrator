"""Colab CLI compute leases and single-session OpenSSH forwarding."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import tempfile
import time
from builtins import list as List
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from threading import RLock
from typing import IO, Protocol
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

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
    UnsupportedCapabilityError,
)

_OWNER = ResourceOwnership.EPHEMERAL_OWNED
_RATES = {"CPU": 0.08, "T4": 1.96, "L4": 4.82, "G4": 5.5, "A100": 13.08, "H100": 15.0}
_ENDPOINT = re.compile(r"(?<![\w-])m-s-[\w-]+")
_BUSY = "HTTP 429: Already-active SSH session"
_CAPS = ComputeCapabilities(
    provider_name="colab",
    resource_ownership=_OWNER,
    preemptible=True,
    max_session_s=86400,
    billing_unit=BillingUnit.CU,
    supports_self_release=True,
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


def colab_self_release(
    environ_path: Path = Path("/proc/1/environ"), timeout_s: float = 10.0
) -> bool:
    addr = discover_tbe_runtime_addr(environ_path)
    if not addr or not re.fullmatch(r"[\w.-]+:\d+", addr):
        return False
    try:
        req = Request(f"http://{addr}/unassign", method="POST")
        with build_opener(ProxyHandler({})).open(req, timeout=timeout_s) as response:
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


def _run(argv: list[str], timeout: float) -> CommandResult:
    result = subprocess.run(
        argv,
        check=False,
        stdin=subprocess.DEVNULL,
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
                raise TimeoutError("Colab SSH tunnel did not become ready")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.05)
        errors.seek(0)
        detail = errors.read().decode(errors="replace").strip()
        raise RuntimeError(_BUSY if "429" in detail else f"SSH exited: {detail}")


def _session_name(name: str) -> str:
    # ProxyCommand is interpreted by a shell, even when ssh itself uses argv.
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
        raise ValueError("unsafe Colab session name")
    return name


def _quoted(path: str) -> str:
    if re.search(r'["\r\n%$`]', path):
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
_BOOTSTRAP = """import base64,json,os,subprocess,sys
cmd,env,cwd=json.loads(base64.b64decode(sys.argv[1]))
os.umask(0o077)
with open('/tmp/ml-orch-node.log','ab') as log:
    p=subprocess.Popen(cmd,env={**os.environ,**env},cwd=cwd,start_new_session=True,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
try:
    sys.exit(p.wait(timeout=1))
except subprocess.TimeoutExpired:
    pass
"""


def _inventory(output: str) -> dict[str, str]:
    if re.fullmatch(
        r"(?:\[colab\] )?No active sessions found(?: on server)?\.?", output.strip()
    ):
        return {}
    rows: dict[str, str] = {}
    for line in output.splitlines():
        match = _ENDPOINT.search(line)
        if match:
            prefix = line[: match.start()].strip(" \t|")
            named = re.fullmatch(r"\[([^\]]+)\]", prefix)
            name = named[1] if named else prefix.partition(" ")[0]
            endpoint = match.group()
            rows[endpoint] = name if name not in ("?", "colab", "Endpoint:") else ""
        elif re.fullmatch(r"mlorch-[\w.-]+", line.strip()):
            rows[line.strip()] = line.strip()
    if not rows:
        raise RuntimeError("Unrecognized colab sessions output")
    return rows


class ColabProvider:
    def __init__(
        self,
        *,
        account_id: str | None = None,
        colab_bin: str = "colab",
        ssh_bin: str = "ssh",
        key_path: Path | None = None,
        runner: Callable[[List[str], float], CommandResult] = _run,
        spawner: Callable[[List[str], IO[bytes]], TunnelProcess] = _spawn,
        rates: Mapping[str, float] | None = None,
        high_mem_multiplier: float = 2.0,
        timeout_s: float = 60,
    ) -> None:
        self.account_id = account_id
        self._binary = colab_bin
        self._ssh = ssh_bin
        self._key_path = key_path
        self._runner = runner
        self._spawner = spawner
        self._rates = {**_RATES, **(rates or {})}
        self._multiplier = high_mem_multiplier
        if any(not math.isfinite(v) or v < 0 for v in self._rates.values()) or not (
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
            detail = (result.stderr or result.stdout).strip()
            if args[0] == "stop" and re.search(
                r"Session .*not found|No active sessions|already stopped",
                detail,
                re.IGNORECASE,
            ):
                return result
            raise RuntimeError(
                _BUSY if "429" in detail else f"colab {args[0]} failed: {detail}"
            )
        return result

    @staticmethod
    def _hardware(hw: HardwareRequirement) -> tuple[str, bool]:
        if hw.requires_cgroup_v2_isolation:
            raise UnsupportedCapabilityError("Colab cannot create cgroup v2 subgroups")
        model = (hw.gpu_model or "T4").upper() if hw.gpu_count else "CPU"
        if hw.gpu_count > 1 or model not in _RATES or (hw.gpu_count and model == "CPU"):
            raise HardwareIncompatibleError("Colab supports CPU or one supported GPU")
        return model, hw.min_ram_bytes >= 20 * 2**30

    def estimate_rate_per_hour(self, hw_req: HardwareRequirement) -> float:
        model, high = self._hardware(hw_req)
        return self._rates[model] * (self._multiplier if high else 1)

    def acquire(self, request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        model, high = self._hardware(hw_req)
        name = _session_name(f"mlorch-{request_id[:12]}")
        args = ["new", "-s", name]
        if hw_req.gpu_count:
            args.extend(["--gpu", model])
        if high:
            args.append("--high-mem")
        with self._lock:
            try:
                result = self._call(*args)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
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

    def list(self) -> List[LeaseDescriptor]:
        with self._lock:
            rows = _inventory(self._call("sessions").stdout)
            leases = []
            for endpoint, name in rows.items():
                if name:
                    self._sessions[endpoint] = name
                # Some CLI releases only print Session READY on allocation.
                key = name if name in self._models else endpoint
                gpu = self._models.get(key, "CPU") != "CPU"
                leases.append(
                    LeaseDescriptor(key, None, "colab", _OWNER, ("0",) if gpu else ())
                )
            return leases

    def inspect(self, lease_id: str) -> LeaseInspection:
        with self._lock:
            try:
                leases = self.list()
            except (OSError, subprocess.SubprocessError, RuntimeError):
                return LeaseInspection(
                    lease_id, ProviderInstanceState.UNKNOWN, time.time()
                )
            for lease in leases:
                key = lease.lease_id
                if (
                    lease_id == key
                    or self._sessions.get(key) == lease_id
                    or self._sessions.get(lease_id) == key
                ):
                    # CLI inventory gives no live VRAM measurement. Healthz verifies it.
                    info = tuple(
                        GPUInfo(i, self._models[key], 0, True) for i in lease.gpu_ids
                    )
                    return LeaseInspection(
                        lease_id, ProviderInstanceState.RUNNING, time.time(), info
                    )
            return LeaseInspection(lease_id, ProviderInstanceState.ABSENT, time.time())

    def reconcile(self, request_id: str) -> LeaseDescriptor | None:
        raise AllocationAmbiguousError(request_id)

    def release(self, lease_id: str) -> bool:
        with self._lock:
            self.disconnect(lease_id)
            self._call("stop", "-s", lease_id)
            session = self._sessions.get(lease_id, lease_id)
            for endpoint, name in tuple(self._sessions.items()):
                if name == session:
                    self._sessions.pop(endpoint)
                    self._models.pop(endpoint, None)
            self._models.pop(session, None)
            return True

    def _session(self, lease_id: str) -> str:
        # Proxy mode auto-creates a VM when -s is unknown. Check the current
        # local alias before handing a potentially stale name to the CLI.
        _session_name(lease_id)
        rows = _inventory(self._call("sessions").stdout)
        name = rows.get(lease_id) or (lease_id if lease_id in rows.values() else "")
        if not name:
            raise RuntimeError("No active local Colab session for lease")
        if lease_id != name:
            self._sessions[lease_id] = name
        return _session_name(name)

    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        payload = json.dumps([config.command, dict(config.env), config.working_dir])
        encoded = base64.b64encode(payload.encode()).decode()
        script = base64.b64encode(_BOOTSTRAP.encode()).decode()
        command = f"""python3 -c "import base64;exec(base64.b64decode('{script}'))" {encoded}"""
        with self._lock:
            session = self._session(lease_id)
            self.disconnect(lease_id)
            self._call(
                "ssh",
                "-s",
                session,
                "--force",
                "-i",
                str(self._key()),
                "--",
                command,
                timeout=config.startup_timeout_s,
            )

    def connect(self, lease_id: str, remote_port: int, *, force: bool = False) -> str:
        if not 1 <= remote_port <= 65535:
            raise ValueError("invalid remote port")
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
        return BillingSnapshot(
            BillingUnit.CU,
            float(balance[1]),
            float(rate[1]),
            time.time(),
            int(active[1]),
        )
