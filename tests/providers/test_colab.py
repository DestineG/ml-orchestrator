"""Offline Colab CLI, OpenSSH lifecycle and headless unassignment tests."""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import IO

import pytest

from ml_orch.contracts.compute import (
    AllocationCapabilities,
    HardwareRequirement,
    NodeBootstrapConfig,
)
from ml_orch.contracts.enums import (
    BillingUnit,
    ResourceOwnership,
)
from ml_orch.contracts.enums import ProviderInstanceState as State
from ml_orch.contracts.errors import (
    AllocationAmbiguousError,
    HardwareIncompatibleError,
    UnsupportedCapabilityError,
)
from ml_orch.providers.compute.colab import (
    ColabProvider,
    CommandResult,
    colab_self_release,
    discover_tbe_runtime_addr,
)

ENDPOINT = "m-s-use4a5-128jfrjlm2m3i"
EMPTY = "[colab] No active sessions found on server."
USAGE = "Current balance: 1393.83 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
BINARY = "Program Files/colab.exe"


class FakeSSH:
    def __init__(self, argv: list[str], failure: bool) -> None:
        self.argv = argv
        self.path = Path(argv[2])
        self.config = self.path.read_text(encoding="utf-8")
        self.code: int | None = 255 if failure else None
        self.listener = socket.socket()
        if failure:
            self.listener.close()
        else:
            self.listener.bind(("127.0.0.1", int(argv[5].split(":")[1])))
            self.listener.listen()

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.listener.close()
        self.code = 0

    def wait(self, timeout: float | None = None) -> int:
        assert self.code is not None
        return self.code

    def kill(self) -> None:
        self.terminate()


class FakeCLI:
    def __init__(self, tmp_path: Path) -> None:
        self.key = tmp_path / "my key"
        self.key.touch()
        Path(str(self.key) + ".pub").touch()
        self.calls: list[list[str]] = []
        self.tunnels: list[FakeSSH] = []
        self.sessions = EMPTY
        self.print_endpoint = True
        self.error = ""
        self.ssh_error = ""
        self.timeout = 0.0
        self.provider = ColabProvider(
            account_id="research",
            runner=self.run,
            spawner=self.spawn,
            key_path=self.key,
            colab_bin=BINARY,
        )

    def run(self, argv: list[str], timeout: float) -> CommandResult:
        self.calls.append(argv)
        self.timeout = timeout
        assert argv[0] == BINARY
        if self.error:
            return CommandResult(1, stderr=self.error)
        if argv[1] == "new":
            self.sessions = f"[{argv[3]}] {ENDPOINT} | Hardware: T4 | Shape: STANDARD | Variant: GPU"
            return CommandResult(
                0,
                (ENDPOINT if self.print_endpoint else "") + "\n[colab] Session READY.",
            )
        if argv[1] == "usage":
            return CommandResult(0, USAGE)
        if argv[1] == "sessions":
            return CommandResult(0, self.sessions)
        assert argv[1] in ("stop", "ssh")
        assert all(t.code is not None for t in self.tunnels)
        if argv[1] == "stop":
            if self.sessions == EMPTY:
                return CommandResult(
                    1, stderr=f"[colab] Session '{argv[3]}' not found."
                )
            self.sessions = EMPTY
        return CommandResult(0)

    def spawn(self, argv: list[str], errors: IO[bytes]) -> FakeSSH:
        assert all(t.code is not None for t in self.tunnels)
        if self.ssh_error:
            errors.write(self.ssh_error.encode())
        process = FakeSSH(argv, bool(self.ssh_error))
        self.tunnels.append(process)
        return process


@pytest.mark.parametrize("print_endpoint", [True, False])
def test_compute_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, print_endpoint: bool
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from contract.compute_contract import run_compute_provider_contract

    cli = FakeCLI(tmp_path)
    cli.print_endpoint = print_endpoint
    run_compute_provider_contract(lambda: cli.provider)
    assert all(not t.path.exists() for t in cli.tunnels)


def test_capabilities_and_billing(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    provider = cli.provider
    assert provider.account_id == "research"
    caps = provider.capabilities()
    assert caps.provider_name == "colab"
    assert caps.resource_ownership is ResourceOwnership.EPHEMERAL_OWNED
    assert caps.preemptible and caps.max_session_s == 86400
    assert caps.supports_self_release and not caps.supports_native_deadline
    assert caps.supports_port_forward and caps.max_concurrent_tunnels_per_lease == 1
    assert caps.supports_subreaper and caps.supports_cgroup_v2_metrics
    assert not caps.supports_cgroup_v2_isolation and not caps.supports_negative_oom_adj
    assert caps.allocation == AllocationCapabilities(False, False, False, False)
    billing = provider.get_billing()
    assert billing.billing_unit is caps.billing_unit is BillingUnit.CU
    assert (billing.balance, billing.rate_per_hour, billing.active_assignments) == (
        1393.83,
        0,
        0,
    )
    assert cli.calls == [[BINARY, "usage"]]
    with pytest.raises(AllocationAmbiguousError):
        provider.reconcile("missing")


@pytest.mark.parametrize(
    ("hardware", "flags", "rate"),
    [
        (HardwareRequirement(gpu_count=0), [], 0.08),
        (HardwareRequirement(min_ram_bytes=20 * 2**30 - 1), ["--gpu", "T4"], 1.96),
        (
            HardwareRequirement(gpu_model="L4", min_ram_bytes=20 * 2**30),
            ["--gpu", "L4", "--high-mem"],
            9.64,
        ),
    ],
)
def test_acquire(
    tmp_path: Path, hardware: HardwareRequirement, flags: list[str], rate: float
) -> None:
    cli = FakeCLI(tmp_path)
    p = cli.provider
    assert p.estimate_rate_per_hour(hardware) == rate
    before = time.time()
    lease = p.acquire("123456789012345", hardware)
    assert cli.calls == [[BINARY, "new", "-s", "mlorch-123456789012", *flags]]
    assert lease.lease_id == ENDPOINT and lease.request_id == "123456789012345"
    assert (
        lease.expires_at_s
        and before + 86400 <= lease.expires_at_s <= time.time() + 86400
    )
    assert lease.gpu_ids == (("0",) if hardware.gpu_count else ())
    assert p.inspect("mlorch-123456789012").state is State.RUNNING
    assert p.list()[0].request_id is None
    assert p.release(ENDPOINT)
    assert cli.calls[-1] == [BINARY, "stop", "-s", ENDPOINT]


@pytest.mark.parametrize(
    ("hw", "error"),
    [
        (HardwareRequirement(gpu_count=2), HardwareIncompatibleError),
        (HardwareRequirement(gpu_model="unsupported"), HardwareIncompatibleError),
        (
            HardwareRequirement(requires_cgroup_v2_isolation=True),
            UnsupportedCapabilityError,
        ),
    ],
)
def test_reject_before_cli(
    tmp_path: Path, hw: HardwareRequirement, error: type[Exception]
) -> None:
    cli = FakeCLI(tmp_path)
    with pytest.raises(error):
        cli.provider.estimate_rate_per_hour(hw)
    with pytest.raises(error):
        cli.provider.acquire("abc", hw)
    assert not cli.calls


def test_inventory_and_failure_modes(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    p = cli.provider
    assert p.list() == []
    assert p.inspect("demo").state is State.ABSENT
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU | Shape: STANDARD | Variant: DEFAULT\n[?] m-s-other | Hardware: L4"
    assert [(item.lease_id, item.request_id) for item in p.list()] == [
        (ENDPOINT, None),
        ("m-s-other", None),
    ]
    assert p.inspect("demo").state is State.RUNNING
    assert p.inspect("dem").state is State.ABSENT
    cli.sessions = "Unexpected response"
    assert p.inspect("demo").state is State.UNKNOWN
    cli.error = "network unavailable"
    assert p.inspect("demo").state is State.UNKNOWN
    with pytest.raises(RuntimeError, match="network"):
        p.release("demo")
    with pytest.raises(AllocationAmbiguousError):
        p.acquire("abc", HardwareRequirement())


def test_forward_and_force(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    p = cli.provider
    p.acquire("abc", HardwareRequirement())
    url = p.connect(ENDPOINT, 8080)
    try:
        first = cli.tunnels[0]
        port = url.removeprefix("http://127.0.0.1:")
        assert first.argv == [
            "ssh",
            "-F",
            str(first.path),
            "-N",
            "-L",
            f"127.0.0.1:{port}:127.0.0.1:8080",
            "colab-tunnel",
        ]
        key = cli.key.resolve().as_posix()
        for line in (
            "Host colab-tunnel",
            "HostName colab-tunnel",
            "User root",
            "Port 2222",
            f'IdentityFile "{key}"',
            "IdentitiesOnly yes",
            "StrictHostKeyChecking no",
            f"UserKnownHostsFile {os.devnull}",
            "ExitOnForwardFailure yes",
            "ServerAliveInterval 15",
            "ServerAliveCountMax 3",
            f'ProxyCommand "{BINARY}" ssh --proxy-mode -s mlorch-abc -i "{key}"',
        ):
            assert line in first.config
        with pytest.raises(RuntimeError, match="429"):
            p.connect("mlorch-abc", 8081)
        p.connect(ENDPOINT, 8081, force=True)
        assert first.code == 0 and not first.path.exists()
        assert "--proxy-mode --force -s mlorch-abc" in cli.tunnels[1].config
    finally:
        p.disconnect(ENDPOINT)
    p.disconnect(ENDPOINT)
    assert all(t.code == 0 and not t.path.exists() for t in cli.tunnels)


def test_missing_session_cannot_auto_create_vm(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    lease = cli.provider.acquire("abc", HardwareRequirement())
    cli.sessions = EMPTY
    for key in (lease.lease_id, "mlorch-abc"):
        with pytest.raises(RuntimeError, match="No active local"):
            cli.provider.connect(key, 8080, force=True)
    assert not cli.tunnels


def test_custom_rates() -> None:
    provider = ColabProvider(rates={"T4": 3.0}, high_mem_multiplier=1.5)
    assert (
        provider.estimate_rate_per_hour(HardwareRequirement(min_ram_bytes=20 * 2**30))
        == 4.5
    )
    assert provider.estimate_rate_per_hour(HardwareRequirement(gpu_model="H100")) == 15
    with pytest.raises(ValueError):
        ColabProvider(rates={"T4": float("nan")})


def test_ssh_errors(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU"
    cli.ssh_error = "Already-active SSH session (HTTP 429)"
    with pytest.raises(RuntimeError, match="HTTP 429"):
        cli.provider.connect("demo", 8080)
    assert not cli.tunnels[0].path.exists()
    with pytest.raises(ValueError):
        cli.provider.connect("demo; echo injected", 8080)
    Path(str(cli.key) + ".pub").unlink()
    with pytest.raises(FileNotFoundError):
        cli.provider.connect("demo", 8080)


def test_bootstrap(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU"
    p = cli.provider
    p.connect("demo", 8080)
    danger = "'; touch /tmp/bad; $(id)\n"
    config = NodeBootstrapConfig(
        ("python3", "-m", "module"), {"X": danger}, "/work dir", 17
    )
    p.bootstrap("demo", config)
    assert not cli.tunnels[0].path.exists()
    *args, command = cli.calls[-1]
    assert args == [
        BINARY,
        "ssh",
        "-s",
        "demo",
        "--force",
        "-i",
        str(cli.key.resolve()),
        "--",
    ]
    assert cli.timeout == 17 and danger not in command
    assert json.loads(base64.b64decode(command.split()[-1])) == [
        list(config.command),
        {"X": danger},
        "/work dir",
    ]
    script = base64.b64decode(command.split("'")[1]).decode()
    compile(script, "bootstrap", "exec")
    assert "start_new_session=True" in script and "stdin=subprocess.DEVNULL" in script


def test_self_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    environ = tmp_path / "environ"
    assert discover_tbe_runtime_addr(environ) is None
    environ.write_bytes(b"NOT_TBE_RUNTIME_ADDR=x\0")
    assert not colab_self_release(environ)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(self.path)
            self.send_response(200 if len(requests) == 1 else 503)
            self.end_headers()

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        addr = f"127.0.0.1:{server.server_port}"
        environ.write_bytes(f"A=B\0TBE_RUNTIME_ADDR={addr}\0C=D\0".encode())
        assert discover_tbe_runtime_addr(environ) == addr
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            assert colab_self_release(environ, 2)
            assert not colab_self_release(environ, 2)
        finally:
            server.shutdown()
            thread.join()
    assert requests == ["/unassign", "/unassign"]
