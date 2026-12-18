"""Offline Colab CLI, OpenSSH lifecycle and headless unassignment tests."""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import IO
from unittest.mock import patch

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
    TargetUnavailableError,
    UnsupportedCapabilityError,
)
from ml_orch.providers.compute.colab import (
    ColabProvider,
    CommandResult,
    _quoted,
    _run,
    colab_node_bootstrap_config,
    colab_self_release,
    colab_self_release_or_raise,
    discover_tbe_runtime_addr,
    run_colab_node,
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


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))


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
        self.stdin = ""
        self.stop_miss = ""
        self.usage = USAGE
        self.provider = ColabProvider(
            account_id="research",
            runner=self.run,
            spawner=self.spawn,
            key_path=self.key,
            colab_bin=BINARY,
        )

    def run(
        self, argv: list[str], timeout: float, input_text: str | None = None
    ) -> CommandResult:
        self.stdin = input_text or ""
        self.calls.append(argv)
        self.timeout = timeout
        assert argv[0] == BINARY
        if self.error:
            return CommandResult(1, stderr=self.error)
        if argv[1] == "new":
            model = argv[argv.index("--gpu") + 1] if "--gpu" in argv else "CPU"
            self.sessions = f"[{argv[3]}] {ENDPOINT} | Hardware: {model} | Shape: STANDARD | Variant: GPU"
            return CommandResult(
                0,
                (ENDPOINT if self.print_endpoint else "") + "\n[colab] Session READY.",
            )
        if argv[1] == "usage":
            return CommandResult(0, self.usage)
        if argv[1] == "sessions":
            return CommandResult(0, self.sessions)
        assert argv[1] in ("stop", "ssh")
        assert all(t.code is not None for t in self.tunnels)
        if argv[1] == "stop":
            lines = self.sessions.splitlines()
            for line in lines:
                alias, endpoint, *_ = line.split()
                target = endpoint if alias == "[?]" else alias.strip("[]")
                if target == argv[3]:
                    if self.stop_miss != "active":
                        lines.remove(line)
                        self.sessions = "\n".join(lines) or EMPTY
                    if not self.stop_miss:
                        return CommandResult(0)
                    break
            return CommandResult(1, stderr=f"[colab] Session '{argv[3]}' not found.")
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
    assert caps.supports_idle_watchdog is True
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
    assert cli.calls == [[BINARY, "new", "-s", "mlorch-e27a7686b8028cfe", *flags]]
    assert lease.lease_id == ENDPOINT and lease.request_id == "123456789012345"
    assert (
        lease.expires_at_s
        and before + 86400 <= lease.expires_at_s <= time.time() + 86400
    )
    assert lease.gpu_ids == (("0",) if hardware.gpu_count else ())
    assert p.inspect("mlorch-e27a7686b8028cfe").state is State.RUNNING
    assert p.list()[0].request_id is None
    assert p.release(ENDPOINT)
    assert cli.calls[-1] == [BINARY, "stop", "-s", "mlorch-e27a7686b8028cfe"]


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
    assert p.inspect("dem").state is State.UNKNOWN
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
            f'ProxyCommand "{BINARY}" ssh --proxy-mode -s mlorch-ba7816bf8f01cfea -i "{key}"',
        ):
            assert line in first.config
        with pytest.raises(RuntimeError, match="429"):
            p.connect("mlorch-ba7816bf8f01cfea", 8081)
        p.connect(ENDPOINT, 8081, force=True)
        assert first.code == 0 and not first.path.exists()
        assert (
            "--proxy-mode --force -s mlorch-ba7816bf8f01cfea" in cli.tunnels[1].config
        )
    finally:
        p.disconnect(ENDPOINT)
    p.disconnect(ENDPOINT)
    assert all(t.code == 0 and not t.path.exists() for t in cli.tunnels)


def test_missing_session_cannot_auto_create_vm(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    lease = cli.provider.acquire("abc", HardwareRequirement())
    cli.sessions = EMPTY
    for key in (lease.lease_id, "mlorch-ba7816bf8f01cfea"):
        with pytest.raises(ConnectionError, match="No active local"):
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
    with pytest.raises(ConnectionError):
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
    *args, python, dash = cli.calls[-1]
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
    assert cli.timeout == 17 and (python, dash) == ("python3", "-")
    assert all(danger not in arg for arg in cli.calls[-1])
    script = cli.stdin
    payload = ast.literal_eval(
        script.splitlines()[1].removeprefix("cmd,env,cwd=json.loads(")[:-1]
    )
    cmd, env, cwd = json.loads(payload)
    assert (
        env.pop("ML_ORCH_RUNTIME_TOKEN")
        == p.runtime_client_options("demo")["auth_token"]
    )
    assert [cmd, env, cwd] == [list(config.command), {"X": danger}, "/work dir"]
    compile(script, "bootstrap", "exec")
    assert "start_new_session=True" in script and "stdin=subprocess.DEVNULL" in script


def test_self_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    environ = tmp_path / "environ"
    assert discover_tbe_runtime_addr(environ) is None
    environ.write_bytes(b"NOT_TBE_RUNTIME_ADDR=x\0")
    assert not colab_self_release(environ)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            requests.append(self.path)
            self.send_response(200 if len(requests) == 1 else 302)
            self.send_header("Location", "/redirected")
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


def test_restart_inventory(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    p = cli.provider
    cli.sessions = f"[colab] Pruned stale m-s-old\n{EMPTY}\n"
    assert p.list() == []
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: L4\n[?] m-s-other | Hardware: CPU"
    assert p.inspect("missing").state is State.UNKNOWN
    assert p.inspect("m-s-gone").state is State.ABSENT
    with pytest.raises(ConnectionError):
        p.release("missing")
    assert p.list()[0].gpu_ids == ("0",)
    assert p.inspect(ENDPOINT).gpu_info[0].model == "L4"
    fresh = ColabProvider(runner=cli.run, colab_bin=BINARY)
    assert fresh.release(ENDPOINT)
    assert cli.calls[-1][-1] == "demo"
    assert fresh.release("m-s-other")
    assert cli.calls[-1][-1] == "m-s-other"
    with pytest.raises(ValueError):
        fresh.release("-invalid")


def test_stop_miss(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT}"
    cli.stop_miss = "active"
    with pytest.raises(ConnectionError, match="lease still active"):
        cli.provider.release(ENDPOINT)
    assert cli.calls[-1][1] == "sessions"
    cli.stop_miss = "gone"
    assert cli.provider.release("demo")
    assert cli.calls[-1][1] == "sessions"


def test_reconcile(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    request = "same-prefix-123/one"
    cli.provider.acquire(request, HardwareRequirement())
    fresh = ColabProvider(runner=cli.run, colab_bin=BINARY)
    lease = fresh.reconcile(request)
    assert (lease.lease_id, lease.request_id, lease.gpu_ids) == (
        ENDPOINT,
        request,
        ("0",),
    )
    with pytest.raises(AllocationAmbiguousError):
        fresh.reconcile("same-prefix-123/two")
    cli.sessions = f"[?] {ENDPOINT}"
    assert fresh.inspect("same-prefix").state is State.UNKNOWN
    assert fresh.inspect(cli.calls[0][3]).state is State.RUNNING
    with pytest.raises(AllocationAmbiguousError):
        fresh.reconcile(request)


@pytest.mark.parametrize(
    ("product", "flag"),
    [
        ("Tesla T4", "T4"),
        ("NVIDIA L4", "L4"),
        ("g4", "G4"),
        ("NVIDIA A100-SXM4-40GB", "A100"),
        ("NVIDIA H100 80GB HBM3", "H100"),
    ],
)
def test_products(tmp_path: Path, product: str, flag: str) -> None:
    cli = FakeCLI(tmp_path)
    cli.provider.acquire("abc", HardwareRequirement(gpu_model=product))
    assert cli.calls[-1][-2:] == ["--gpu", flag]


@pytest.mark.parametrize("product", ["CPU", "A100 H100", "T40", "L4L4"])
def test_bad_products(product: str) -> None:
    with pytest.raises(HardwareIncompatibleError):
        ColabProvider().estimate_rate_per_hour(HardwareRequirement(gpu_model=product))


def test_connect_errors_and_aliases(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT}"
    p = cli.provider
    for a, b in [("demo", ENDPOINT), (ENDPOINT, "demo")]:
        p.connect(a, 8080)
        p.disconnect(b)
        assert not cli.tunnels[-1].path.exists()
    with pytest.raises(ValueError):
        p.connect("demo", True)
    cli.ssh_error = "SSH refused"
    with pytest.raises(ConnectionError):
        p.connect("demo", 8080)
    cli.error = "offline"
    with pytest.raises(ConnectionError):
        p.connect("demo", 8080)
    with (
        patch.object(
            p, "_runner", side_effect=subprocess.TimeoutExpired("sessions", 1)
        ),
        pytest.raises(ConnectionError),
    ):
        p.connect("demo", 8080)
    for path in ("", "x\0", "x\x1f", "x\x7f"):
        with pytest.raises(ValueError):
            _quoted(path)


def test_stdin_errors(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    secret = "private-token"
    config = NodeBootstrapConfig(("python3",), {"TOKEN": secret})
    for error in (
        subprocess.TimeoutExpired(secret, 1),
        subprocess.CalledProcessError(1, secret),
        RuntimeError(secret),
        CommandResult(1, stderr=secret),
    ):
        with patch.object(
            cli.provider,
            "_runner",
            side_effect=[CommandResult(0, f"[demo] {ENDPOINT}"), error],
        ) as runner:
            with pytest.raises(RuntimeError) as exc:
                cli.provider.bootstrap("demo", config)
            assert secret not in str(exc.value) and exc.value.__context__ is None
            argv, _, script = runner.call_args.args
            assert secret not in str(argv) and secret in script
    with patch("subprocess.run") as run:
        _run(["python3", "-"], 2, secret)
        assert run.call_args.kwargs["input"] == secret


@pytest.mark.parametrize(
    "addr",
    [
        "169.254.169.254:80",
        "example.com:80",
        "8.8.8.8:443",
        "127.0.0.1:0",
        "10.0.0.1:65536",
        "::1:80",
        "10.1.2.3:+80",
    ],
)
def test_bad_addresses(tmp_path: Path, addr: str) -> None:
    env = tmp_path / "env"
    env.write_bytes(f"TBE_RUNTIME_ADDR={addr}".encode())
    with patch("ml_orch.providers.compute.colab.build_opener") as opener:
        assert not colab_self_release(env)
        opener.assert_not_called()


def test_callback() -> None:
    with patch(
        "ml_orch.providers.compute.colab.colab_self_release", side_effect=[False, True]
    ):
        with pytest.raises(RuntimeError, match="Colab self-release failed"):
            colab_self_release_or_raise(object())
        colab_self_release_or_raise()


def test_node(tmp_path: Path) -> None:
    from ml_orch.contracts.storage import StorageProxyPolicy
    from ml_orch.node.storage_proxy import StorageProxyCore
    from ml_orch.providers.storage.gdrive import GoogleDriveBackend

    policy = StorageProxyPolicy(
        "gdrive",
        "{attempt_id}",
        (str(tmp_path),),
        "tracks/{track_id}/attempts/{attempt_id}",
    )
    raw = json.dumps(
        {"client_id": "id", "client_secret": "secret", "refresh_token": "token"}
    )
    cfg = colab_node_bootstrap_config(
        root_folder_id="folder", policy=policy, credentials_json=raw
    )
    assert "secret" not in str(cfg.command)
    with (
        patch.dict(
            os.environ, cfg.env, ML_ORCH_ATTEMPT_ID="attempt", ML_ORCH_TRACK_ID="test"
        ),
        patch("ml_orch.node.runtime_service.RuntimeService") as service,
    ):
        run_colab_node()
        assert "ML_ORCH_DRIVE_JSON" not in os.environ
        proxy = service.call_args.args[1]
        assert isinstance(proxy, StorageProxyCore) and isinstance(
            proxy.backend, GoogleDriveBackend
        )
        assert proxy.policy.active_attempt_id == "attempt"
        assert proxy.policy.remote_write_prefix == "tracks/test/attempts/attempt"
        assert service.call_args.kwargs["supports_self_release"]
        assert service.call_args.kwargs["on_terminal"] is colab_self_release_or_raise
        service.return_value.http_server.assert_called_once_with(port=18080)
        service.return_value.close.assert_called_once()
    path = tmp_path / "credentials"
    path.write_text(raw)
    cfg = colab_node_bootstrap_config(
        root_folder_id="folder", policy=policy, credentials_file=path
    )
    path.chmod(0o644)
    with (
        patch.dict(
            os.environ, cfg.env, ML_ORCH_ATTEMPT_ID="attempt", ML_ORCH_TRACK_ID="test"
        ),
        pytest.raises(PermissionError),
    ):
        run_colab_node()
    if os.name == "posix":
        path.chmod(0o600)
        with (
            patch.dict(
                os.environ,
                cfg.env,
                ML_ORCH_ATTEMPT_ID="attempt",
                ML_ORCH_TRACK_ID="test",
            ),
            patch("ml_orch.node.runtime_service.RuntimeService"),
        ):
            run_colab_node()
            assert not path.exists()


def test_bad_usage(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    for field in ("1393.83", "0.00"):
        cli.usage = USAGE.replace(field, "1..2")
        with pytest.raises(RuntimeError):
            cli.provider.get_billing()


def test_tunnel_timeout_cleanup(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT}"
    provider = ColabProvider(
        runner=cli.run,
        spawner=cli.spawn,
        colab_bin=BINARY,
        key_path=cli.key,
        timeout_s=0,
    )
    with pytest.raises(ConnectionError, match="did not become ready"):
        provider.connect("demo", 8080)
    assert cli.tunnels[0].code == 0 and not cli.tunnels[0].path.exists()


def test_anonymous_stop_with_cached_alias(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.provider.acquire("abc", HardwareRequirement())
    alias = cli.calls[0][3]
    cli.sessions = f"[?] {ENDPOINT}"
    assert cli.provider.release(alias)
    assert cli.calls[-1] == [BINARY, "stop", "-s", ENDPOINT]
    cli.sessions = f"[?] {ENDPOINT}"
    assert cli.provider.inspect(alias).state is State.UNKNOWN


def test_fresh_endpoint_with_name_only_inventory_is_unknown(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = "mlorch-abcdef0123456789"
    fresh = ColabProvider(
        runner=cli.run, spawner=cli.spawn, colab_bin=BINARY, key_path=cli.key
    )
    assert fresh.inspect(ENDPOINT).state is State.UNKNOWN
    with pytest.raises(ConnectionError, match="Name-only Colab session"):
        fresh.release(ENDPOINT)


def test_self_release_rejects_non_rfc1918_and_bootstrap_uses_posix_paths(
    tmp_path: Path,
) -> None:
    from ml_orch.contracts.storage import StorageProxyPolicy

    for bad in (
        "0.0.0.0:8011",
        "192.0.2.1:8011",
        "240.0.0.1:8011",
        "169.254.169.254:80",
    ):
        env_file = tmp_path / "environ"
        env_file.write_bytes(f"TBE_RUNTIME_ADDR={bad}\0".encode())
        assert not colab_self_release(env_file)

    policy = StorageProxyPolicy(
        "gdrive", "{attempt_id}", ("/content/work",), "tracks/x"
    )
    cfg = colab_node_bootstrap_config(
        root_folder_id="folder",
        policy=policy,
        credentials_file=Path("/tmp/creds.json"),
        state_dir=Path("/content/ml-orch"),
        port=8080,
    )
    assert cfg.env["ML_ORCH_STATE_DIR"] == "/content/ml-orch"
    assert cfg.env["ML_ORCH_DRIVE_FILE"] == "/tmp/creds.json"
    for bad_port in (0, 65536, True):
        with pytest.raises(ValueError, match="invalid port"):
            colab_node_bootstrap_config(
                root_folder_id="folder",
                policy=policy,
                credentials_json="{}",
                port=bad_port,
            )


def test_recycle_script_and_single_use_credentials(tmp_path: Path) -> None:
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU"
    cli.provider.connect("demo", 8080)
    cli.provider.recycle("demo", NodeBootstrapConfig(("true",)))
    assert cli.tunnels[0].code is not None
    assert cli.calls[-1][1:5] == ["ssh", "-s", "demo", "--force"]
    assert all(call[1] != "stop" for call in cli.calls)
    compile(cli.stdin, "recycle", "exec")
    assert "ML_ORCH_LEASE_TAG" in cli.stdin and "ML_ORCH_IDLE_GUARD" in cli.stdin
    assert "begin_rotation" in cli.stdin and "/unassign" not in cli.stdin
    with pytest.raises(UnsupportedCapabilityError):
        cli.provider.recycle(
            "demo",
            NodeBootstrapConfig(("true",), {"ML_ORCH_DRIVE_FILE": "credentials"}),
        )


def test_deferred_node(tmp_path: Path) -> None:
    from ml_orch.contracts.storage import StorageProxyPolicy

    policy = StorageProxyPolicy(
        "gdrive",
        "{attempt_id}",
        (str(tmp_path),),
        "tracks/{track_id}/attempts/{attempt_id}",
        ("inputs", "tracks/{track_id}"),
    )
    cfg = colab_node_bootstrap_config(
        root_folder_id="folder",
        policy=policy,
        state_dir=tmp_path,
        credentials_json=json.dumps(
            {"client_id": "id", "client_secret": "secret", "refresh_token": "token"}
        ),
    )
    with (
        patch.dict(
            os.environ,
            {**cfg.env, "ML_ORCH_LEASE_EPOCH": "2", "ML_ORCH_HANDOFF_TOKEN": "new"},
        ),
        patch("ml_orch.node.runtime_service.RuntimeService") as service,
    ):
        for key in (
            "ML_ORCH_ATTEMPT_ID",
            "ML_ORCH_TRACK_ID",
            "ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S",
        ):
            os.environ.pop(key, None)
        run_colab_node()
        assert service.call_args.kwargs["expected_attempt_id"] is None
        assert service.call_args.kwargs["lease_epoch"] == 2
        assert (
            service.call_args.args[1].input_cache.root == tmp_path / "cache" / "inputs"
        )


def test_remote_rotation_preserves_guard_and_cache(tmp_path: Path) -> None:
    import sys
    from unittest.mock import Mock

    from ml_orch.node.idle_guard import IdleGuard
    from ml_orch.providers.compute.colab import _RECYCLE

    root = tmp_path / "state"
    guard = IdleGuard(root / "guard", "demo")
    deadline = guard.arm(0, 60)
    cache = root / "cache"
    cache.mkdir()
    old = root / ("a" * 32)
    old.mkdir()
    (root / "runtime_wal.json").touch()
    proc = tmp_path / "proc"
    tag = b"ML_ORCH_LEASE_TAG=demo"
    for pid, parent, env in [
        (1, 0, tag),
        (2, 1, tag),
        (3, 2, tag),
        (4, 1, tag),
        (5, 4, b""),
        (6, 4, tag + b"\0ML_ORCH_IDLE_GUARD=demo"),
        (7, 1, b"ML_ORCH_LEASE_TAG=foreign"),
    ]:
        folder = proc / str(pid)
        folder.mkdir(parents=True)
        (folder / "stat").write_text(f"{pid} (test) S {parent}")
        (folder / "environ").write_bytes(env)
    fake = Mock()
    fake.getpid.return_value = 3
    fake.getppid.return_value = 2

    def terminate(pid: int, sig: int) -> None:
        (proc / str(pid) / "stat").unlink()

    fake.kill.side_effect = terminate
    script = (
        _RECYCLE.replace('Path("/proc")', "proc")
        .replace('Path("/tmp/ml-orch-node.log")', 'root/"log"')
        .replace('Path("/dev/nvidia0")', '(root/"gpu")')
    )
    namespace: dict[str, object] = {
        "env": {
            "ML_ORCH_STATE_DIR": str(root),
            "ML_ORCH_LEASE_TAG": "demo",
            "ML_ORCH_LEASE_EPOCH": "1",
        },
        "proc": proc,
        "os": fake,
        "sys": sys,
    }
    with patch.dict(
        sys.modules,
        {"fcntl": Mock(LOCK_EX=2, LOCK_NB=4), "signal": Mock(SIGTERM=15, SIGKILL=9)},
    ):
        if sys.platform == "win32":
            # Windows prohibits unlink while the mocked POSIX lock handles are open.
            script = script.replace("locks.append(lock)", "lock.close()")
        exec(script, namespace)  # noqa: S102 - exercise local provider source with fake /proc

    assert {call.args[0] for call in fake.kill.call_args_list} == {4, 5}
    assert (
        not old.exists() and not (root / "runtime_wal.json").exists() and cache.exists()
    )
    assert guard.arm(1, 1000) == deadline


@pytest.mark.parametrize(
    ("gpu", "endpoint"),
    [
        ("T4", "gpu-t4-s-abc123def"),
        ("L4", "gpu-l4-s-xyz789uvw"),
        ("A100", "gpu-a100-s-0123abcd"),
        (None, "tpu-v5e1-s-9988ffee"),
    ],
)
def test_gpu_and_tpu_endpoint_parsing(
    tmp_path: Path, gpu: str | None, endpoint: str
) -> None:
    cli = FakeCLI(tmp_path)

    def run_gpu(
        argv: list[str], timeout: float, input_text: str | None = None
    ) -> CommandResult:
        cli.calls.append(argv)
        if argv[1] == "new":
            cli.sessions = (
                f"[{argv[3]}] {endpoint} | Hardware: {gpu or 'TPU'} | Shape: STANDARD"
            )
            return CommandResult(0, f"{endpoint}\n[colab] Session READY.")
        if argv[1] == "sessions":
            return CommandResult(0, cli.sessions)
        if argv[1] == "stop":
            cli.sessions = EMPTY
            return CommandResult(0)
        return CommandResult(0)

    provider = ColabProvider(
        account_id="research",
        runner=run_gpu,
        spawner=cli.spawn,
        key_path=cli.key,
        colab_bin=BINARY,
    )
    hw = HardwareRequirement(gpu_count=1 if gpu else 0, gpu_model=gpu)
    lease = provider.acquire("req-gpu", hw)
    assert lease.lease_id == endpoint
    assert provider.inspect(lease.lease_id).state is State.RUNNING
    # Fresh provider with name-only inventory must treat GPU/TPU endpoint as UNKNOWN, not ABSENT.
    cli.sessions = "mlorch-abcdef0123456789"
    fresh = ColabProvider(
        account_id="research",
        runner=run_gpu,
        spawner=cli.spawn,
        key_path=cli.key,
        colab_bin=BINARY,
    )
    assert fresh.inspect(endpoint).state is State.UNKNOWN
    cli.sessions = f"[{provider._sessions[endpoint]}] {endpoint} | Hardware: {gpu or 'TPU'} | Shape: STANDARD"
    assert provider.release(lease.lease_id)
    assert provider.inspect(lease.lease_id).state is State.ABSENT


def test_colab_node_template_allowlist_and_cuda_ld_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml_orch.contracts.storage import StorageProxyPolicy

    policy = StorageProxyPolicy(
        "gdrive",
        "{attempt_id}",
        (str(tmp_path / ".idle"),),
        "tracks/{track_id}/attempts/{attempt_id}",
    )
    raw = json.dumps(
        {"client_id": "id", "client_secret": "secret", "refresh_token": "token"}
    )
    cfg = colab_node_bootstrap_config(
        root_folder_id="folder",
        policy=policy,
        credentials_json=raw,
        state_dir=tmp_path,
    )
    assert cfg.env["ML_ORCH_PORT"] == "18080"
    real_is_dir = Path.is_dir

    def fake_is_dir(self: Path) -> bool:
        if self == Path("/usr/lib64-nvidia"):
            return True
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    with (
        patch.dict(
            os.environ,
            {
                **cfg.env,
                "ML_ORCH_ATTEMPT_ID": "att1",
                "ML_ORCH_TRACK_ID": "trk1",
                "LD_LIBRARY_PATH": "/usr/local/lib",
            },
        ),
        patch("ml_orch.node.runtime_service.RuntimeService") as service,
    ):
        run_colab_node()
        proxy = service.call_args.args[1]
        assert str((tmp_path / "att1").resolve()) in proxy.policy.local_path_allowlist
        assert os.environ["LD_LIBRARY_PATH"].startswith("/usr/lib64-nvidia:")


@pytest.mark.parametrize(
    "detail",
    [
        "[colab] Allocation refused (precondition failed). This can mean too many active sessions.",
        "HTTP 503: capacity unavailable",
        "HTTP 412 Precondition Failed",
        "HTTP 429: too many requests",
        "insufficient compute units",
    ],
)
def test_acquire_definitive_refusal_raises_target_unavailable(
    tmp_path: Path, detail: str
) -> None:
    cli = FakeCLI(tmp_path)
    cli.error = detail
    with pytest.raises(TargetUnavailableError):
        cli.provider.acquire("req-refused", HardwareRequirement(gpu_model="L4"))


@pytest.mark.parametrize(
    "exc",
    [
        OSError("connection reset"),
        subprocess.TimeoutExpired(["colab", "new"], 60),
    ],
)
def test_acquire_ambiguous_errors_stay_ambiguous(
    tmp_path: Path, exc: BaseException
) -> None:
    cli = FakeCLI(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> CommandResult:
        raise exc

    provider = ColabProvider(
        account_id="research",
        runner=boom,
        spawner=cli.spawn,
        key_path=cli.key,
        colab_bin=BINARY,
    )
    with pytest.raises(AllocationAmbiguousError):
        provider.acquire("req-ambig", HardwareRequirement(gpu_model="L4"))


def test_bundle_cold_warm_and_missing(tmp_path: Path) -> None:
    import sys

    from ml_orch.bootstrap.pyz import bundle_chunks, get_runtime_bundle
    from ml_orch.node.idle_guard import IdleGuard

    bundle = get_runtime_bundle()
    chunk = bundle_chunks(bundle)[0]
    root = tmp_path.resolve() / "state"
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU"
    scripts = []
    results = []

    def run(
        argv: list[str], timeout: float, input_text: str | None = None
    ) -> CommandResult:
        if argv[1] != "ssh":
            return cli.run(argv, timeout, input_text)
        assert input_text and chunk not in " ".join(argv)
        scripts.append(input_text)
        # Run the actual stdin script through rotation, without touching host processes.
        script = input_text.split("private_dir = tempfile.mkdtemp")[0]
        script = (
            script.replace('Path("/proc")', '(root/"fakeproc")')
            .replace('Path("/dev/nvidia0")', '(root/"gpu")')
            .replace('Path("/tmp/ml-orch-node.log")', '(root/"log")')
        )
        if os.name == "nt":
            script = (
                "import sys,types,signal\nsignal.SIGKILL=9\nsys.modules['fcntl']=types.SimpleNamespace("
                "LOCK_EX=2,LOCK_NB=4,flock=lambda *a:None)\n"
                + script.replace("locks.append(lock)", "lock.close()")
            )
        script += """
assert sys.path[0] == env["PYTHONPATH"].split(os.pathsep)[0]
assert env["ML_ORCH_RUNTIME_BUNDLE_SHA256"] == digest
assert Path(bundle_path).exists()
if "IdleGuard" in globals():
    assert sys.modules[IdleGuard.__module__].__file__.startswith(bundle_path)
"""
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-"],
            input=script,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            check=False,
        )
        if len(results) < 4:
            assert result.returncode in (0, 43), result.stderr
        results.append(result.returncode)
        return CommandResult(result.returncode)

    provider = ColabProvider(runner=run, key_path=cli.key, colab_bin=BINARY)
    cfg = NodeBootstrapConfig(
        ("python3", "-m", "ml_orch.providers.compute.colab"),
        {"ML_ORCH_STATE_DIR": str(root)},
    )
    provider.bootstrap("demo", cfg)
    assert results == [0] and chunk in scripts[0]
    target = root / "runtime" / f"ml_orch-{bundle.sha256[:16]}.pyz"
    assert target.read_bytes() == bundle.data and not target.stat().st_mode & 0o222
    guard = IdleGuard(root / "guard", "demo")
    guard.arm(0, 120)
    provider.recycle("demo", cfg)
    assert results == [0, 0] and chunk not in scripts[-1]
    assert json.loads(guard.path.read_bytes())["phase"] == "ROTATING"
    target.chmod(0o600)
    target.unlink()
    provider.recycle("demo", cfg)
    assert results == [0, 0, 43, 0]
    assert chunk not in scripts[-2] and chunk in scripts[-1]
    target.chmod(0o600)
    target.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="recycle failed"):
        provider.recycle("demo", cfg)
    assert results[-1] == 1 and len(scripts) == 5


def test_runtime_credentials_and_recycle(tmp_path):
    cli = FakeCLI(tmp_path)
    cli.sessions = f"[demo] {ENDPOINT} | Hardware: CPU"
    p = cli.provider
    cfg = NodeBootstrapConfig(("python3", "-m", "ml_orch.node.runtime_service"))
    p.bootstrap("demo", cfg)
    opts = ColabProvider(account_id="research").runtime_client_options("demo")
    assert len(opts["auth_token"]) == 48 and len(opts["expected_bundle_sha256"]) == 64
    assert opts["auth_token"] not in str(cli.calls)
    assert opts["auth_token"] not in p.redactor.text(opts["auth_token"])
    assert "O_NOFOLLOW" in cli.stdin and "tempfile.mkdtemp" in cli.stdin
    assert "cmd = bundle_command(" in cli.stdin
    if os.name == "posix":
        assert p._metadata("demo").stat().st_mode & 0o777 == 0o600
    p.recycle("demo", cfg)
    new = p.runtime_client_options("demo")
    assert new["auth_token"] != opts["auth_token"]
    assert new["expected_bundle_sha256"] == opts["expected_bundle_sha256"]


def test_paid_zero_and_refusal(tmp_path):
    with pytest.raises(ValueError):
        ColabProvider(rates={"T4": 0})
    cli = FakeCLI(tmp_path)
    cli.error = "quota exceeded Authorization: Basic abcdefgh"
    with pytest.raises(TargetUnavailableError) as exc:
        cli.provider.acquire("req", HardwareRequirement())
    assert "abcdefgh" not in str(exc.value)
