"""End-to-end multi-target integration tests combining real Stage 3 adapters in LocalControlService."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any
from urllib.parse import parse_qs, urlsplit

import pytest

from ml_orch.contracts.compute import GPUInfo, HardwareRequirement, NodeBootstrapConfig
from ml_orch.contracts.enums import (
    AttemptState,
    BillingUnit,
    IsolationMode,
    LeaseState,
    ObjectPackaging,
    TargetState,
)
from ml_orch.contracts.errors import (
    HardwareIncompatibleError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import StorageProxyPolicy
from ml_orch.core.local_service import LocalControlService
from ml_orch.core.targets import ExecutionTarget
from ml_orch.node.runtime_service import RuntimeService
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.compute.colab import ColabProvider, CommandResult
from ml_orch.providers.compute.lab_ssh import LabHostConfig, LabSSHProvider
from ml_orch.providers.storage.gdrive import GoogleDriveBackend, GoogleDriveCredentials
from ml_orch.providers.storage.local_dir import LocalDirBackend


def _spec(
    hw: HardwareRequirement,
    *,
    code_sha256: str = "a" * 64,
    entrypoint: tuple[str, ...] | None = None,
) -> ExperimentSpec:
    return ExperimentSpec(
        code_sha256=code_sha256,
        dataset_version="ds-v1",
        split_version="split-v1",
        hyperparameters={"lr": 1e-3},
        seed=42,
        dependency_lock_sha256="b" * 64,
        precision="fp16",
        initial_weights_sha256=None,
        entrypoint=entrypoint or (sys.executable, "train.py"),
        hardware=hw,
    )


def _policy() -> ExperimentPolicy:
    return ExperimentPolicy(
        heartbeat_timeout_s=30,
        authorized_duration_s=120,
        hard_deadline_s=180,
    )


class _LoopbackDrive:
    """Minimal Drive v3 loopback server for end-to-end integration tests."""

    def __init__(self, folder_id: str = "drive-folder-001") -> None:
        self.folder_id = folder_id
        self.files: dict[str, dict[str, Any]] = {}
        self.media: dict[str, bytes] = {}
        self.pending: dict[str, dict[str, Any]] = {}
        self.counter = 0
        self.url = ""
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _LoopbackDrive:
        drive = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def _send(self, code: int, body: object = b"", **headers: str) -> None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def handle_all(self) -> None:
                parsed = urlsplit(self.path)
                params = parse_qs(parsed.query)
                path = parsed.path
                key = path.rsplit("/", 1)[-1]
                length = int(self.headers.get("Content-Length", "0"))
                data = self.rfile.read(length) if length else b""

                if path == "/drive/v3/files/generateIds":
                    drive.counter += 1
                    self._send(
                        200, {"ids": [f"drv-{drive.counter}-{i}" for i in range(10)]}
                    )
                    return
                if path == "/upload/drive/v3/files" and self.command == "POST":
                    item = json.loads(data)
                    drive.counter += 1
                    oid = item.setdefault("id", f"auto-{drive.counter}")
                    if oid in drive.files:
                        self._send(409)
                        return
                    drive.pending[oid] = item
                    drive.media[oid] = b""
                    self._send(200, Location=f"{drive.url}/session/{oid}")
                    return
                if path.startswith("/session/") and self.command == "PUT":
                    drive.media[key] += data
                    item = drive.pending.pop(key)
                    item.update(
                        size=str(len(drive.media[key])),
                        sha256Checksum=hashlib.sha256(drive.media[key]).hexdigest(),
                        trashed=False,
                    )
                    drive.files[key] = item
                    self._send(200, item)
                    return
                if path == "/drive/v3/files" and self.command == "GET":
                    self._send(
                        200,
                        {"files": list(drive.files.values()), "incompleteSearch": False},
                    )
                    return
                if not path.startswith("/drive/v3/files/") or key not in drive.files:
                    self._send(404)
                    return
                if self.command == "DELETE":
                    drive.files.pop(key, None)
                    drive.media.pop(key, None)
                    self._send(204)
                elif params.get("alt") == ["media"]:
                    self._send(200, drive.media[key])
                else:
                    self._send(200, drive.files[key])

            do_GET = do_POST = do_PUT = do_DELETE = handle_all

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def backend(self) -> GoogleDriveBackend:
        creds = GoogleDriveCredentials(
            "client-id",
            "client-secret",
            "refresh-tok",
            "access-tok",
            time.time() + 3600,
            token_uri=self.url + "/token",
        )
        return GoogleDriveBackend(
            creds,
            self.folder_id,
            api_base=self.url + "/drive/v3",
            upload_base=self.url + "/upload/drive/v3",
            max_retries=1,
            base_backoff_s=0.0,
        )


def _make_code_tar(tmp_path: Path, script_body: str) -> Path:
    train_py = tmp_path / "train.py"
    train_py.write_text(script_body, encoding="utf-8")
    code_tar = tmp_path / "code.tar"
    with tarfile.open(code_tar, "w") as tf:
        tf.add(train_py, arcname="train.py")
    return code_tar


class _FakeTunnel:
    def __init__(self, target_port: int, local_port: int) -> None:
        self._alive = True
        self._stop = threading.Event()
        # Lightweight TCP forwarder from local_port -> target_port
        import socket

        self._srv = socket.socket()
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", local_port))
        self._srv.listen(16)
        self._srv.settimeout(0.05)

        def _relay(src: socket.socket, dst: socket.socket) -> None:
            try:
                while chunk := src.recv(65536):
                    dst.sendall(chunk)
            except OSError:
                pass
            finally:
                for sock in (src, dst):
                    try:
                        sock.close()
                    except OSError:
                        pass

        def _accept() -> None:
            while not self._stop.is_set():
                try:
                    client, _ = self._srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    remote = socket.create_connection(("127.0.0.1", target_port), timeout=2)
                except OSError:
                    client.close()
                    continue
                threading.Thread(target=_relay, args=(client, remote), daemon=True).start()
                threading.Thread(target=_relay, args=(remote, client), daemon=True).start()

        self._thread = threading.Thread(target=_accept, daemon=True)
        self._thread.start()

    def poll(self) -> int | None:
        return None if self._alive else 0

    def terminate(self) -> None:
        self._alive = False
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        self.terminate()
        self._thread.join(timeout=timeout or 2)
        return 0


def test_local_control_service_manages_colab_gdrive_and_lab_ssh_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    def _fake_colab_runner(
        argv: list[str], timeout: float, input_text: str | None = None
    ) -> CommandResult:
        if argv[1] == "sessions":
            return CommandResult(0, "[colab] No active sessions found on server.\n")
        if argv[1] == "usage":
            return CommandResult(
                0,
                "Current balance: 500.00 compute units\n"
                "Usage rate: 0.00/hr\n"
                "Active assignments: 0\n",
            )
        raise AssertionError(f"Unexpected colab invocation: {argv}")

    with _LoopbackDrive() as drive:
        code_file = tmp_path / "dummy.bin"
        code_file.write_bytes(b"0123456789")
        gdrive = drive.backend()
        code_ref = gdrive.put_file(str(code_file), "inputs/code.tar")

        colab = ColabProvider(account_id="acct-alpha", runner=_fake_colab_runner)
        lab_host = LabHostConfig(
            name="545server4",
            hostname="172.27.87.34",
            user="sixfunny",
            port=22,
            fallback_hostname="106.15.239.166",
            fallback_port=2204,
        )
        lab = LabSSHProvider(lab_host)
        local_dir = LocalDirBackend(tmp_path / "lab_objects")

        svc = LocalControlService(
            require_grant_for_paid=False,
            state_dir=tmp_path / "control_state",
            targets=[
                ExecutionTarget("colab-gdrive", colab, gdrive),
                ExecutionTarget("lab-545s4", lab, local_dir),
            ],
            input_resolver=lambda _spec: (code_ref, (), None),
        )

        records = {rec.target_id: rec for rec in svc.list_targets()}
        assert set(records) == {"colab-gdrive", "lab-545s4"}

        c_rec = records["colab-gdrive"]
        assert c_rec.provider_name == "colab"
        assert c_rec.backend_name == "gdrive"
        assert c_rec.billing_unit is BillingUnit.CU
        assert c_rec.billing_scope == "colab:CU:acct-alpha"
        assert c_rec.provider_account_id == "acct-alpha"
        assert c_rec.storage_namespace_id == "gdrive:drive-folder-001"
        assert c_rec.state is TargetState.ACTIVE

        l_rec = records["lab-545s4"]
        assert l_rec.provider_name == "lab_ssh"
        assert l_rec.backend_name == "local_dir"
        assert l_rec.billing_unit is BillingUnit.NONE
        assert l_rec.billing_scope == "lab_ssh:NONE:sixfunny@172.27.87.34:22"
        assert l_rec.provider_account_id == "sixfunny@172.27.87.34:22"
        assert l_rec.storage_namespace_id.startswith("local_dir:")
        assert l_rec.state is TargetState.ACTIVE

        with pytest.raises(UnsupportedCapabilityError):
            svc.submit_experiment(
                _spec(
                    HardwareRequirement(gpu_count=1, requires_cgroup_v2_isolation=True),
                    code_sha256=code_ref.sha256,
                ),
                _policy(),
                target_id="colab-gdrive",
            )
        with pytest.raises(HardwareIncompatibleError):
            svc.submit_experiment(
                _spec(HardwareRequirement(gpu_count=2), code_sha256=code_ref.sha256),
                _policy(),
                target_id="colab-gdrive",
            )

        drained = svc.drain_target("lab-545s4")
        assert drained.state is TargetState.DRAINING
        svc.remove_target("lab-545s4")
        states = {rec.target_id: rec.state for rec in svc.list_targets()}
        assert states == {
            "colab-gdrive": TargetState.ACTIVE,
            "lab-545s4": TargetState.REMOVED,
        }


def test_colab_gdrive_end_to_end_gpu_model_restart_preemption_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    key = tmp_path / "id_ed25519"
    key.write_text("private", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA", encoding="utf-8")

    with _LoopbackDrive() as drive:
        gdrive = drive.backend()
        code_tar = _make_code_tar(
            tmp_path,
            """
import json, os, pathlib
(pathlib.Path(os.environ["JOB_CKPT"]) / "step_001.ckpt").write_bytes(b"ckpt-l4")
pathlib.Path(os.environ["JOB_PROGRESS_FILE"]).write_text(
    json.dumps({"global_step": 1, "epoch": 1, "metrics": {"loss": 0.1}})
)
pathlib.Path(os.environ["JOB_RESULT_FILE"]).write_text(
    json.dumps({"metrics": {"loss": 0.1}, "artifacts": []})
)
""",
        )
        code_ref = gdrive.put_file(
            str(code_tar), "inputs/code.tar", packaging=ObjectPackaging.TAR
        )

        # Real RuntimeService backed by loopback GoogleDriveBackend reporting NVIDIA L4
        class _DriveRuntime(RuntimeService):
            def _bind(self) -> None:
                super()._bind()
                self.proxy = StorageProxyCore(
                    gdrive,
                    StorageProxyPolicy(
                        "gdrive",
                        self.body.fence.attempt_id,
                        (str(self.work),),
                        self.prefix,
                        ("inputs", "tracks"),
                    ),
                )

        node_state = tmp_path / "node_state"
        initial_policy = StorageProxyPolicy("gdrive", "idle", (str(node_state),), "idle")
        runtime = _DriveRuntime(
            node_state,
            StorageProxyCore(gdrive, initial_policy),
            gpu_probe=lambda: (GPUInfo("0", "NVIDIA L4", 20 * 2**30, True),),
            isolation_mode=IsolationMode.SUBREAPER_PGID,
            supports_self_release=False,
        )
        http_srv = runtime.http_server("127.0.0.1", 0)
        node_port = http_srv.server_port
        http_thread = threading.Thread(
            target=http_srv.serve_forever, args=(0.01,), daemon=True
        )
        http_thread.start()

        # Stateful fake Colab CLI enforcing strict alias lookup on stop
        sessions: dict[str, tuple[str, str]] = {}  # endpoint -> (alias, gpu)
        stop_calls: list[str] = []
        bootstrap_argvs: list[list[str]] = []
        ep_seq = 0

        def _cli(
            argv: list[str], timeout: float, input_text: str | None = None
        ) -> CommandResult:
            nonlocal ep_seq
            cmd = argv[1]
            if cmd == "new":
                alias = argv[argv.index("-s") + 1]
                gpu = argv[argv.index("--gpu") + 1] if "--gpu" in argv else "CPU"
                ep_seq += 1
                ep = f"m-s-l4-{ep_seq}"
                sessions[ep] = (alias, gpu)
                return CommandResult(0, f"Endpoint: {ep}\n")
            if cmd == "sessions":
                if not sessions:
                    return CommandResult(0, "[colab] No active sessions found on server.\n")
                lines = [
                    f"[{alias}] {ep} | Hardware: {gpu}"
                    for ep, (alias, gpu) in sessions.items()
                ]
                return CommandResult(0, "\n".join(lines) + "\n")
            if cmd == "usage":
                return CommandResult(
                    0,
                    f"Current balance: 500.00 compute units\n"
                    f"Usage rate: {4.82 * len(sessions):.2f}/hr\n"
                    f"Active assignments: {len(sessions)}\n",
                )
            if cmd == "ssh":
                bootstrap_argvs.append(list(argv))
                assert input_text is not None
                return CommandResult(0, "")
            if cmd == "stop":
                target = argv[argv.index("-s") + 1]
                stop_calls.append(target)
                matched = [ep for ep, (al, _) in sessions.items() if al == target]
                if not matched:
                    return CommandResult(1, "", f"Session '{target}' not found.")
                sessions.pop(matched[0])
                return CommandResult(0, "")
            raise AssertionError(f"Unexpected argv: {argv}")

        def _spawn(argv: list[str], stderr: IO[bytes]) -> _FakeTunnel:
            forward = argv[argv.index("-L") + 1]
            local_port = int(forward.split(":")[1])
            remote_port = int(forward.split(":")[3])
            return _FakeTunnel(remote_port, local_port)

        try:
            colab1 = ColabProvider(
                account_id="acct-l4",
                bootstrap_mode="system_only",
                key_path=key,
                runner=_cli,
                spawner=_spawn,
            )
            state_dir = tmp_path / "control_state"
            svc1 = LocalControlService(
                require_grant_for_paid=False,
                state_dir=state_dir,
                targets=[
                    ExecutionTarget(
                        "colab-l4",
                        colab1,
                        gdrive,
                        remote_port=node_port,
                        bootstrap_config=NodeBootstrapConfig(
                            ("python3", "-m", "ml_orch.node.runtime_service"),
                            env={"TOP_SECRET": "do-not-leak-in-argv"},
                        ),
                    )
                ],
                input_resolver=lambda _spec: (code_ref, (), None),
            )
            track = svc1.submit_experiment(
                _spec(
                    HardwareRequirement(gpu_count=1, gpu_model="NVIDIA L4"),
                    code_sha256=code_ref.sha256,
                    entrypoint=(sys.executable, "train.py"),
                ),
                _policy(),
                target_id="colab-l4",
            )
            # Confirm secret never crossed CLI argv
            assert bootstrap_argvs
            assert all("do-not-leak-in-argv" not in " ".join(a) for a in bootstrap_argvs)

            # Wait for real RuntimeService job to finish & upload to Drive
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if runtime.state is AttemptState.SUCCEEDED:
                    break
                time.sleep(0.05)
            assert runtime.state is AttemptState.SUCCEEDED

            # Controller restart: fresh ColabProvider (empty _sessions/_models) + fresh Drive + fresh LocalControlService
            colab1.disconnect(next(iter(sessions)))
            colab2 = ColabProvider(
                account_id="acct-l4",
                bootstrap_mode="system_only",
                key_path=key,
                runner=_cli,
                spawner=_spawn,
            )
            svc2 = LocalControlService(
                require_grant_for_paid=False,
                state_dir=state_dir,
                targets=[
                    ExecutionTarget(
                        "colab-l4", colab2, drive.backend(), remote_port=node_port
                    )
                ],
                input_resolver=lambda _spec: (code_ref, (), None),
            )
            svc2.reconcile_all()  # adjudicates Drive manifests -> SUCCEEDED + RELEASE_PENDING
            svc2.reconcile_all()  # settles RELEASE_PENDING -> RELEASED via resolved alias stop
            final_track = svc2.get_experiment_state(track.track_id)
            assert final_track.attempt_state is AttemptState.SUCCEEDED
            assert final_track.lease_state is LeaseState.RELEASED
            # Post-restart release resolved m-s-l4-1 -> mlorch-... alias and stopped it cleanly!
            assert not sessions
            assert len(stop_calls) == 1 and stop_calls[0].startswith("mlorch-")
            assert final_track.resume_anchor is not None

            # Also verify Colab preemption during pending stop_experiment never crashes reconcile_all
            node_state2 = tmp_path / "node_state2"
            runtime2 = _DriveRuntime(
                node_state2,
                StorageProxyCore(
                    gdrive,
                    StorageProxyPolicy("gdrive", "idle", (str(node_state2),), "idle"),
                ),
                gpu_probe=lambda: (GPUInfo("0", "NVIDIA L4", 20 * 2**30, True),),
                isolation_mode=IsolationMode.SUBREAPER_PGID,
                supports_self_release=False,
            )
            http_srv2 = runtime2.http_server("127.0.0.1", 0)
            node_port2 = http_srv2.server_port
            http_thread2 = threading.Thread(
                target=http_srv2.serve_forever, args=(0.01,), daemon=True
            )
            http_thread2.start()
            try:
                svc2.add_target(
                    ExecutionTarget(
                        "colab-l4-preempt",
                        colab2,
                        drive.backend(),
                        remote_port=node_port2,
                    )
                )
                track2 = svc2.submit_experiment(
                    _spec(
                        HardwareRequirement(gpu_count=1, gpu_model="NVIDIA L4"),
                        code_sha256=code_ref.sha256,
                        entrypoint=(sys.executable, "-c", "import time; time.sleep(30)"),
                    ),
                    _policy(),
                    target_id="colab-l4-preempt",
                )
                assert track2.lease_id is not None
                colab2.disconnect(track2.lease_id)
                sessions.clear()  # Simulate Colab preemption!
                with pytest.raises(ConnectionError):
                    svc2.stop_experiment(track2.track_id)
                svc2.reconcile_all()
                svc2.reconcile_all()
                st2 = svc2.get_experiment_state(track2.track_id)
                assert st2.lease_state is LeaseState.RELEASED
                assert st2.attempt_state in (
                    AttemptState.LOST,
                    AttemptState.STOPPED,
                    AttemptState.FAILED,
                    AttemptState.SUCCEEDED,
                )
            finally:
                http_srv2.shutdown()
                http_srv2.server_close()
                http_thread2.join(timeout=5)
                runtime2.close()
        finally:
            http_srv.shutdown()
            http_srv.server_close()
            http_thread.join(timeout=5)
            runtime.close()


def test_lab_ssh_outage_during_pending_stop_and_colab_preemption_do_not_break_reconcile_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    local_dir = LocalDirBackend(tmp_path / "lab_objects")
    code_tar = _make_code_tar(
        tmp_path,
        """
import os, pathlib, sys, time
stop_file = pathlib.Path(os.environ["JOB_STOP_FILE"])
for _ in range(300):
    if stop_file.exists():
        sys.exit(75)
    time.sleep(0.05)
""",
    )
    code_ref = local_dir.put_file(
        str(code_tar), "inputs/code.tar", packaging=ObjectPackaging.TAR
    )

    # Real RuntimeService for Lab target
    node_state = tmp_path / "lab_node_state"

    class _LabRuntime(RuntimeService):
        def _bind(self) -> None:
            super()._bind()
            self.proxy = StorageProxyCore(
                local_dir,
                StorageProxyPolicy(
                    "local_dir",
                    self.body.fence.attempt_id,
                    (str(self.work),),
                    self.prefix,
                    ("inputs", "tracks"),
                ),
            )

    runtime = _LabRuntime(
        node_state,
        StorageProxyCore(
            local_dir,
            StorageProxyPolicy("local_dir", "idle", (str(node_state),), "idle"),
        ),
        isolation_mode=IsolationMode.CGROUP_V2,
    )
    http_srv = runtime.http_server("127.0.0.1", 0)
    node_port = http_srv.server_port
    http_thread = threading.Thread(
        target=http_srv.serve_forever, args=(0.01,), daemon=True
    )
    http_thread.start()

    # Simulated LabSSHProvider remote slot state with outage toggle
    ssh_down = False
    slots: dict[str, dict[str, Any]] = {}

    def _ssh_run(
        argv: list[str], source: str, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        if ssh_down:
            return subprocess.CompletedProcess(argv, 255, "", "ssh unreachable")
        # Extract q from the base64 preamble in source
        marker = 'base64.b64decode("'
        start = source.index(marker) + len(marker)
        end = source.index('")', start)
        import base64

        q = json.loads(base64.b64decode(source[start:end]))
        op = q["op"]
        if op == "list":
            return subprocess.CompletedProcess(argv, 0, json.dumps(list(slots.values())), "")
        if op == "acquire":
            for s in slots.values():
                if s["request_id"] == q["request"]:
                    return subprocess.CompletedProcess(argv, 0, json.dumps(s), "")
            lid = f"545s4:{len(slots) + 1:032x}"
            slot = {
                "lease_id": lid,
                "request_id": q["request"],
                "gpu_ids": [],
                "unit_name": None,
                "host": "545s4",
                "created_at_s": time.time(),
            }
            slots[lid] = slot
            return subprocess.CompletedProcess(argv, 0, json.dumps(slot), "")
        lid = q["lease"]
        if lid not in slots:
            return subprocess.CompletedProcess(argv, 0, "null", "")
        if op == "runtime_options":
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"auth_token": "fixture", "expected_bundle_sha256": None}), ""
            )
        if op == "exists":
            return subprocess.CompletedProcess(argv, 0, "true", "")
        if op == "bootstrap":
            return subprocess.CompletedProcess(argv, 0, "true", "")
        if op == "inspect":
            return subprocess.CompletedProcess(argv, 0, "[]", "")
        if op == "release":
            slots.pop(lid, None)
            return subprocess.CompletedProcess(argv, 0, "true", "")
        raise AssertionError(op)

    def _lab_spawn(argv: list[str]) -> Any:
        if ssh_down:
            raise OSError("ssh down")
        forward = argv[argv.index("-L") + 1]
        local_port = int(forward.split(":")[1])
        remote_port = int(forward.split(":")[3])
        return _FakeTunnel(remote_port, local_port)

    try:
        lab = LabSSHProvider(
            LabHostConfig("545s4", "172.27.87.34", "sixfunny"),
            ssh_runner=_ssh_run,
            tunnel_spawner=_lab_spawn,
        )
        svc = LocalControlService(
            require_grant_for_paid=False,
            state_dir=tmp_path / "control_state",
            targets=[
                ExecutionTarget(
                    "lab-545s4",
                    lab,
                    local_dir,
                    remote_port=node_port,
                    drain_timeout_s=2,
                )
            ],
            input_resolver=lambda _spec: (code_ref, (), None),
        )
        track = svc.submit_experiment(
            _spec(
                HardwareRequirement(gpu_count=0, requires_cgroup_v2_isolation=True),
                code_sha256=code_ref.sha256,
            ),
            _policy(),
            target_id="lab-545s4",
        )
        # Wait until workload is running
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and runtime.state is not AttemptState.RUNNING:
            time.sleep(0.05)

        # Simulate SSH outage right when user requests stop
        ssh_down = True
        lab.disconnect(track.lease_id or "")
        with pytest.raises(ConnectionError):
            svc.stop_experiment(track.track_id)
        # reconcile_all() MUST NOT crash or skip even while SSH is down
        svc.reconcile_all()
        assert svc.get_experiment_state(track.track_id).lease_state is not LeaseState.RELEASED

        # Restore SSH: reconcile_all() completes pending stop and releases lease
        ssh_down = False
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            svc.reconcile_all()
            st = svc.get_experiment_state(track.track_id)
            if st.lease_state is LeaseState.RELEASED and st.attempt_state is AttemptState.STOPPED:
                break
            time.sleep(0.1)
        final = svc.get_experiment_state(track.track_id)
        assert final.attempt_state is AttemptState.STOPPED
        assert final.lease_state is LeaseState.RELEASED
        assert not slots
        # Lease record is RELEASED
        assert all(
            l.state is LeaseState.RELEASED for l in svc.store.data.leases.values()
        )
    finally:
        http_srv.shutdown()
        http_srv.server_close()
        http_thread.join(timeout=5)
        runtime.close()
