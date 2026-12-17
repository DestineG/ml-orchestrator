"""Multi-target integration tests combining real Stage 3 adapter classes in LocalControlService."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ml_orch.contracts.compute import HardwareRequirement
from ml_orch.contracts.enums import BillingUnit, TargetState
from ml_orch.contracts.errors import (
    HardwareIncompatibleError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import ObjectRef
from ml_orch.core.local_service import LocalControlService
from ml_orch.core.targets import ExecutionTarget
from ml_orch.providers.compute.colab import ColabProvider, CommandResult
from ml_orch.providers.compute.lab_ssh import LabHostConfig, LabSSHProvider
from ml_orch.providers.storage.gdrive import GoogleDriveBackend, GoogleDriveCredentials
from ml_orch.providers.storage.local_dir import LocalDirBackend


def _spec(hw: HardwareRequirement) -> ExperimentSpec:
    return ExperimentSpec(
        code_sha256="a" * 64,
        dataset_version="ds-v1",
        split_version="split-v1",
        hyperparameters={"lr": 1e-3},
        seed=42,
        dependency_lock_sha256="b" * 64,
        precision="fp16",
        initial_weights_sha256=None,
        entrypoint=("python3", "train.py"),
        hardware=hw,
    )


def _policy() -> ExperimentPolicy:
    return ExperimentPolicy(
        heartbeat_timeout_s=30,
        authorized_duration_s=120,
        hard_deadline_s=180,
    )


def test_local_control_service_manages_colab_gdrive_and_lab_ssh_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class _DriveStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            payload = json.dumps(
                {
                    "id": "code-id",
                    "name": "code.tar",
                    "description": "inputs/code.tar",
                    "size": "10",
                    "sha256Checksum": "a" * 64,
                    "trashed": False,
                    "parents": ["drive-folder-001"],
                    "appProperties": {
                        "ml_orch_managed": "1",
                        "ml_orch_packaging": "file",
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def _fake_colab_runner(argv: list[str], timeout: float) -> CommandResult:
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

    with ThreadingHTTPServer(("127.0.0.1", 0), _DriveStub) as srv:
        url = f"http://127.0.0.1:{srv.server_port}"
        thread = threading.Thread(target=srv.serve_forever, args=(0.01,))
        thread.start()
        try:
            creds = GoogleDriveCredentials(
                "client-id",
                "client-secret",
                "refresh-tok",
                "access-tok",
                time.time() + 3600,
                token_uri=url + "/token",
            )
            colab = ColabProvider(account_id="acct-alpha", runner=_fake_colab_runner)
            gdrive = GoogleDriveBackend(
                creds,
                "drive-folder-001",
                api_base=url + "/drive/v3",
                upload_base=url + "/upload/drive/v3",
            )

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

            colab_target = ExecutionTarget("colab-gdrive", colab, gdrive)
            lab_target = ExecutionTarget("lab-545s4", lab, local_dir)

            code_ref = ObjectRef(
                "gdrive", "code-id", "inputs/code.tar", None, 10, "a" * 64
            )
            svc = LocalControlService(
                state_dir=tmp_path / "control_state",
                targets=[colab_target, lab_target],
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

            # Capability & hardware rejection routed natively per target
            with pytest.raises(UnsupportedCapabilityError):
                svc.submit_experiment(
                    _spec(
                        HardwareRequirement(
                            gpu_count=1, requires_cgroup_v2_isolation=True
                        )
                    ),
                    _policy(),
                    target_id="colab-gdrive",
                )
            with pytest.raises(HardwareIncompatibleError):
                svc.submit_experiment(
                    _spec(HardwareRequirement(gpu_count=2)),
                    _policy(),
                    target_id="colab-gdrive",
                )

            # Dynamic drain and remove target lifecycle
            drained = svc.drain_target("lab-545s4")
            assert drained.state is TargetState.DRAINING
            svc.remove_target("lab-545s4")
            states = {rec.target_id: rec.state for rec in svc.list_targets()}
            assert states == {
                "colab-gdrive": TargetState.ACTIVE,
                "lab-545s4": TargetState.REMOVED,
            }
        finally:
            srv.shutdown()
            thread.join()
