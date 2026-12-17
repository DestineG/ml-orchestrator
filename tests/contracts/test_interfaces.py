from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from importlib.metadata import requires
from pathlib import Path

import pytest

from ml_orch.contracts import Message
from ml_orch.contracts import compute as c
from ml_orch.contracts import errors as e
from ml_orch.contracts import storage as s
from ml_orch.contracts import workload as w
from ml_orch.contracts.enums import (
    AttemptState,
    BillingUnit,
    EventKind,
    LeaseState,
    ManifestKind,
    ResourceOwnership,
    StorageVisibility,
    TrustLevel,
)
from ml_orch.contracts.spec_policy import SemanticEvent, TrackState

REF = s.ObjectRef("backend", "id", "track://t/a/ckpt.1.pt", None, 42, "f" * 64)
DOC = s.ManifestDocument(
    "t", "a", 1, "l", 1, ManifestKind.CHECKPOINT, "a" * 64, 120, REF
)


def roundtrip(*messages: Message) -> None:
    for msg in messages:
        assert (
            type(msg).from_json(msg.to_json())
            == msg
            == type(msg).from_dict(msg.to_dict())
        )


def test_compute_profiles() -> None:
    colab = c.ComputeCapabilities(
        provider_name="colab",
        resource_ownership=ResourceOwnership.EPHEMERAL_OWNED,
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
        allocation=c.AllocationCapabilities(False, False, False, False),
    )
    lab = c.ComputeCapabilities(
        provider_name="lab_ssh",
        resource_ownership=ResourceOwnership.SHARED_RESERVED,
        preemptible=False,
        max_session_s=None,
        billing_unit=BillingUnit.NONE,
        supports_self_release=False,
        supports_native_deadline=False,
        supports_port_forward=True,
        max_concurrent_tunnels_per_lease=8,
        supports_cgroup_v2_isolation=True,
        supports_cgroup_v2_metrics=True,
        supports_subreaper=True,
        supports_negative_oom_adj=False,
        allocation=c.AllocationCapabilities(True, True, True, True),
    )
    roundtrip(
        colab,
        lab,
        c.HardwareRequirement(0),
        c.LeaseDescriptor("l", "req", "lab_ssh", lab.resource_ownership, ("0",)),
        c.LeaseInspection(
            "l", LeaseState.IDLE, 5, (c.GPUInfo("0", "RTX 4090", 24000000000, True),)
        ),
        c.BillingSnapshot(BillingUnit.CU, 1393.83, 0.08, 0, 1),
    )
    assert (
        type(lab).from_dict(lab.to_dict()).resource_ownership
        is ResourceOwnership.SHARED_RESERVED
    )
    with pytest.raises(ValueError):
        c.ComputeCapabilities.from_dict({**lab.to_dict(), "supports_self_release": 1})
    with pytest.raises(ValueError):
        c.LeaseInspection.from_dict(
            {"lease_id": "l", "state": "missing", "observed_at_s": 0}
        )


def test_storage_profile_and_ipc() -> None:
    drive = s.StorageCapabilities(
        backend_name="gdrive",
        visibility=StorageVisibility.REMOTE_DURABLE,
        supports_cas=False,
        supports_atomic_rename=False,
        allows_duplicate_names=True,
        supports_pregenerated_id=True,
        supports_resumable_upload=True,
        server_checksum_algo="sha256",
        daily_upload_limit_gb=750.0,
    )
    listing = s.ListResult((REF, replace(REF, object_id="other")), False)
    policy = s.StorageProxyPolicy(("/job",), "track://t/a/")
    assert policy.trust_level is TrustLevel.L0
    roundtrip(
        drive,
        listing,
        policy,
        s.UploadRequest("/job/file", REF.uri, REF.object_id),
        s.UploadResponse(REF),
        s.DownloadRequest(REF, "/job/file"),
        s.DownloadResponse("/job/file", REF.sha256),
        s.CommitManifestRequest(policy.remote_prefix, DOC),
        s.CommitManifestResponse(REF),
    )
    assert len(listing.require_complete()) == 2
    with pytest.raises(e.StorageIncompleteListError):
        replace(listing, incomplete_search=True).require_complete()
    with pytest.raises(ValueError):
        replace(REF, sha256="a" * 63)
    with pytest.raises(ValueError):
        replace(REF, size=-1)


def test_manifests() -> None:
    ok = replace(
        DOC,
        manifest_kind=ManifestKind.TERMINAL_SUCCEEDED,
        artifacts=(REF,),
        exit_code=0,
    )
    stop = replace(
        DOC,
        manifest_kind=ManifestKind.TERMINAL_STOPPED,
        resume_anchor=REF,
        exit_code=75,
    )
    failed = replace(
        DOC,
        manifest_kind=ManifestKind.TERMINAL_FAILED,
        error_signature="publish_failed",
        exit_code=0,
    )
    roundtrip(DOC, ok, stop, failed)
    for msg, key in (
        (DOC, "checkpoint_ref"),
        (ok, "artifacts"),
        (stop, "resume_anchor"),
        (failed, "error_signature"),
    ):
        data = msg.to_dict()
        del data[key]
        with pytest.raises(ValueError):
            type(msg).from_dict(data)
    with pytest.raises(ValueError):
        replace(stop, exit_code=0)


def test_workload(tmp_path: Path) -> None:
    env = w.WorkloadEnv(
        "out", "ckpt", "tmp", "stop", "progress", None, "a", 1, "d" * 64, "result"
    )
    assert env.to_env() == {
        w.JOB_OUT: "out",
        w.JOB_CKPT: "ckpt",
        w.JOB_SCRATCH: "tmp",
        w.JOB_STOP_FILE: "stop",
        w.JOB_PROGRESS_FILE: "progress",
        w.JOB_RESUME_FROM: "",
        w.JOB_ATTEMPT_ID: "a",
        w.JOB_GENERATION: "1",
        w.JOB_SPEC_SHA256: "d" * 64,
        w.JOB_RESULT_FILE: "result",
    }
    assert (w.EXIT_OK, w.EXIT_GRACEFUL_STOP, w.EXIT_HARDWARE_INCOMPATIBLE) == (
        0,
        75,
        78,
    )
    path = tmp_path / "ckpt.1000.pt"
    path.write_bytes(b"a")
    w.validate_checkpoint_path(path)
    fence = w.FileMutationFence.capture(path)
    fence.assert_unchanged(path)
    path.write_bytes(b"ab")
    with pytest.raises(e.StorageIntegrityError):
        fence.assert_unchanged(path)
    directory = tmp_path / "ckpt.1000"
    directory.mkdir()
    with pytest.raises(ValueError):
        w.validate_checkpoint_path(directory)
    (directory / ".READY").touch()
    w.validate_checkpoint_path(directory)
    roundtrip(
        env,
        w.ProgressReport(1, 1, {"loss": 0.1}),
        w.WorkloadResult({"loss": 0.1}, ("output",)),
        w.CheckpointArtifact(str(path), 1000),
        fence,
    )


@pytest.mark.parametrize(
    "name", ["latest.pt", "ckpt.1.tmp", "ckpt.1.tmp.pt", "ckpt.2.READY", "../ckpt.1.pt"]
)
def test_unpublished(name: str) -> None:
    with pytest.raises(ValueError):
        w.validate_checkpoint_name(name)


def test_control_and_errors() -> None:
    assert len(LeaseState) == 8
    roundtrip(
        TrackState("t", "a" * 64, 1, AttemptState.FROZEN_CONFLICT),
        SemanticEvent(
            "t", EventKind.FROZEN_CONFLICT, 3, "conflicting terminal manifests"
        ),
    )
    classes = e.MlOrchError.__subclasses__()
    assert len(classes) == len(e.ErrorCode) == 14
    assert {cls().code for cls in classes} == set(e.ErrorCode)
    for cls in (
        e.GenerationConflictError,
        e.IdempotencyConflictError,
        e.PolicyFrozenError,
        e.PolicyRevConflictError,
        e.StorageConflictError,
    ):
        assert cls().http_status == 409
    assert e.StorageRateLimitError().retryable
    assert not e.AllocationAmbiguousError().retryable
    assert e.PathSecurityError("blocked").to_dict()["message"] == "blocked"


def test_no_runtime_dependencies() -> None:
    assert not requires("ml-orchestrator")
    root = Path(__file__).resolve().parents[2] / "src"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            f"import sys; sys.path.insert(0,{str(root)!r}); from ml_orch.contracts import compute, storage, runtime_api, workload, spec_policy",
        ],
        check=True,
    )
