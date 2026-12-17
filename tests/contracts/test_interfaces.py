from __future__ import annotations

import inspect
import os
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
    ObjectPackaging,
    ProviderInstanceState,
    ResourceOwnership,
    StorageVisibility,
    TrustLevel,
)
from ml_orch.contracts.spec_policy import ControlService, SemanticEvent, TrackState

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
            "l",
            ProviderInstanceState.RUNNING,
            5,
            (c.GPUInfo("0", "RTX 4090", 24000000000, True),),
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
    item = s.ListedObject("local", "id", "/manifest", None, 2**34)
    assert item.sha256 is None
    with pytest.raises(ValueError):
        s.ObjectRef.from_dict(item.to_dict())
    listing = s.ListResult((item, s.ListedObject.from_dict(REF.to_dict())), False)
    policy = s.StorageProxyPolicy(
        "backend", "a", ("/job", "C:/work"), "track://t/a/", ("datasets/",), ("id",)
    )
    assert policy.trust_level is TrustLevel.L0
    roundtrip(
        drive,
        listing,
        policy,
        s.UploadRequest("/job/file", REF.uri, REF.object_id),
        s.UploadResponse(REF),
        s.DownloadRequest(REF, "/job/file"),
        s.DownloadResponse("/job/file", REF.sha256),
        s.CommitManifestRequest(policy.remote_write_prefix, DOC, object_id="id"),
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
        checkpoint_ref=None,
        manifest_kind=ManifestKind.TERMINAL_SUCCEEDED,
        artifacts=(REF,),
        exit_code=0,
    )
    stop = replace(
        DOC,
        checkpoint_ref=None,
        manifest_kind=ManifestKind.TERMINAL_STOPPED,
        resume_anchor=REF,
        exit_code=75,
    )
    failed = replace(
        DOC,
        checkpoint_ref=None,
        manifest_kind=ManifestKind.TERMINAL_FAILED,
        error_signature="publish_failed",
        exit_code=0,
    )
    roundtrip(DOC, ok, stop, failed)
    for msg, key in (
        (DOC, "checkpoint_ref"),
        (ok, "artifacts"),
        (stop, "exit_code"),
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
    assert replace(env, gpu_count=0).to_env() == {**env.to_env(), w.JOB_GPU_COUNT: "0"}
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
    assert len(LeaseState) == 9
    roundtrip(
        TrackState("t", "a" * 64, 1, AttemptState.FROZEN_CONFLICT, target_id="colab"),
        SemanticEvent(
            "t", EventKind.FROZEN_CONFLICT, 3, "conflicting terminal manifests"
        ),
    )
    classes = e.MlOrchError.__subclasses__()
    assert len(classes) == len(e.ErrorCode) == 17
    for cls in classes:
        err = cls("detail")
        response = e.ErrorResponse.from_error(err)
        roundtrip(response)
        assert response.to_dict() == err.to_dict()
        assert type(response.to_error()) is cls
        assert type(e.error_from_dict(err.to_dict())) is cls
    assert e.StorageAuthExpiredError.http_status == 401
    assert e.AttemptNotFoundError.http_status == 404
    assert (
        not e.StorageAuthExpiredError.retryable and not e.AttemptNotFoundError.retryable
    )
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


def test_provider_controls() -> None:
    cfg = c.NodeBootstrapConfig(("python", "-m", "node"))
    roundtrip(
        cfg, c.LeaseDescriptor("l", None, "lab", ResourceOwnership.SHARED_RESERVED)
    )
    with pytest.raises(ValueError):
        replace(cfg, command=())
    with pytest.raises(ValueError):
        replace(cfg, env={"bad\n": "value"})
    for enabled, limit in [(True, 0), (False, 1)]:
        with pytest.raises(ValueError):
            c.ComputeCapabilities(
                "x",
                ResourceOwnership.SHARED_RESERVED,
                False,
                None,
                BillingUnit.NONE,
                False,
                False,
                enabled,
                limit,
                False,
                False,
                False,
                False,
                c.AllocationCapabilities(False, False, False, False),
            )
    assert (
        inspect.signature(c.ComputeProvider.connect).parameters["force"].default
        is False
    )
    assert all(
        hasattr(c.ComputeProvider, method)
        for method in ("disconnect", "estimate_rate_per_hour", "bootstrap")
    )
    assert hasattr(s.StorageBackend, "head") and hasattr(
        s.StorageProxyClient, "pregenerate_id"
    )
    assert (
        inspect.signature(s.StorageBackend.commit_manifest)
        .parameters["object_id"]
        .default
        is None
    )


def test_proxy_and_packaging() -> None:
    for paths in [(), ("relative",), ("/a/../b",), (r"C:\job\..\secret",), ("C:work",)]:
        with pytest.raises(ValueError):
            s.StorageProxyPolicy("backend", "a", paths, "dst")
    tar = replace(REF, packaging=ObjectPackaging.TAR)
    roundtrip(tar, s.UploadRequest("/job/ckpt.1", tar.uri, packaging=tar.packaging))
    assert w.CheckpointArtifact("/job/ckpt.1000", 1000, tar.packaging).is_directory


def test_stop_evidence_and_cross_kind_fields() -> None:
    stop = replace(
        DOC,
        checkpoint_ref=None,
        manifest_kind=ManifestKind.TERMINAL_STOPPED,
        exit_code=75,
    )
    early = replace(stop, stopped_before_launch=True, exit_code=None)
    failed = replace(
        stop,
        manifest_kind=ManifestKind.TERMINAL_FAILED,
        exit_code=None,
        exit_signal=9,
        error_signature="killed",
    )
    ok = replace(
        stop,
        manifest_kind=ManifestKind.TERMINAL_SUCCEEDED,
        exit_code=0,
        artifacts=(REF,),
    )
    roundtrip(stop, early, failed, replace(early, resume_anchor=REF))
    for msg, key, value in [
        (early, "exit_code", 75),
        (stop, "exit_signal", 9),
        (stop, "error_signature", "bad"),
        (DOC, "artifacts", [REF]),
        (DOC, "resume_anchor", REF),
        (DOC, "stop_reason", "stop"),
        (DOC, "exit_signal", 9),
        (DOC, "error_signature", "bad"),
        (DOC, "stopped_before_launch", True),
        (ok, "error_signature", "bad"),
        (ok, "stop_reason", "stop"),
        (ok, "stopped_before_launch", True),
        (failed, "exit_code", 1),
        (failed, "stopped_before_launch", True),
        *((msg, "checkpoint_ref", REF) for msg in (stop, ok, failed)),
    ]:
        with pytest.raises(ValueError):
            s.ManifestDocument.from_dict({**msg.to_dict(), key: value})


def test_versioned_checkpoints() -> None:
    for name in (
        "step1000.pt",
        "epoch01_step1000.pt",
        "epoch=1-step=1000.ckpt",
        "ckpt_v1_step500.safetensors",
    ):
        w.validate_checkpoint_name(name)
    for name in (
        ".ckpt1.pt",
        "best.pt",
        "step1.",
        "step1.PART",
        "step1.Partial.pt",
        "step1.ready",
        "step1.pt\x7f",
        "step1.pt\n",
        "step1",
        "latest.1",
    ):
        with pytest.raises(ValueError):
            w.validate_checkpoint_name(name)
    for path in (r"a\..\step1.pt", "a/../step1.pt", "a\n/step1.pt"):
        with pytest.raises(ValueError):
            w.CheckpointArtifact(path, 1)


def test_file_evidence(tmp_path: Path) -> None:
    with pytest.raises(e.PathSecurityError):
        w.FileMutationFence.capture(tmp_path)
    path = tmp_path / "step1.pt"
    path.write_bytes(b"one")
    fence = w.FileMutationFence.capture(path)
    os.utime(path, ns=(fence.mtime_ns, fence.mtime_ns + 2_000_000_000))
    with pytest.raises(e.StorageIntegrityError):
        fence.assert_unchanged(path)
    with path.open("rb") as handle:
        fd = handle.fileno()
        current = w.FileMutationFence.capture_fd(fd)
        current.assert_unchanged_fd(fd)
        with pytest.raises(e.StorageIntegrityError):
            fence.assert_unchanged_fd(fd)
    with pytest.raises(e.StorageIntegrityError):
        current.assert_unchanged_fd(fd)
    path.unlink()
    with pytest.raises(e.StorageIntegrityError):
        current.assert_unchanged(path)


def test_checkpoint_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "step1.pt"
    target.touch()
    link = tmp_path / "step2.pt"
    directory = tmp_path / "ckpt.1"
    directory.mkdir()
    marker = directory / ".READY"
    try:
        link.symlink_to(target)
        marker.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise
    with pytest.raises(e.PathSecurityError):
        w.FileMutationFence.capture(link)
    for path in (link, directory):
        with pytest.raises(e.PathSecurityError):
            w.validate_checkpoint_path(path)


def test_resume_requires_explicit_restart() -> None:
    stopped = TrackState("track", "a" * 64, 0, AttemptState.STOPPED)
    assert stopped.resume_anchor is None
    parameter = inspect.signature(ControlService.resume_experiment).parameters[
        "allow_restart_from_scratch"
    ]
    assert (
        parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is False
    )
