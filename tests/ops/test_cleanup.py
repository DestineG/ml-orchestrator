from dataclasses import replace
from unittest.mock import patch

import pytest

from ml_orch.contracts.compute import HardwareRequirement
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind
from ml_orch.contracts.runtime_api import StopJobResponse
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import ManifestDocument, ObjectRef
from ml_orch.core.ledger import AttemptRecord, LeaseRecord, RelayQueueEntry, TrackRecord
from ml_orch.core.local_service import LocalControlService
from ml_orch.ops.cleanup import CleanupStatus, run_cleanup
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.storage.local_dir import LocalDirBackend


@pytest.fixture
def service(tmp_path):
    s = LocalControlService(
        MockComputeProvider(), LocalDirBackend(tmp_path / "store"), tmp_path
    )
    with (
        patch.object(s, "reconcile_all") as reconcile,
        patch.object(s, "_dispatch_relay_queue") as dispatch,
    ):
        yield s
        reconcile.assert_not_called()
        dispatch.assert_not_called()


@pytest.mark.parametrize("state", [L.IDLE, L.RECYCLING, L.RELEASE_PENDING])
def test_clean(service, tmp_path, state):
    remote = service.provider.acquire("req", HardwareRequirement())
    service.provider.connect(remote.lease_id, 8080)
    service.store.save(lease=LeaseRecord("req", 0, 0, state, remote))
    for name in ("workflow.wal", "input_upload_index.json", "artifact"):
        (tmp_path / name).write_text("keep")
    result = run_cleanup(service)
    assert result.status == CleanupStatus.CLEAN and result.exit_code == 0
    assert result.released_leases == [remote.lease_id]
    assert not service.provider.list() and not any(service.provider.tunnels.values())
    assert (tmp_path / "control.wal").exists()
    assert (tmp_path / "input_upload_index.json").exists()
    run_cleanup(service, purge_cache=True)
    assert not (tmp_path / "input_upload_index.json").exists()
    assert (tmp_path / "workflow.wal").read_text() == "keep" and (
        tmp_path / "artifact"
    ).exists()


def test_unknown(service):
    service.store.save(lease=LeaseRecord("req", 0, 0, L.ALLOCATION_UNKNOWN))
    assert run_cleanup(service).exit_code == 2


def test_manual_abandon(service):
    spec = ExperimentSpec("0" * 64, "v", "s", {}, 1, "0" * 64, "fp32", None, ("run",))
    ref = ObjectRef("local_dir", "id", "inputs/x", None, 1, "0" * 64)
    track = TrackRecord("track", spec, ExperimentPolicy(1, 2, 3), "a", ref, (), None)
    attempt = AttemptRecord("a", 1, "req", state=A.UNKNOWN, track_id="track")
    lease = LeaseRecord(
        "req",
        0,
        0,
        L.ALLOCATION_UNKNOWN,
        owner_attempt_id="a",
        owner_track_id="track",
        billing_scope=service.resolve("default").billing_scope,
    )
    with service.store.lock:
        service.store.commit(
            replace(
                service.store.data,
                tracks={"track": track},
                attempts={"a": attempt},
                leases={"req": lease},
                generations={"track": 1},
            )
        )
    uncertain = run_cleanup(service, stop_running=True)
    assert uncertain.exit_code == 2 and "--abandon-unknown track" in str(
        uncertain.next_actions
    )
    result = run_cleanup(service, abandon_unknown_track="track")
    assert result.exit_code == 0 and "abandoned" in str(result.preserved_summary)
    assert service.list_leases()[0].state == L.RELEASED


def test_unattributed(service):
    remote = service.provider.acquire("elsewhere", HardwareRequirement())
    service.provider.connect(remote.lease_id, 8080)
    result = run_cleanup(service, stop_running=True)
    assert result.exit_code == 2 and result.unattributed_remote_leases
    assert service.provider.list() and not any(service.provider.tunnels.values())


def test_unverified_release(service):
    remote = service.provider.acquire("req", HardwareRequirement())
    service.store.save(lease=LeaseRecord("req", 0, 0, L.RELEASE_PENDING, remote))
    with patch.object(service.provider, "inspect", side_effect=OSError):
        assert run_cleanup(service).exit_code == 2


def test_release_failure(service):
    remote = service.provider.acquire("req", HardwareRequirement())
    service.store.save(lease=LeaseRecord("req", 0, 0, L.RELEASE_PENDING, remote))
    with patch.object(service.provider, "release", side_effect=OSError("sensitive")):
        result = run_cleanup(service)
        assert (
            result.exit_code == 1
            and result.failed_items
            and "sensitive" not in str(result)
        )


def test_billing_unknown(service):
    with patch.object(service.provider, "get_billing", side_effect=OSError):
        assert run_cleanup(service).exit_code == 2
        assert run_cleanup(service, verify_billing=False).exit_code == 2


def test_running_and_relay(service):
    remote = service.provider.acquire("req", HardwareRequirement())
    spec = ExperimentSpec("0" * 64, "v", "s", {}, 1, "0" * 64, "fp32", None, ("run",))
    ref = ObjectRef("local_dir", "id", "inputs/x", None, 1, "0" * 64)
    track = TrackRecord("track", spec, ExperimentPolicy(1, 2, 3), "a", ref, (), None)
    queued = replace(track, track_id="next", attempt_id="b")
    attempt = AttemptRecord(
        "a", 1, "req", state=A.RUNNING, start_accepted=True, track_id="track"
    )
    lease = LeaseRecord(
        "req",
        0,
        0,
        L.OCCUPIED,
        remote,
        owner_attempt_id="a",
        owner_track_id="track",
        billing_scope=service.resolve("default").billing_scope,
    )
    with service.store.lock:
        service.store.commit(
            replace(
                service.store.data,
                tracks={"track": track, "next": queued},
                attempts={"a": attempt, "b": AttemptRecord("b", 1, track_id="next")},
                leases={"req": lease},
                generations={"track": 1, "next": 1},
                relay_queue=(RelayQueueEntry("next", "b", "default", 1),),
            )
        )
    result = run_cleanup(service)
    assert result.still_running_tracks == ["track"] and result.exit_code == 2
    assert result.status == CleanupStatus.ACTIVE_WORK_REMAINING
    assert service.store.data.relay_queue and service.provider.list()
    manifest = ManifestDocument(
        "track",
        "a",
        1,
        remote.lease_id,
        1,
        ManifestKind.TERMINAL_STOPPED,
        spec.compute_spec_sha256(),
        1,
        stopped_before_launch=True,
    )
    published = []

    def stop(*args, **kwargs):
        published.append(
            service.storage.commit_manifest("tracks/track/attempts/a", manifest)
        )
        return StopJobResponse(attempt.fence(lease), A.DRAINING)

    with patch.object(service.broker, "call", side_effect=stop):
        result = run_cleanup(service, stop_running=True)
    assert result.exit_code == 0 and set(result.stopped_tracks) == {"track", "next"}
    assert not service.store.data.relay_queue and not service.provider.list()
    assert service.storage.head(published[0].object_id) == published[0]


def test_private_tunnel_and_missing_target(service, monkeypatch):
    from types import SimpleNamespace

    from ml_orch.contracts.errors import TargetUnavailableError

    proc = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(service.provider, "_tunnels", {"x": [proc]}, raising=False)
    assert run_cleanup(service).exit_code == 2
    proc.poll = lambda: 0
    assert run_cleanup(service).exit_code == 0
    with patch.object(service, "resolve", side_effect=TargetUnavailableError):
        assert run_cleanup(service).exit_code == 2
