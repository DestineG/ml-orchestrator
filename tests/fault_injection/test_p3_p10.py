from __future__ import annotations

import errno
import hashlib
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError

import pytest

from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import LeaseDescriptor, NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind as M
from ml_orch.contracts.enums import ProviderInstanceState as P
from ml_orch.contracts.errors import (
    BudgetExceededError,
    GenerationConflictError,
    IdempotencyConflictError,
    MlOrchError,
    PolicyFrozenError,
    StorageAuthExpiredError,
    StorageIntegrityError,
    StorageRateLimitError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import ManifestDocument

from .harness import Lab, kill, wait


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    with ExitStack() as stack:
        yield Lab(tmp_path, stack)


@pytest.mark.parametrize("point", [A.PREPARING, A.STARTING, A.RUNNING])
@pytest.mark.parametrize("exit_code", [0, 75])
def test_p3_restart(lab: Lab, point: A, exit_code: int) -> None:
    downloading = threading.Event()

    def pause() -> None:
        downloading.set()
        node = next(iter(lab.nodes.values()))
        assert node.service._closed.wait(15)

    if point is A.PREPARING:
        lab.store.before_download = pause
    if point is A.STARTING:
        lab.interval = 0.5
    state = lab.submit()
    assert state.lease_id
    node = lab.nodes[state.lease_id]
    if point is A.PREPARING:
        assert downloading.wait(10)
        lab.store.before_download = None
    elif point is A.STARTING:
        wait(lambda: node.service.wal.get("pid"))
    else:
        node.running()
    assert node.service.state is point
    original = node.service._proc
    lab.interval = 0.05
    node.restart()
    node.running()
    if original:
        assert node.service._proc is None
        assert node.service.wal["pid"] == original.pid
        assert original.poll() is None
    if exit_code:
        lab.control.stop_experiment(node.key)
    else:
        node.signal("finish")
    doc = node.terminal(A.STOPPED if exit_code else A.SUCCEEDED)
    assert (
        doc.exit_code
        == node.state().exit_code
        == node.snapshot().exit_code
        == exit_code
    )
    if original:
        assert original.wait(timeout=5) == 0


def test_p3_dead_supervisor(lab: Lab) -> None:
    node = lab.node(lab.submit())
    proc = node.service._proc
    assert proc
    kill(node.snapshot().supervisor_pid)
    proc.wait(timeout=5)
    node.restart()
    wait(lambda: node.service.state is A.UNKNOWN)
    assert lab.control.poll_track(node.key).attempt_state is A.UNKNOWN
    assert node.state().exit_code is None
    assert node.service._proc is None
    assert not lab.store.list(node.prefix).require_complete()
    node.single_spawn()
    node.signal("finish")
    wait(lambda: (node.service.work / "out" / "result.json").exists())
    assert lab.control.poll_track(node.key).attempt_state is A.UNKNOWN


def test_p4_preempt(lab: Lab) -> None:
    node = lab.node(lab.submit())
    node.signal("1")
    wait(lambda: node.service.wal.get("anchor"))
    anchor = node.state().latest_object_ref
    assert anchor and anchor.uri.endswith("ckpt.1.bin")
    lab.store.abort_upload_at_bytes = 4096
    node.signal("2")
    wait(lambda: lab.store.partial_upload)
    node.preempt()
    assert (
        lab.store.partial_upload
        and lab.store.partial_upload.read_bytes() == b"2" * 4096
    )
    assert len(lab.store.list(node.prefix + "/manifest.").require_complete()) == 1
    lost = lab.control.reconcile_track(node.key)
    assert lost.attempt_state is A.LOST and lost.resume_anchor == anchor
    lab.store.abort_upload_at_bytes = None
    new = lab.control.resume_experiment(node.key)
    assert new.generation == 2
    fresh = lab.node(new)
    wait(lambda: (fresh.root / "restored").exists())
    assert (fresh.root / "restored").read_bytes() == b"1" * 8192
    fresh.signal("finish")
    assert fresh.terminal(A.SUCCEEDED).resume_anchor == anchor


def test_p5_split_brain(lab: Lab) -> None:
    old = lab.node(lab.submit())
    control = lab.control
    control.broker.disconnect(old.lease)
    lab.provider.fail_connect = True
    assert control.poll_track(old.key).attempt_state is A.RUNNING
    time.sleep(lab.policy.heartbeat_timeout_s + 0.05)
    assert control.poll_track(old.key).attempt_state is A.UNKNOWN
    assert lab.provider.inspect(old.lease).state is P.RUNNING
    with pytest.raises(GenerationConflictError):
        control.resume_experiment(old.key, allow_restart_from_scratch=True)
    assert len(lab.provider.acquire_calls) == 1
    old.preempt()
    lab.provider.fail_connect = False
    assert control.reconcile_track(old.key).attempt_state is A.LOST
    current = control.resume_experiment(old.key, allow_restart_from_scratch=True)
    assert current.generation == 2 and current.attempt_id and current.lease_id
    node = lab.node(current)
    stale = ManifestDocument(
        old.key,
        old.service.body.fence.attempt_id,
        1,
        old.lease,
        9,
        M.TERMINAL_STOPPED,
        current.spec_sha256,
        time.time(),
        exit_code=75,
    )
    lab.store.commit_manifest(old.prefix, stale)
    # Even in the active listing, generation alone must disqualify a document.
    forged = replace(stale, attempt_id=current.attempt_id, lease_id=current.lease_id)
    lab.store.commit_manifest(node.prefix, forged)
    active = control.reconcile_track(node.key)
    assert active.attempt_state is A.RUNNING and active.latest_manifest_ref is None
    node.signal("finish")
    wait(lambda: node.service.state is A.SUCCEEDED)
    lab.store.commit_manifest(node.prefix, replace(forged, generation=2))
    frozen = control.reconcile_track(node.key)
    assert frozen.attempt_state is A.FROZEN_CONFLICT
    assert (
        frozen.latest_manifest_ref is None
        and not control.store.current(node.key)[0].result
    )
    with pytest.raises(GenerationConflictError):
        control.resume_experiment(node.key, allow_restart_from_scratch=True)
    assert len(lab.provider.acquire_calls) == 2


def test_p6_lost_response(lab: Lab) -> None:
    p = lab.provider
    caps = p.capabilities()
    assert not caps.allocation.supports_authoritative_absence
    foreign = LeaseDescriptor(
        "foreign", None, caps.provider_name, caps.resource_ownership
    )
    p.unattributed_leases.append(foreign)
    p.drop_next_acquire_response = True
    p.delayed_list_visibility = 2
    state = lab.submit()
    for _ in range(2):
        assert state.lease_state is L.ALLOCATION_UNKNOWN and state.lease_id is None
        assert lab.control.ledger.available == 95
        assert p.active_assignments == 2 and len(p.acquire_calls) == 1
        state = lab.control.reconcile_track(state.track_id)
    assert state.lease_state is L.ALLOCATION_UNKNOWN
    state = lab.control.reconcile_track(state.track_id)
    assert state.lease_state is L.OCCUPIED and state.lease_id != foreign.lease_id
    node = lab.node(state)
    node.signal("finish")
    node.terminal(A.SUCCEEDED)
    assert lab.control.reconcile_track(node.key).lease_state is L.RELEASED
    assert p.list() == [foreign] and len(p.acquire_calls) == 1
    assert lab.control.ledger.available == 100


@pytest.mark.parametrize("name", ["1", "tree"])
def test_p7_mutation(lab: Lab, name: str) -> None:
    node = lab.node(lab.submit())
    node.signal("2")
    wait(lambda: node.service.wal.get("anchor"))
    clean = node.state().latest_object_ref
    assert clean and clean.sha256 == hashlib.sha256(b"2" * 8192).hexdigest()

    def mutate() -> None:
        lab.store.before_upload = None
        node.signal("mutate")
        wait(lambda: not (node.root / "mutate").exists())

    lab.store.before_upload = mutate
    node.signal(name)
    wait(lambda: node.errors)
    assert isinstance(node.errors[0], StorageIntegrityError)
    assert "changed" in str(node.errors[0])
    node.restart()
    node.running()
    node.signal("finish")
    assert node.terminal(A.SUCCEEDED).resume_anchor == clean
    assert len(lab.store.list(node.prefix + "/manifest.").require_complete()) == 2
    (only,) = lab.store.list(node.prefix + "/checkpoints/").require_complete()
    assert only.object_id == clean.object_id


def conflict(error: type[MlOrchError], operation: Callable[[], object]) -> None:
    with pytest.raises(error) as caught:
        operation()
    cause = caught.value.__cause__
    assert isinstance(cause, HTTPError) and cause.code == 409


def test_p8_control_replay(lab: Lab) -> None:
    first = lab.node(lab.submit())
    first.signal("finish")
    first.terminal(A.SUCCEEDED)
    node = lab.node(
        lab.control.resume_experiment(first.key, allow_restart_from_scratch=True)
    )
    client = lab.control.broker.clients[node.lease]
    body = node.service.body
    fence = body.fence
    assert fence.generation == 2
    start = api.StartJobRequest("start-" + fence.attempt_id, body)
    assert client.start_job(start) == api.StartJobResponse(fence)
    conflict(
        IdempotencyConflictError,
        lambda: client.start_job(replace(start, body=replace(body, track_id="other"))),
    )
    stop = api.StopJobRequest("stop", api.StopJobBody(fence, 10))
    stale = replace(stop, body=replace(stop.body, fence=replace(fence, generation=1)))
    conflict(GenerationConflictError, lambda: client.stop_job(stale))
    assert node.state().state is A.RUNNING
    patch = api.UpdatePolicyRequest(
        "policy", api.UpdatePolicyBody(fence, 0, replace(lab.policy, policy_rev=1))
    )
    receipt = client.update_policy(patch)
    assert client.update_policy(patch) == receipt
    node.signal("hold")
    drain = client.stop_job(stop)
    assert drain.state is A.DRAINING
    deadline = node.service.wal["kill_deadline_mono_s"]
    assert client.stop_job(stop) == drain
    conflict(
        IdempotencyConflictError,
        lambda: client.stop_job(
            replace(stop, body=replace(stop.body, drain_timeout_s=20))
        ),
    )
    assert node.service.wal["kill_deadline_mono_s"] == deadline
    conflict(PolicyFrozenError, lambda: client.update_policy(patch))
    (node.root / "hold").unlink()
    node.terminal(A.STOPPED)
    conflict(PolicyFrozenError, lambda: client.update_policy(patch))
    # A completed stop reports its terminal outcome (see node HTTP contract).
    assert client.stop_job(stop).state is A.STOPPED
    assert node.service.wal["kill_deadline_mono_s"] == deadline


@pytest.mark.parametrize("fault", ["429", "auth", "disk"])
def test_p9_storage_drain(lab: Lab, fault: str) -> None:
    node = lab.node(lab.submit())
    node.signal("hold")
    store = lab.store
    if fault == "429":
        store.fail_next_uploads_rate_limit = 10000
    elif fault == "auth":
        store.auth_expired = True
    else:
        store.disk_full = True
    node.signal("1")
    wait(lambda: node.service.state is A.DRAINING)
    assert lab.control.poll_track(node.key).attempt_state is A.DRAINING
    wait(
        lambda: (
            (node.root / "stopping").exists() and node.snapshot().state is A.DRAINING
        )
    )
    assert node.snapshot().stop_reason == "storage_drain"
    if fault == "429":
        assert len(node.errors) > 1 and all(
            isinstance(e, StorageRateLimitError) for e in node.errors
        )
        assert node.errors[0].http_status == 429
        # Recovery during the grace period cannot return the job to RUNNING.
        store.fail_next_uploads_rate_limit = 0
        wait(lambda: node.service.wal.get("anchor"))
        assert node.state().state is A.DRAINING
    elif fault == "auth":
        assert isinstance(node.errors[0], StorageAuthExpiredError)
    else:
        assert len(node.errors) > 1 and store.upload_errno == errno.ENOSPC
    # Auth expiry and disk exhaustion persist until after the trainer exits.
    (node.root / "hold").unlink()
    wait(lambda: node.snapshot().exit_code == 75)
    if fault != "429":
        assert node.state().state is A.DRAINING
    store.disk_full = store.auth_expired = False
    store.fail_next_uploads_rate_limit = 0
    terminal = node.terminal(A.STOPPED)
    assert terminal.stop_reason == "storage_drain" and terminal.exit_code == 75


def test_p10_concurrent_budget(lab: Lab) -> None:
    lab.provider.balance = 10
    barrier = threading.Barrier(6)

    def submit() -> TrackState | None:
        barrier.wait(timeout=10)
        try:
            return lab.submit()
        except BudgetExceededError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(submit) for _ in range(6)]
        accepted = [state for f in futures if (state := f.result())]
    assert len(accepted) == len(lab.provider.acquire_calls) == 2
    assert lab.control.ledger.available == 0
    for state in accepted:
        node = lab.node(state)
        node.signal("finish")
        node.terminal(A.SUCCEEDED)
        assert lab.control.reconcile_track(node.key).lease_state is L.RELEASED
    assert lab.control.ledger.available == 10 and lab.provider.active_assignments == 0


def test_p10_wal_recovery(lab: Lab) -> None:
    lab.provider.balance = 5

    def crash(lease: str, config: NodeBootstrapConfig) -> None:
        raise SystemExit("controller interrupted")

    lab.provider.bootstrap_hook = crash
    with pytest.raises(SystemExit, match="controller interrupted"):
        lab.submit()
    assert lab.provider.active_assignments == 1
    lab.provider.bootstrap_hook = lab.bootstrap
    lab.reload()
    (key,) = lab.control.store.data.tracks
    (request,) = lab.provider.acquire_calls
    assert lab.control.get_experiment_state(key).lease_state is L.BOOTSTRAPPING
    assert lab.control.ledger.available == 0
    with pytest.raises(BudgetExceededError):
        lab.submit()
    node = lab.node(lab.control.reconcile_track(key))
    lab.provider.deduct_billing(2)
    lab.control.ledger.record_billed_delta(
        request, 2, snapshot=lab.provider.get_billing()
    )
    assert lab.control.ledger.available == 0
    node.signal("finish")
    node.terminal(A.SUCCEEDED)
    for _ in range(2):
        lab.reload()
        assert lab.control.reconcile_track(key).lease_state is L.RELEASED
        assert lab.control.store.data.leases[request].reserved_remaining == 0
        assert lab.control.ledger.available == 3
        assert lab.provider.active_assignments == 0 and lab.provider.acquire_calls == [
            request
        ]
