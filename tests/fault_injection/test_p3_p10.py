from __future__ import annotations

import errno
import hashlib
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import (
    HardwareRequirement,
    LeaseDescriptor,
    LeaseInspection,
    NodeBootstrapConfig,
)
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
from ml_orch.core.reconciler import verify
from ml_orch.providers.compute.mock import MockComputeProvider

from .harness import CliNode, Lab, check_result, kill, wait


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    with ExitStack() as stack:
        yield Lab(tmp_path, stack)


@pytest.fixture
def cli_lab(tmp_path: Path) -> Iterator[Lab]:
    with ExitStack() as stack:
        yield Lab(tmp_path, stack, cli=True)


@pytest.mark.parametrize("point", ["PREPARING", "pre-claim", "post-claim", "RUNNING"])
@pytest.mark.parametrize("exit_code", [0, 75])
def test_p3_restart(cli_lab: Lab, point: str, exit_code: int) -> None:
    lab = cli_lab
    node = CliNode(lab, point)
    key = lab.submit().track_id
    if point == "RUNNING":
        node.running()
    else:
        wait(lambda: (node.root / "paused").exists())
    wal = node.wal()
    assert wal["state"] == ("STARTING" if "claim" in point else point)
    claim = node.work / "launch_claim.json"
    if point in ("PREPARING", "pre-claim"):
        assert (
            "pid" not in wal
            and not claim.exists()
            and not (node.root / "pids").exists()
        )
        assert wal["launched"] == (point == "pre-claim")
    else:
        wait(lambda: (node.root / "pids").exists())
        assert claim.exists()
        assert node.snapshot().supervisor_pid == wal["pid"]
    node.restart()
    node.running()
    assert node.wal()["launch_token"] == wal["launch_token"]
    if "pid" in wal:
        assert node.snapshot().supervisor_pid == wal["pid"]
    if exit_code:
        lab.control.stop_experiment(key)
    else:
        (node.root / "finish").touch()
    expected = A.STOPPED if exit_code else A.SUCCEEDED
    wait(lambda: node.state().state is expected)
    state = lab.control.poll_track(key)
    assert state.attempt_state is expected and state.latest_manifest_ref
    doc = lab.control.store.current(key)[1].terminal
    assert doc and doc.manifest_kind.value == "TERMINAL_" + expected.value
    assert (
        doc.exit_code
        == node.state().exit_code
        == node.snapshot().exit_code
        == exit_code
    )
    if not exit_code:
        check_result(lab, doc)
    node.single_spawn()


def test_p3_dead_supervisor(cli_lab: Lab) -> None:
    lab = cli_lab
    node = CliNode(lab)
    key = lab.submit().track_id
    node.running()
    node.kill()
    kill(node.snapshot().supervisor_pid)
    node.bootstrap(node.lease, node.config)
    wait(lambda: node.state().state is A.UNKNOWN)
    assert lab.control.poll_track(key).attempt_state is A.UNKNOWN
    state = node.state()
    assert state.exit_code is None
    stop = api.StopJobRequest("late", api.StopJobBody(state.fence, 10))
    conflict(
        PolicyFrozenError, lambda: lab.control.broker.clients[node.lease].stop_job(stop)
    )
    assert node.state().state is A.UNKNOWN and not node.wal()["stop_requested"]
    assert not lab.store.list(node.wal()["prefix"]).require_complete()
    (node.root / "finish").touch()
    wait(lambda: (node.work / "out" / "result.json").exists())
    assert lab.control.poll_track(key).attempt_state is A.UNKNOWN
    node.single_spawn()


def test_gpu_bootstrap_and_zero_download_verify(cli_lab: Lab) -> None:
    lab = cli_lab
    node = CliNode(lab)
    lab.spec = replace(lab.spec, hardware=HardwareRequirement(gpu_count=1))
    lab.control.register_inputs(lab.spec.compute_spec_sha256(), lab.code)
    key = lab.submit().track_id
    node.running()
    health = lab.control.broker.clients[node.lease].healthz()
    (gpu,) = health.gpu_info
    assert gpu.healthy and health.supports_self_release
    assert node.config.env["CUDA_VISIBLE_DEVICES"] == "0"
    (node.root / "1").touch()
    wait(lambda: node.state().latest_object_ref)
    anchor = node.state().latest_object_ref
    assert anchor
    lab.store.heads.clear()
    assert verify(lab.store, anchor) == b""
    assert lab.store.heads == [anchor.object_id]
    assert not (node.root / "released").exists()
    (node.root / "finish").touch()
    wait(lambda: node.state().state is A.SUCCEEDED)
    state = lab.control.poll_track(key)
    assert state.attempt_state is A.SUCCEEDED and state.latest_manifest_ref
    assert state.resume_anchor == anchor and anchor.object_id not in lab.store.downloads
    assert lab.store.heads.count(anchor.object_id) >= 2
    wait(lambda: (node.root / "released").exists())
    assert (node.root / "released").read_text() == state.latest_manifest_ref.object_id
    node.single_spawn()


def test_p4_preempt(lab: Lab) -> None:
    node = lab.node(lab.submit())
    node.signal("1")
    wait(lambda: node.service.wal.get("anchor"))
    anchor = node.state().latest_object_ref
    assert anchor and anchor.uri.endswith("ckpt.1.bin")
    orphan = lab.store.put_file(
        str(node.service.work / "ckpt" / "ckpt.1.bin"),
        node.prefix + "/checkpoints/ckpt.99.bin",
    )
    lab.store.abort_upload_at_bytes = 4096
    lab.store.visible_uncommitted_blob = True
    # Keep the transfer outstanding until preemption disconnects the node.
    lab.store.hold_failure_until = node.service._closed
    node.signal("2")
    wait(
        lambda: (
            lab.store.partial_upload
            and any(
                item.uri.endswith("ckpt.2.bin")
                for item in lab.store.list(node.prefix).require_complete()
            )
        )
    )
    node.preempt()
    assert (
        lab.store.partial_upload
        and lab.store.partial_upload.read_bytes() == b"2" * 4096
    )
    assert len(lab.store.list(node.prefix + "/manifest.").require_complete()) == 1
    visible = lab.store.list(node.prefix + "/checkpoints/").require_complete()
    assert {item.object_id for item in visible} >= {anchor.object_id, orphan.object_id}
    assert any(
        item.uri.endswith("ckpt.2.bin") and item.size == 4096 for item in visible
    )
    lost = lab.control.reconcile_track(node.key)
    assert lost.attempt_state is A.LOST and lost.resume_anchor == anchor
    lab.store.abort_upload_at_bytes = None
    lab.store.visible_uncommitted_blob = False
    lab.store.hold_failure_until = None
    new = lab.control.resume_experiment(node.key)
    assert new.generation == 2
    fresh = lab.node(new)
    wait(
        lambda: (
            (fresh.root / "restored").exists()
            and (fresh.root / "restored").stat().st_size == 8192
        )
    )
    assert (fresh.root / "restored").read_bytes() == b"1" * 8192
    fresh.signal("finish")
    assert fresh.terminal(A.SUCCEEDED).resume_anchor == anchor


def test_p4_fresh_scan(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    node = lab.node(lab.submit())
    inspect = lab.provider.inspect

    def concurrent_commit(lease: str) -> LeaseInspection:
        assert not lab.store.list(node.prefix).require_complete()
        node.signal("finish")
        wait(lambda: node.service.state is A.SUCCEEDED)
        lab.provider.preempt_lease(lease)
        return inspect(lease)

    monkeypatch.setattr(lab.provider, "inspect", concurrent_commit)
    state = lab.control.reconcile_track(node.key)
    assert state.attempt_state is A.SUCCEEDED and state.latest_manifest_ref
    assert lab.provider.active_assignments == 0


@pytest.mark.parametrize("promote_first", [True, False])
def test_p5_split_brain(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, promote_first: bool
) -> None:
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
    if promote_first:
        assert control.poll_track(node.key).attempt_state is A.SUCCEEDED
        assert control.store.current(node.key)[0].result
    lab.store.commit_manifest(node.prefix, replace(forged, generation=2))
    release = lab.provider.release
    attempted: list[str] = []

    def unavailable(lease: str) -> bool:
        attempted.append(lease)
        raise TimeoutError()

    monkeypatch.setattr(lab.provider, "release", unavailable)
    frozen = control.reconcile_track(node.key)
    assert frozen.attempt_state is A.FROZEN_CONFLICT
    assert frozen.lease_state is L.RELEASE_PENDING and set(attempted) == {node.lease}
    assert lab.provider.active_assignments == 1
    monkeypatch.setattr(lab.provider, "release", release)
    released = control.reconcile_track(node.key)
    assert (
        released.lease_state is L.RELEASED
        and released.attempt_state is A.FROZEN_CONFLICT
    )
    assert lab.provider.active_assignments == 0 and control.ledger.available == 100
    assert (
        frozen.latest_manifest_ref is None
        and not control.store.current(node.key)[0].result
    )
    with pytest.raises(GenerationConflictError):
        control.resume_experiment(node.key, allow_restart_from_scratch=True)
    assert len(lab.provider.acquire_calls) == 2


def test_p5_lost_commit_dedup(lab: Lab) -> None:
    node = lab.node(lab.submit())
    store = lab.store
    assert store.simulate_duplicate_names and store.simulate_pregenerated_id
    store.timeout_after_commit = True
    store.hold_failure_until = node.service._closed
    node.signal("finish")
    wait(lambda: len(store.timeouts) == 2)
    intent = node.service.wal["intent"]
    ids = [intent["uploads"][0]["object_id"], intent["object_id"]]
    assert store.timeouts == ids and store.conflicts == ids[:1]
    assert store.head(ids[1]) and not node.service.wal.get("manifest_id")
    node.restart()
    doc = node.terminal(A.SUCCEEDED)
    assert store.timeouts == store.conflicts == ids
    assert [doc.artifacts[0].object_id, node.state().latest_manifest_id] == ids
    assert node.service.wal["intent"] is None
    store.timeout_after_commit = False
    assert len(store.list(node.prefix).require_complete()) == 2
    assert lab.control.reconcile_track(node.key).attempt_state is A.SUCCEEDED


def test_p6_lost_response(lab: Lab) -> None:
    caps = lab.provider.capabilities()
    lab.provider = MockComputeProvider(
        replace(
            caps,
            allocation=replace(caps.allocation, supports_lookup_by_request_id=True),
        ),
        bootstrap_hook=lab.bootstrap,
        connect_url_factory=lambda lease, port: lab.nodes[lease].url,
    )
    lab.reload()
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
    (request,) = p.acquire_calls
    assert lab.control.reconciler.reconcile_allocation(request).state is L.BOOTSTRAPPING
    assert lab.control.ledger.available == 95
    state = lab.control.reconcile_track(state.track_id)
    assert state.lease_state is L.OCCUPIED and state.lease_id != foreign.lease_id
    node = lab.node(state)
    node.signal("finish")
    node.terminal(A.SUCCEEDED)
    assert lab.control.reconcile_track(node.key).lease_state is L.RELEASED
    assert p.list() == [foreign] and len(p.acquire_calls) == 1
    assert lab.control.ledger.available == 100


def test_p6_abandon_unattributed(lab: Lab) -> None:
    p = lab.provider
    caps = p.capabilities()
    assert not caps.allocation.supports_lookup_by_request_id
    assert not caps.allocation.supports_authoritative_absence
    foreign = LeaseDescriptor(
        "foreign", None, caps.provider_name, caps.resource_ownership
    )
    p.unattributed_leases.append(foreign)
    p.drop_next_acquire_response = True
    state = lab.submit()
    for _ in range(3):
        assert state.lease_state is L.ALLOCATION_UNKNOWN and state.lease_id is None
        assert lab.control.ledger.available == 95
        state = lab.control.reconcile_track(state.track_id)
    released = lab.control.abandon_allocation(state.track_id)
    assert released.lease_state is L.RELEASED and lab.control.ledger.available == 100
    assert (
        len(p.acquire_calls) == 1 and p.active_assignments == 2 and foreign in p.list()
    )


@pytest.mark.parametrize("mutation", ["overwrite", "replace"])
@pytest.mark.parametrize("name", ["1", "tree"])
def test_p7_mutation(
    lab: Lab, name: str, mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = lab.node(lab.submit())
    node.signal("2")
    wait(lambda: node.service.wal.get("anchor"))
    clean = node.state().latest_object_ref
    assert clean and clean.sha256 == hashlib.sha256(b"2" * 8192).hexdigest()

    if sys.platform == "win32" and mutation == "replace" and name == "1":
        from .harness import share_delete_open

        monkeypatch.setattr("ml_orch.node.storage_proxy._open", share_delete_open)

    def mutate() -> None:
        lab.store.before_upload = None
        path = (
            node.service.work
            / "ckpt"
            / ("tree3/weights" if name == "tree" else "ckpt.1.bin")
        )
        before = path.stat()
        if mutation == "overwrite":
            with path.open("r+b") as stream:
                stream.write(b"AFTER!")
        else:
            tmp = node.root / "replacement"
            tmp.write_bytes(path.read_bytes())
            if sys.platform == "win32" and name == "1":
                path.rename(node.root / "pinned-original")
            tmp.replace(path)
        after = path.stat()
        assert after.st_size == before.st_size
        assert (after.st_ino != before.st_ino) == (mutation == "replace")

    lab.store.before_upload = mutate
    node.signal(name)
    wait(lambda: node.errors)
    assert isinstance(node.errors[0], StorageIntegrityError)
    assert "changed" in str(node.errors[0])
    wait(lambda: node.service.wal.get("rejected_checkpoints"))
    node.restart()
    node.running()
    node.signal("finish")
    assert node.terminal(A.SUCCEEDED).resume_anchor == clean
    manifests = lab.store.list(node.prefix + "/manifest.").require_complete()
    assert len(manifests) == 2
    # Blocker 6: uncommitted tainted objects are never speculatively deleted nor referenced.
    ckpts = lab.store.list(node.prefix + "/checkpoints/").require_complete()
    assert clean.object_id in {item.object_id for item in ckpts}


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


def test_p8_prelaunch_stop(lab: Lab) -> None:
    entered, resume = threading.Event(), threading.Event()

    def pause() -> None:
        entered.set()
        assert resume.wait(10)

    lab.store.before_download = pause
    state = lab.submit()
    assert state.lease_id and entered.wait(5)
    node = lab.nodes[state.lease_id]
    try:
        assert node.state().state is A.PREPARING
        assert lab.control.stop_experiment(node.key).attempt_state is A.DRAINING
    finally:
        lab.store.before_download = None
        resume.set()
    assert node.terminal(A.STOPPED).stopped_before_launch
    assert node.state().stopped_before_launch and not (node.root / "pids").exists()
    with pytest.raises(ValueError, match="no verified resume anchor"):
        lab.control.resume_experiment(node.key)
    assert len(lab.provider.acquire_calls) == 1
    fresh = lab.node(
        lab.control.resume_experiment(node.key, allow_restart_from_scratch=True)
    )
    fresh.signal("finish")
    assert fresh.terminal(A.SUCCEEDED).generation == 2


@pytest.mark.parametrize("fault", ["429", "auth", "disk", "stall"])
def test_p9_storage_drain(lab: Lab, fault: str) -> None:
    node = lab.node(lab.submit())
    node.signal("hold")
    store = lab.store
    if fault == "429":
        store.fail_next_uploads_rate_limit = 10000
    elif fault == "auth":

        def expire() -> None:
            store.before_upload = None
            store.auth_expired = True

        store.before_upload = expire
    elif fault == "stall":
        store.upload_delay_s = 2
        assert store.upload_delay_s > node.service.tolerance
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
    elif fault == "stall":
        assert node.service.oldest_pending_upload_mono_s is not None
        assert node.state().state is A.DRAINING and not node.service.wal.get("anchor")
        store.upload_delay_s = 0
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


def test_p10_wal_recovery(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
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
    snapshot = lab.provider.get_billing()
    monkeypatch.setattr(lab.provider, "get_billing", lambda: snapshot)
    store = lab.control.store
    for replay in (False, True):
        with patch.object(store, "commit", wraps=store.commit) as commit:
            with pytest.raises(BudgetExceededError):
                lab.submit()
            assert commit.call_count == (0 if replay else 1)
        lease = lab.control.store.data.leases[request]
        # Conservative billing: unattributed account drop never reduces active reservations.
        assert lease.billed_since_reserve == 0 and lease.reserved_remaining == 5
        assert (
            lab.control.store.data.billing_scopes[lease.billing_scope].unattributed_cu
            == 2
        )
        assert lab.control.store.data.billing == snapshot
        assert lab.control.ledger.account_balance == 3
    assert lab.control.ledger.available == -2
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


CONTENDER = """
import sys, time
from pathlib import Path
from ml_orch.contracts.errors import BudgetExceededError
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import ObjectRef
from ml_orch.core.local_service import LocalControlService
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.storage.local_dir import LocalDirBackend

root = Path(sys.argv[1])
spec = ExperimentSpec.from_json((root / "spec").read_bytes())
policy = ExperimentPolicy.from_json((root / "policy").read_bytes())
code = ObjectRef.from_json((root / "code").read_bytes())
provider = MockComputeProvider(balance=5, drop_next_acquire_response=True)
control = LocalControlService(provider, LocalDirBackend(root / "objects"), root / "control", require_grant_for_paid=False)
control.register_inputs(spec.compute_spec_sha256(), code)
(root / sys.argv[2]).touch()
deadline = time.monotonic() + 15
while not (root / "go").exists():
    assert time.monotonic() < deadline
    time.sleep(.005)
(root / (sys.argv[2] + ".submitting")).touch()
try:
    state = control.submit_experiment(spec, policy)
except BudgetExceededError:
    assert not provider.acquire_calls
    print("denied")
else:
    assert len(provider.acquire_calls) == 1
    print(state.track_id)
"""


def test_p10_process_lock(cli_lab: Lab) -> None:
    lab = cli_lab
    for name, value in (("spec", lab.spec), ("policy", lab.policy), ("code", lab.code)):
        (lab.root / name).write_bytes(value.to_json())
    with ExitStack() as stack:
        procs = [
            stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-c", CONTENDER, str(lab.root), name],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for name in ("first", "second")
        ]
        for proc in procs:
            stack.callback(proc.kill)
        wait(lambda: all((lab.root / name).exists() for name in ("first", "second")))
        with lab.control.store.lock:
            (lab.root / "go").touch()
            wait(lambda: len(list(lab.root.glob("*.submitting"))) == 2)
            assert not lab.control.store.data.tracks
        results = [p.communicate(timeout=20)[0].strip() for p in procs]
        assert all(p.returncode == 0 for p in procs)
    assert (lab.root / "control" / "control.lock").exists()
    assert (lab.root / "control" / "control.wal").is_file()
    lab.reload()
    data = lab.control.store.data
    (key,) = data.tracks
    assert sorted(results) == sorted(["denied", key])
    assert len(data.leases) == len(data.attempts) == 1
    _, attempt, lease = lab.control.store.current(key)
    assert (
        attempt.request_id == lease.request_id and lease.state is L.ALLOCATION_UNKNOWN
    )
    assert lease.reserved_remaining == 5 and lab.control.ledger.available == 0
