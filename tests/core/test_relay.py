from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414 - register the shared HTTP fixture

from ml_orch.contracts import RelayPlacement
from ml_orch.contracts.compute import NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import BillingUnit as B
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind as M
from ml_orch.contracts.errors import (
    GenerationConflictError,
    IdempotencyConflictError,
    TargetUnavailableError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.core import LocalControlService
from ml_orch.core.ledger import ControlStateStore
from ml_orch.providers.compute.mock import MockComputeProvider


@pytest.fixture
def warm(rig: Rig) -> Rig:
    rig.policy = replace(rig.policy, allow_warm_reuse=True, max_cu=2, max_usd=2)

    def reset(key: str, config: NodeBootstrapConfig) -> None:
        assert config.env["ML_ORCH_LEASE_ID"] == key
        rig.health = replace(
            rig.health, lease_epoch=int(config.env["ML_ORCH_LEASE_EPOCH"])
        )

    rig.provider.recycle_hook = reset
    return rig


def placement(state: TrackState, fallback: bool = False) -> RelayPlacement:
    assert state.attempt_id
    return RelayPlacement(
        state.track_id, state.attempt_id, "relay-" + state.attempt_id, fallback
    )


def finish(r: Rig, state: TrackState, kind: M = M.TERMINAL_SUCCEEDED) -> TrackState:
    r.storage.publish(state, r.doc(kind))
    return r.service.reconcile_track(state.track_id)


@pytest.mark.parametrize("kind", [M.TERMINAL_STOPPED, M.TERMINAL_SUCCEEDED])
def test_successor_and_late_conflict(warm: Rig, kind: M) -> None:
    s = warm.service
    first = warm.start()
    conflict = warm.doc(M.TERMINAL_FAILED)
    relay = placement(first)
    second = s.submit_experiment(warm.spec, warm.policy, relay=relay)
    assert (
        second.attempt_state is A.PENDING
        and second.lease_id is second.lease_state is None
    )
    assert s.submit_experiment(warm.spec, warm.policy, relay=relay) == second
    with pytest.raises(IdempotencyConflictError):
        s.submit_experiment(replace(warm.spec, seed=4), warm.policy, relay=relay)
    assert finish(warm, first, kind).lease_state is None
    running = s.get_experiment_state(second.track_id)
    assert running.lease_id == first.lease_id and running.lease_state is L.OCCUPIED
    assert running.attempt_state is A.PREPARING
    assert warm.starts[-1].lease_epoch == 1 and len(warm.provider.acquire_calls) == 1
    assert (
        warm.reload().submit_experiment(warm.spec, warm.policy, relay=relay) == running
    )
    warm.storage.publish(first, replace(conflict, seq=11))
    assert s.reconcile_track(first.track_id).attempt_state is A.FROZEN_CONFLICT
    assert s.get_experiment_state(second.track_id) == running
    _, old, lease = s.store.current(first.track_id)
    with pytest.raises(GenerationConflictError):
        old.require_active_on(lease)
    assert old.fence(lease) == warm.starts[0].fence


def test_cancel_and_failed_predecessor(warm: Rig) -> None:
    first = warm.start()
    s = warm.service
    queued = s.submit_experiment(warm.spec, warm.policy, relay=placement(first))
    assert s.stop_experiment(queued.track_id).attempt_state is A.STOPPED
    assert not warm.stops and not s.store.data.relay_queue
    assert finish(warm, first, M.TERMINAL_FAILED).lease_state is L.RELEASE_PENDING
    assert s.reconcile_track(first.track_id).lease_state is L.RELEASED
    assert not warm.provider.recycle_calls


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("fault", ["recycle", "absent", "drain", "epoch"])
def test_affinity_loss(warm: Rig, fault: str, fallback: bool) -> None:
    s = warm.service
    first = warm.start()
    queued = s.submit_experiment(
        warm.spec, warm.policy, relay=placement(first, fallback)
    )
    if fault == "drain":
        s.drain_target("default")
    elif fault == "absent":
        warm.provider.preempt_lease(first.lease_id or "")
        s.reconcile_track(first.track_id)
    else:
        warm.provider.fail_next_recycle = fault == "recycle"
        if fault == "epoch":
            warm.provider.recycle_hook = None
        finish(warm, first)
    state = s.get_experiment_state(queued.track_id)
    if fallback and fault != "drain":
        assert state.attempt_state is A.PREPARING and state.lease_id != first.lease_id
    else:
        assert state.attempt_state is A.FAILED and len(warm.provider.acquire_calls) == 1
    assert not s.store.data.relay_queue


def test_idle_pool_and_limits(warm: Rig) -> None:
    target = replace(warm.service.resolve("default"), max_active_leases=2)
    s = warm.service = LocalControlService(
        state_dir=warm.path,
        targets=[target],
        input_resolver=lambda spec: (warm.code, (), None),
    )
    one = warm.start()
    two = warm.start()
    with pytest.raises(TargetUnavailableError):
        warm.start()
    finish(warm, two)
    warm.starts.reverse()
    finish(warm, one)
    earlier = s.store.current(two.track_id)[2]
    s.store.save(lease=replace(earlier, cached_digests=()))
    assert warm.start().lease_id == one.lease_id
    s.store.save(lease=replace(earlier, idle_until_s=1))
    assert s.sweep_idle()[0].state is L.RELEASED
    finish(warm, s.store.state(warm.starts[-1].track_id))
    assert s.release_idle_leases()[0].state is L.RELEASED
    assert all(l.state is L.RELEASED for l in s.list_leases())


def test_resume_idle(warm: Rig) -> None:
    first = warm.start()
    finish(warm, first)
    state = warm.service.resume_experiment(
        first.track_id, allow_restart_from_scratch=True, relay=placement(first)
    )
    assert (
        state.generation == 2
        and state.lease_id == first.lease_id
        and state.lease_state is L.OCCUPIED
    )
    assert (
        warm.service.resume_experiment(
            first.track_id, allow_restart_from_scratch=True, relay=placement(first)
        )
        == state
    )


@pytest.mark.parametrize("expired", [True, False])
def test_recovery(warm: Rig, expired: bool) -> None:
    first = warm.start()
    reset = warm.provider.recycle_hook

    def crash(key: str, config: NodeBootstrapConfig) -> None:
        raise SystemExit

    warm.provider.recycle_hook = crash
    with pytest.raises(SystemExit):
        finish(warm, first)
    l = warm.service.list_leases()[0]
    assert l.state is L.RECYCLING and l.handoff and not l.owner_attempt_id
    if expired:
        warm.service.store.save(lease=replace(l, recycle_started_at_s=1))
    warm.provider.recycle_hook = reset
    s = warm.reload()
    s.reconcile_all()
    assert s.list_leases()[0].state is (L.RELEASED if expired else L.IDLE)
    assert len(warm.provider.recycle_calls) == (1 if expired else 2)


@pytest.mark.parametrize("unit", list(B))
def test_liability(warm: Rig, unit: B) -> None:
    old = warm.provider
    warm.provider = MockComputeProvider(
        replace(old.capabilities(), billing_unit=unit),
        balance=10,
        recycle_hook=old.recycle_hook,
        connect_url_factory=old.connect_url_factory,
    )
    warm.path = warm.path / unit.value
    s = warm.service = warm.reload()
    current = warm.start()
    for i in range(6):
        queued = s.submit_experiment(warm.spec, warm.policy, relay=placement(current))
        finish(warm, current)
        track, _, lease = s.store.current(current.track_id)
        assert (
            lease.lease_epoch == i + 1 and lease.owner_attempt_id == queued.attempt_id
        )
        if unit is B.NONE:
            assert lease.reserved_remaining == track.spent_usd == track.spent_cu == 0
        else:
            cost = track.spent_cu if unit is B.CU else track.spent_usd
            assert 0 < cost < 2
            assert lease.realized_unsettled == pytest.approx(cost)
            assert lease.initial_reservation == pytest.approx(2 + cost)
            before = s.ledger.available
            warm.provider.deduct_billing(cost)
            s.ledger.update_account(warm.provider.get_billing())
            assert s.ledger.available == pytest.approx(before)
            assert s.list_leases()[0].realized_unsettled == pytest.approx(0)
        current = s.store.state(queued.track_id)
    assert len(warm.provider.acquire_calls) == 1


def test_budget_and_policy(warm: Rig) -> None:
    first = warm.start()
    finish(warm, first)
    s = warm.service
    second = warm.start()
    old = s.list_leases()[0]
    s.update_policy(second.track_id, replace(warm.policy, max_cu=3))
    _, a, l = s.store.current(second.track_id)
    assert l.realized_unsettled == old.realized_unsettled > 0
    assert l.active_segment_cap == a.reserved_budget == 3
    queued = s.submit_experiment(
        warm.spec, replace(warm.policy, max_cu=30), relay=placement(second)
    )
    finish(warm, second)
    assert s.store.snapshot(queued.track_id)[1].error_signature == "budget_exceeded"
    assert s.list_leases()[0].state is L.RELEASED


def test_v1_upgrade_and_ownership(warm: Rig) -> None:
    state = warm.start()
    path = warm.service.store.path
    raw = json.loads(path.read_bytes())
    for key in ("schema_version", "relay_queue", "relay_receipts"):
        del raw[key]
    for lease in raw["leases"].values():
        for key in (
            "owner_attempt_id",
            "owner_track_id",
            "active_segment_cap",
            "hardware_profile",
        ):
            del lease[key]
    path.write_text(json.dumps(raw))
    store = ControlStateStore(warm.path)
    _, a, l = store.current(state.track_id)
    assert (
        store.data.schema_version
        == json.loads(path.read_bytes())["schema_version"]
        == 2
    )
    assert l.owner_track_id == a.track_id == state.track_id and not l.reuse_enabled
    assert a.reserved_budget == l.initial_reservation == l.active_segment_cap
    with pytest.raises(GenerationConflictError):
        store.save(lease=replace(l, request_id="duplicate"))
    with pytest.raises(GenerationConflictError):
        store.save(lease=replace(l, state=L.IDLE))


@pytest.mark.parametrize("bad", [b"{", b'{"schema_version":3}'])
def test_invalid_wal(tmp_path: Path, bad: bytes) -> None:
    path = tmp_path / "control.wal"
    path.write_bytes(bad)
    with pytest.raises(ValueError):
        ControlStateStore(tmp_path)
    assert path.read_bytes() == bad


def test_unfunded_hold_releases_immediately(warm: Rig) -> None:
    state = warm.start()
    warm.provider.balance = 0
    assert finish(warm, state).lease_state is L.RELEASED
    assert not warm.provider.recycle_calls
    assert warm.service.store.current(state.track_id)[0].spent_cu > 0


def test_queue_order_and_cold_predecessor(warm: Rig) -> None:
    s = warm.service
    state = s.submit_experiment(warm.spec, replace(warm.policy, allow_warm_reuse=False))
    relay = placement(state)
    first = s.submit_experiment(warm.spec, warm.policy, relay=relay)
    second = s.submit_experiment(
        warm.spec, warm.policy, relay=replace(relay, idempotency_key="later")
    )
    finish(warm, state)
    assert s.store.state(first.track_id).lease_id == state.lease_id
    assert s.store.state(second.track_id).attempt_state is A.PENDING
    finish(warm, s.store.state(first.track_id))
    assert s.store.state(second.track_id).lease_id == state.lease_id
    assert warm.starts[-1].lease_epoch == 2


def test_lag_and_paired_debits(warm: Rig) -> None:
    s = warm.service
    for _ in range(3):
        finish(warm, warm.start())
    lease = s.list_leases()[0]
    debt = lease.realized_unsettled
    assert debt >= 3 / 60
    assert lease.reserved_remaining == pytest.approx(debt + lease.active_segment_cap)
    before = s.ledger.available
    warm.provider.deduct_billing(debt)
    s.ledger.record_billed_delta(
        lease.request_id,
        debt / 2,
        observation_id="paired",
        snapshot=warm.provider.get_billing(),
    )
    assert s.ledger.available == pytest.approx(before)
    assert s.list_leases()[0].realized_unsettled == pytest.approx(0)


def test_dead_idle_skipped(warm: Rig) -> None:
    state = warm.start()
    finish(warm, state)
    warm.provider.preempt_lease(state.lease_id or "")
    warm.health = replace(warm.health, lease_epoch=0)
    assert warm.start().lease_id != state.lease_id
    assert warm.service.store.state(state.track_id).lease_state is L.RELEASED
