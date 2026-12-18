from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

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
    BudgetExceededError,
    GenerationConflictError,
    IdempotencyConflictError,
    PolicyFrozenError,
    TargetUnavailableError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.core import LocalControlService
from ml_orch.core.ledger import ControlStateStore, LeaseRecord
from ml_orch.providers.compute.mock import MockComputeProvider


@pytest.fixture
def warm(rig: Rig) -> Rig:
    rig.policy = replace(rig.policy, allow_warm_reuse=True, max_cu=2, max_usd=2)

    def reset(key: str, config: NodeBootstrapConfig) -> None:
        assert config.env["ML_ORCH_LEASE_ID"] == key
        rig.health = replace(
            rig.health,
            lease_epoch=int(config.env["ML_ORCH_LEASE_EPOCH"]),
            handoff_token=config.env["ML_ORCH_HANDOFF_TOKEN"],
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
        require_grant_for_paid=False,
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
            assert lease.realized_unsettled >= cost
            assert lease.initial_reservation == pytest.approx(
                2 + lease.realized_unsettled
            )
            before = s.ledger.available
            warm.provider.deduct_billing(lease.realized_unsettled)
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


def test_parallel_relay_dispatch_after_unlock(warm: Rig) -> None:
    s = warm.service
    predecessor = warm.start()
    barrier = Barrier(2, timeout=5)
    dispatch = s._dispatch_relay_queue

    def synchronized() -> None:
        assert getattr(s.store._operation, "key", None) is None
        barrier.wait()
        dispatch()

    def submit(key: str) -> TrackState:
        return s.submit_experiment(
            warm.spec,
            warm.policy,
            relay=replace(placement(predecessor), idempotency_key=key),
        )

    with (
        patch.object(s, "_dispatch_relay_queue", synchronized),
        ThreadPoolExecutor(2) as pool,
    ):
        states = list(pool.map(submit, ["one", "two"]))
    assert len(s.store.data.relay_queue) == 2
    assert all(state.attempt_state is A.PENDING for state in states)
    with pytest.raises(GenerationConflictError, match="queued relays"):
        s.remove_target("default")


def test_detached_resume_ignores_successor_changes(warm: Rig) -> None:
    s = warm.service
    first = warm.start()
    finish(warm, first)
    second = warm.start()
    assert second.lease_id == first.lease_id
    with s.store.track_lock(first.track_id):
        other = warm.reload()
        other.update_policy(second.track_id, replace(warm.policy, max_cu=3))
        resumed = s.resume_experiment(first.track_id, allow_restart_from_scratch=True)
    assert resumed.generation == 2 and resumed.lease_id != second.lease_id


@pytest.mark.parametrize("cancel", [True, False])
def test_resume_unbound_queue(warm: Rig, cancel: bool) -> None:
    s = warm.service
    first = warm.start()
    queued = s.submit_experiment(warm.spec, warm.policy, relay=placement(first))
    if cancel:
        s.stop_experiment(queued.track_id)
    else:
        finish(warm, first, M.TERMINAL_FAILED)
    assert s.store.snapshot(queued.track_id)[2] is None
    resumed = s.resume_experiment(queued.track_id, allow_restart_from_scratch=True)
    assert resumed.generation == 2 and resumed.lease_state is L.OCCUPIED


@pytest.mark.parametrize("watchdog", [False, True])
def test_cold_boot_rejects_reuse(warm: Rig, watchdog: bool) -> None:
    caps = replace(
        warm.provider.capabilities(),
        supports_self_release=not watchdog,
        supports_idle_watchdog=watchdog,
    )
    s = warm.service
    with patch.object(warm.provider, "capabilities", return_value=caps):
        first = s.submit_experiment(
            warm.spec, replace(warm.policy, allow_warm_reuse=False)
        )
        with pytest.raises(GenerationConflictError):
            s.submit_experiment(warm.spec, warm.policy, relay=placement(first))
        with pytest.raises(PolicyFrozenError):
            s.update_policy(first.track_id, warm.policy)
        assert finish(warm, first).lease_state is L.RELEASE_PENDING


@pytest.mark.parametrize("token", [None, "wrong"])
def test_missing_handoff_proof(warm: Rig, token: str | None) -> None:
    first = warm.start()

    def recycle(key: str, config: NodeBootstrapConfig) -> None:
        warm.health = replace(warm.health, lease_epoch=1, handoff_token=token)

    warm.provider.recycle_hook = recycle
    assert finish(warm, first).lease_state is L.RELEASED


@pytest.mark.parametrize(
    "terminal", [A.SUCCEEDED, A.STOPPED, A.FAILED, A.LOST, A.FROZEN_CONFLICT]
)
def test_direct_release_spend_once(warm: Rig, terminal: A) -> None:
    s = warm.service
    state = s.submit_experiment(warm.spec, replace(warm.policy, allow_warm_reuse=False))
    key = state.track_id
    lease = s.store.current(key)[2]
    s.store.save(lease=replace(lease, segment_started_at_s=time.time() - 9000))
    if terminal is A.LOST:
        warm.provider.preempt_lease(state.lease_id or "")
    elif terminal is A.FROZEN_CONFLICT:
        warm.storage.publish(state, warm.doc(M.TERMINAL_STOPPED))
        warm.storage.publish(state, replace(warm.doc(M.TERMINAL_FAILED), seq=11))
    else:
        warm.storage.publish(state, warm.doc(M("TERMINAL_" + terminal.value)))
    assert s.reconcile_track(key).attempt_state is terminal
    s.reconcile_track(key)
    s.reconcile_track(key)
    track, attempt, _ = warm.reload().store.current(key)
    assert attempt.segment_closed and track.spent_cu == 2
    if terminal is A.FAILED:
        with pytest.raises(BudgetExceededError):
            s.resume_experiment(key, allow_restart_from_scratch=True)


def test_ambiguous_increase_closes_at_larger_cap(warm: Rig) -> None:
    s = warm.service
    first = warm.start()
    lease = s.list_leases()[0]
    s.store.save(lease=replace(lease, segment_started_at_s=time.time() - 18000))
    with (
        patch.object(s.broker, "call", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        s.update_policy(first.track_id, replace(warm.policy, max_cu=4))
    warm.frozen = True
    finish(warm, first)
    track, attempt, lease = s.store.current(first.track_id)
    assert attempt.segment_closed and track.spent_cu == lease.realized_unsettled == 4


@pytest.mark.parametrize("relay", [True, False])
def test_unfunded_warm_claim_never_falls_back(warm: Rig, relay: bool) -> None:
    s = warm.service
    first = warm.start()
    finish(warm, first)
    idle = s.list_leases()[0]
    assert idle.hold_started_at_s and idle.active_segment_cap == pytest.approx(
        450 / 3600
    )
    s.store.save(lease=replace(idle, hold_started_at_s=time.time() - 3600))
    warm.provider.balance = 2.5
    if relay:
        failed = s.submit_experiment(
            warm.spec, warm.policy, relay=placement(first, True)
        )
        assert s.store.snapshot(failed.track_id)[1].error_signature == "budget_exceeded"
    else:
        with pytest.raises(BudgetExceededError):
            warm.start()
    assert (
        len(warm.provider.acquire_calls) == 1 and s.list_leases()[0].state is L.RELEASED
    )


def test_paired_idle_debit_does_not_credit_successor(warm: Rig) -> None:
    s = warm.service
    finish(warm, warm.start())
    idle = s.list_leases()[0]
    before = warm.provider.balance
    warm.provider.deduct_billing(idle.realized_unsettled + 0.05)
    debit = before - warm.provider.balance
    s.ledger.record_billed_delta(
        idle.request_id,
        debit,
        observation_id="hold",
        snapshot=warm.provider.get_billing(),
    )
    idle = s.list_leases()[0]
    assert idle.billed_since_reserve == pytest.approx(0.05)
    start = time.time() - 360
    s.store.save(lease=replace(idle, hold_started_at_s=start))
    warm.start()
    bound = s.list_leases()[0]
    assert bound.segment_started_at_s and bound.hold_started_at_s is None
    burn = (bound.segment_started_at_s - start) / 3600
    assert bound.realized_unsettled == pytest.approx(burn - 0.05)
    assert bound.billed_since_reserve == 0 and bound.active_segment_cap == 2
    assert bound.reserved_remaining == pytest.approx(2 + burn - 0.05)
    assert (
        bound.reserved_at_observation_s
        == s.store.data.billing_scopes[bound.billing_scope].last_observed_at_s
    )


def test_settlement_epoch_and_rollback(warm: Rig) -> None:
    s = warm.service
    first = warm.start()
    track, attempt, lease = s.store.current(first.track_id)
    scope = s.store.data.billing_scopes[lease.billing_scope]
    scope = replace(scope, unpaired_last_drop=0.1, unattributed_cu=0.1)
    older = replace(
        lease,
        request_id="0",
        state=L.IDLE,
        owner_track_id=None,
        owner_attempt_id=None,
        realized_unsettled=0.1,
    )
    leases = {"0": older}
    assert s.ledger._settle(scope, leases) == scope and leases["0"] == older
    older = replace(older, reserved_at_observation_s=0.0)
    assert scope.billing
    scope = replace(scope, billing=replace(scope.billing, balance=0.0))
    with s.store.lock:
        d = s.store.data
        s.store.commit(
            replace(
                d,
                leases={**d.leases, "0": older},
                billing_scopes={lease.billing_scope: scope},
            )
        )
    closed = s.ledger.close_segment(
        track, replace(attempt, state=A.STOPPED), s.resolve("default")
    )
    assert closed.state is L.RELEASE_PENDING
    assert s.store.data.leases["0"] == older
    assert s.store.data.billing_scopes[lease.billing_scope] == scope


@pytest.mark.parametrize("error", [OSError, GenerationConflictError, RuntimeError])
def test_dispatch_continues_after_error(warm: Rig, error: type[Exception]) -> None:
    s = warm.service
    first = warm.start()
    for key in ("q1", "q2"):
        s.submit_experiment(
            warm.spec, warm.policy, relay=replace(placement(first), idempotency_key=key)
        )
    with patch.object(s, "_dispatch_entry", side_effect=[error(), None]) as one:
        s._dispatch_relay_queue()
        assert one.call_count == 2


def test_concurrent_claim_keeps_queue(warm: Rig) -> None:
    s = warm.service
    first = warm.start()
    queued = s.submit_experiment(warm.spec, warm.policy, relay=placement(first))
    with patch.object(s, "_dispatch_relay_queue"):
        finish(warm, first)
    idle = s.list_leases()[0]

    def lost(*args: object) -> bool:
        s.store.save(lease=replace(idle, state=L.RECYCLING))
        return False

    with patch.object(s, "_claim", lost):
        s._dispatch_relay_queue()
    assert s.store.state(queued.track_id).attempt_state is A.PENDING
    assert len(s.store.data.relay_queue) == 1


def test_release_pending_drops_request_lock(warm: Rig) -> None:
    first = warm.start()
    finish(warm, first, M.TERMINAL_FAILED)
    s = warm.service
    lease = s.list_leases()[0]
    release = s.reconciler.release

    def checked(request_id: str) -> LeaseRecord:
        assert request_id not in getattr(s.store._operation, "req_locks", set())
        return release(request_id)

    with patch.object(s.reconciler, "release", checked):
        assert s.reconciler.reconcile_lease(lease.request_id).state is L.RELEASED


def test_debit_clamps_roundoff(warm: Rig) -> None:
    warm.start()
    s = warm.service
    lease = s.list_leases()[0]
    with s.store.lock:
        d = s.store.data
        scope = d.billing_scopes[lease.billing_scope]
        assert scope.billing
        scope = replace(
            scope,
            billing=replace(
                scope.billing, observed_at_s=scope.billing.observed_at_s + 1
            ),
            unpaired_last_drop=0.1,
            unattributed_cu=0.3 - 0.2,
        )
        s.store.commit(replace(d, billing_scopes={lease.billing_scope: scope}))
    s.ledger.record_billed_delta(lease.request_id, 0.1, observation_id="fraction")
    assert s.store.data.billing_scopes[lease.billing_scope].unattributed_cu == 0


def test_update_policy_rejects_reduction_below_accrued_spend(warm: Rig) -> None:
    warm.policy = replace(
        warm.policy,
        heartbeat_timeout_s=60,
        authorized_duration_s=3600,
        hard_deadline_s=7200,
        max_cu=None,
    )
    first = warm.start()
    s = warm.service
    lease = s.list_leases()[0]
    with s.store.lock:
        d = s.store.data
        aged = replace(
            lease,
            segment_started_at_s=time.time() - 3600.0,
            acquired_at_s=time.time() - 3600.0,
        )
        s.store.commit(replace(d, leases={**d.leases, lease.request_id: aged}))
    shorter = replace(
        warm.policy,
        heartbeat_timeout_s=10,
        authorized_duration_s=30,
        hard_deadline_s=60,
        max_cu=None,
    )
    with pytest.raises(PolicyFrozenError):
        s.update_policy(first.track_id, shorter)
    attempt = s.store.current(first.track_id)[1]
    assert attempt.reserved_budget == pytest.approx(lease.active_segment_cap)


def test_dispatch_preserves_second_queued_relay_after_head_transient_error(
    warm: Rig,
) -> None:
    s = warm.service
    first = warm.start()
    second = s.submit_experiment(
        warm.spec, warm.policy, relay=replace(placement(first), idempotency_key="r2")
    )
    third = s.submit_experiment(
        warm.spec, warm.policy, relay=replace(placement(first), idempotency_key="r3")
    )
    with patch.object(s, "_dispatch_relay_queue"):
        finish(warm, first)
    orig_claim = s._claim
    calls = 0

    def flaky_claim(*args: object) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("transient billing outage")
        return orig_claim(*args)  # type: ignore[arg-type]

    with patch.object(s, "_claim", flaky_claim):
        s._dispatch_relay_queue()
    assert s.store.state(second.track_id).attempt_state is A.PENDING
    assert s.store.state(third.track_id).attempt_state is A.PENDING
    assert len(s.store.data.relay_queue) == 2


def test_poll_once_policy_recovery_preserves_accrued_spend_floor(warm: Rig) -> None:
    from ml_orch.contracts.runtime_api import (
        RuntimeStateResponse,
        StateQuery,
        UpdatePolicyBody,
        UpdatePolicyRequest,
    )

    warm.policy = replace(
        warm.policy,
        heartbeat_timeout_s=60,
        authorized_duration_s=3600,
        hard_deadline_s=7200,
        max_cu=None,
    )
    first = warm.start()
    s = warm.service
    _t, a, lease = s.store.current(first.track_id)
    shorter = replace(
        warm.policy,
        policy_rev=1,
        heartbeat_timeout_s=10,
        authorized_duration_s=30,
        hard_deadline_s=60,
        max_cu=None,
    )
    fence = a.fence(lease)
    req = UpdatePolicyRequest(
        f"policy-{a.attempt_id}-1", UpdatePolicyBody(fence, 0, shorter)
    )
    with s.store.lock:
        d = s.store.data
        aged_lease = replace(
            lease,
            segment_started_at_s=time.time() - 3600.0,
            acquired_at_s=time.time() - 3600.0,
        )
        pending_attempt = replace(
            a,
            pending_policy=req,
            pending_policy_ambiguous=True,
            previous_reservation=a.reserved_budget,
            pending_reservation=60.0 / 3600.0,
        )
        s.store.commit(
            replace(
                d,
                attempts={**d.attempts, a.attempt_id: pending_attempt},
                leases={**d.leases, lease.request_id: aged_lease},
            )
        )
    assert lease.lease_id is not None

    def observe(_query: StateQuery) -> RuntimeStateResponse:
        return RuntimeStateResponse(fence, A.RUNNING, 5, 4, 20, 1)

    with patch.object(s.broker.clients[lease.lease_id], "get_state", observe):
        s.poll_track(first.track_id, log_offset=None)
    _, after_a, after_l = s.store.current(first.track_id)
    assert after_a.pending_policy is None
    assert after_a.reserved_budget >= 1.0
    assert after_l.active_segment_cap >= 1.0
