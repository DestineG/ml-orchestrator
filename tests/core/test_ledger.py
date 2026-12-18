import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from ml_orch.contracts.compute import AllocationCapabilities, HardwareRequirement
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import (
    BillingUnit,
    ProviderInstanceState,
    ResourceOwnership,
)
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.errors import BudgetExceededError
from ml_orch.core.ledger import BudgetLedger, ControlStateStore
from ml_orch.core.state_machines import AttemptStateMachine, LeaseStateMachine
from ml_orch.providers.compute.mock import DEFAULT_CAPABILITIES, MockComputeProvider


def test_transition_graphs() -> None:
    for prev in L:
        for nxt in L:
            if nxt in LeaseStateMachine.edges[prev]:
                LeaseStateMachine.assert_transition(prev, nxt)
            else:
                with pytest.raises(ValueError):
                    LeaseStateMachine.assert_transition(prev, nxt)
        assert LeaseStateMachine.is_terminal(prev) == (prev is L.RELEASED)
    for old in A:
        for new in A:
            if new in AttemptStateMachine.edges[old]:
                AttemptStateMachine.assert_transition(old, new)
            else:
                with pytest.raises(ValueError):
                    AttemptStateMachine.assert_transition(old, new)
        assert AttemptStateMachine.is_terminal(old) == (
            old in {A.STOPPED, A.FAILED, A.SUCCEEDED, A.LOST, A.FROZEN_CONFLICT}
        )
    AttemptStateMachine.assert_transition(A.PREPARING, A.STOPPED)
    AttemptStateMachine.assert_transition(A.STARTING, A.DRAINING)
    with pytest.raises(ValueError):
        AttemptStateMachine.assert_transition(A.PREPARING, A.RUNNING)
    with pytest.raises(ValueError):
        LeaseStateMachine.assert_transition(L.UNKNOWN, L.RELEASED)


def test_budget_race_and_recovery(tmp_path: Path) -> None:
    p = MockComputeProvider(balance=11)
    ledger = BudgetLedger(
        ControlStateStore(tmp_path), require_grant_for_paid=False, safety_buffer=1
    )
    ledger.update_account(p.get_billing())
    barrier = Barrier(8)

    def admit(i: int) -> str | None:
        barrier.wait()
        try:
            return ledger.reserve(str(i), 5, 1).request_id
        except BudgetExceededError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        admitted = [key for key in pool.map(admit, range(8)) if key is not None]
    assert len(admitted) == 2
    assert ledger.available == 0
    p.deduct_billing(2)
    ledger.record_billed_delta(
        admitted[0], 2, observation_id="charge", snapshot=p.get_billing()
    )
    ledger.record_billed_delta(admitted[0], 2, observation_id="charge")
    ledger.store.path.with_suffix(".tmp").write_bytes(b"incomplete")
    recovered = BudgetLedger(ControlStateStore(tmp_path), require_grant_for_paid=False)
    assert recovered.store.data == ledger.store.data
    assert recovered.account_balance == 9 and recovered.available == 0
    assert recovered.store.data.billing_scopes["default"].unattributed_cu == 0
    assert recovered.store.data.leases[admitted[0]].reserved_remaining == 3
    with pytest.raises(BudgetExceededError):
        recovered.reserve("another", 0.01)


def test_shared_free_and_tunnels(tmp_path: Path) -> None:
    caps = replace(
        DEFAULT_CAPABILITIES,
        billing_unit=BillingUnit.NONE,
        preemptible=False,
        resource_ownership=ResourceOwnership.SHARED_RESERVED,
        allocation=AllocationCapabilities(True, True, True, True),
    )
    p = MockComputeProvider(caps)
    ledger = BudgetLedger(ControlStateStore(tmp_path), require_grant_for_paid=False)
    ledger.update_account(p.get_billing())
    assert ledger.reserve("id", 999).reserved_remaining == 0
    assert p.reconcile("id") is None
    lease = p.acquire("id", HardwareRequirement())
    assert p.acquire("id", HardwareRequirement()) == lease
    assert p.reconcile("id") == lease and p.active_assignments == 1
    key = lease.lease_id
    p.connect(key, 80)
    with pytest.raises(RuntimeError, match="429: Already-active tunnel"):
        p.connect(key, 80)
    p.connect(key, 80, force=True)
    p.disconnect(key)
    p.connect(key, 80)
    p.mark_unhealthy(key, "hot")
    assert p.inspect(key).state is ProviderInstanceState.UNHEALTHY
    p.release(key)
    assert p.inspect(key).state is ProviderInstanceState.ABSENT
    assert p.get_billing().rate_per_hour == 0


def _try_reserve(path: Path, key: str, barrier: Barrier) -> bool:
    ledger = BudgetLedger(ControlStateStore(path), require_grant_for_paid=False)
    barrier.wait(timeout=30)
    try:
        ledger.reserve(key, 5)
    except BudgetExceededError:
        return False
    return True


def test_process_admission_serialized(tmp_path: Path) -> None:
    ledger = BudgetLedger(ControlStateStore(tmp_path), require_grant_for_paid=False)
    ledger.update_account(MockComputeProvider(balance=5).get_billing())
    ctx = multiprocessing.get_context("spawn")
    with (
        ctx.Manager() as manager,
        ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool,
    ):
        barrier = manager.Barrier(2)
        futures = [
            pool.submit(_try_reserve, tmp_path, key, barrier) for key in ("a", "b")
        ]
        assert sum(job.result(timeout=60) for job in futures) == 1
    assert ledger.available == 0
    assert len(ControlStateStore(tmp_path).data.leases) == 1
    assert not list(tmp_path.glob("control.*.tmp"))


def test_billing_unattributed_and_replay(tmp_path: Path) -> None:
    ledger = BudgetLedger(ControlStateStore(tmp_path), require_grant_for_paid=False)
    initial = MockComputeProvider(balance=20).get_billing()
    ledger.update_account(initial)
    for key in ("a", "b", "closed"):
        lease = ledger.reserve(key, 5)
        if key == "closed":
            ledger.store.save(
                lease=lease.transition(L.RELEASE_PENDING).transition(L.RELEASED)
            )
    snapshot = replace(initial, balance=8, observed_at_s=initial.observed_at_s + 1)
    ledger.update_account(snapshot)
    recovered = BudgetLedger(ControlStateStore(tmp_path), require_grant_for_paid=False)
    recovered.update_account(replace(snapshot, balance=0))
    recovered.update_account(initial)
    d = recovered.store.data
    scope = d.billing_scopes["default"]
    assert scope.billing == snapshot and scope.account_balance == 8
    assert scope.last_observed_at_s == snapshot.observed_at_s
    assert scope.unattributed_cu == 12
    assert all(l.billed_since_reserve == 0 for l in d.leases.values())
    assert recovered.available == -2
    with pytest.raises(ValueError):
        recovered.record_billed_delta("a", 13, observation_id="excess")
    recovered.record_billed_delta("a", 3, observation_id="debit")
    recovered.record_billed_delta("b", 3, observation_id="debit")
    assert recovered.available == 1
    assert recovered.store.data.billing_scopes["default"].unattributed_cu == 9


def test_store_mutex_shared(tmp_path):
    assert ControlStateStore(tmp_path)._mutex is ControlStateStore(tmp_path)._mutex
