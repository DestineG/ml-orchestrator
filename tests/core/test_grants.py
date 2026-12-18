from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from test_control import Rig, extra_target
from test_control import rig as rig  # noqa: PLC0414
from test_relay import finish, placement
from test_relay import warm as warm  # noqa: PLC0414

from ml_orch.contracts.enums import LeaseState as L
from ml_orch.core import (
    BudgetGrant,
    GrantExceededError,
    LocalControlService,
    RightSizingAdvisor,
    WorkflowEngine,
    WorkflowNode,
    WorkflowSpec,
    check_grant_admission,
    grant_available,
)
from ml_orch.core.ledger import _LegacyJournal


@pytest.fixture
def require_grant():
    return True


def envelope(r: Rig) -> BudgetGrant:
    return BudgetGrant(
        "g",
        r.service.resolve("default").billing_scope,
        6.1,
        time.time() + 1000,
        acknowledged_best_effort_stop=True,
    )


@pytest.mark.parametrize("field", ["max_spend", "expires_at_s"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_amounts(field, value):
    with pytest.raises(ValueError):
        replace(BudgetGrant("g", "b", 1, 2), **{field: value})


@pytest.mark.parametrize(
    "changes",
    [
        {"revoked": True},
        {"billing_scope": "other"},
        {"allowed_targets": ("other",)},
        {"bound_workflow_id": "other"},
        {"acknowledged_best_effort_stop": False},
        {"expires_at_s": 1},
        {"expires_at_s": time.time() + 50},
        {"max_single_job_spend": 5},
        {"max_spend": 5},
    ],
)
def test_paid_admission(rig: Rig, changes):
    s = rig.service
    s.create_grant(replace(envelope(rig), **changes))
    with pytest.raises(GrantExceededError):
        s.submit_experiment(rig.spec, rig.policy, grant_id="g")
    assert not s.list_leases() and not rig.provider.acquire_calls


def test_hops_and_updates(rig: Rig):
    s = rig.service
    s.create_grant(replace(envelope(rig), allow_resume=False))
    for hop in range(3):
        state = s.submit_experiment(rig.spec, rig.policy, grant_id="g")
        with pytest.raises(GrantExceededError):
            s.update_policy(state.track_id, replace(rig.policy, max_cu=7))
        with pytest.raises(GrantExceededError):
            s.update_policy(state.track_id, replace(rig.policy, hard_deadline_s=2000))
        assert finish(rig, state).lease_state is L.RELEASE_PENDING
        assert s.reconcile_track(state.track_id).lease_state is L.RELEASED
        g = s.get_grant("g")
        assert (
            0 < g.spent < 0.1
            and grant_available(g, s.list_leases()) == g.max_spend - g.spent
        )
        with pytest.raises(GrantExceededError):
            s.resume_experiment(state.track_id, allow_restart_from_scratch=True)
    assert len(s.list_tracks("default")) == 3 and rig.reload().get_grant("g") == g


def test_competing_reservations(rig: Rig):
    s = rig.service
    s.create_grant(
        billing_scope=envelope(rig).billing_scope,
        max_spend=3,
        grant_id="g",
        expires_at_s=time.time() + 1000,
        acknowledged_best_effort_stop=True,
    )

    def submit(service):
        try:
            service.submit_experiment(
                rig.spec, replace(rig.policy, max_cu=2), grant_id="g"
            )
            return True
        except GrantExceededError:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(submit, [s, rig.reload()])) == 1
    assert len(s.list_tracks()) == 1


def test_warm_chain(warm: Rig):
    s = warm.service
    s.create_grant(envelope(warm))
    a = s.submit_experiment(warm.spec, warm.policy, grant_id="g")
    b = s.submit_experiment(warm.spec, warm.policy, relay=placement(a), grant_id="g")
    finish(warm, a)
    running = s.get_experiment_state(b.track_id)
    assert running.lease_id == a.lease_id
    finish(warm, running)
    (idle,) = s.list_leases()
    assert idle.state is L.IDLE
    s.store.save(lease=replace(idle, hold_started_at_s=time.time() - 120))
    before = s.get_grant("g").spent
    c = s.submit_experiment(warm.spec, warm.policy, grant_id="g")
    assert c.lease_id == a.lease_id and s.get_grant("g").spent >= before + 120 / 3600
    finish(warm, c)
    assert s.revoke_grant("g").revoked
    assert s.list_leases()[0].state is L.RELEASED


@pytest.mark.parametrize("mode", ["revoked", "exhausted", "forbidden"])
def test_no_idle_hold(warm: Rig, mode):
    s = warm.service
    g = replace(envelope(warm), allow_warm_reuse=mode != "forbidden")
    if mode == "exhausted":
        warm.policy = replace(warm.policy, max_cu=0.1)
        g = replace(g, max_spend=0.1)
    s.create_grant(g)
    state = s.submit_experiment(warm.spec, warm.policy, grant_id="g")
    if mode == "revoked":
        s.revoke_grant("g")
    finish(warm, state)
    assert s.list_leases()[0].state in (L.RELEASE_PENDING, L.RELEASED)
    assert not warm.provider.recycle_calls and s.get_grant("g").spent > 0
    if mode == "forbidden":
        with pytest.raises(GrantExceededError):
            check_grant_admission(
                g,
                [],
                billing_scope=g.billing_scope,
                target_id="default",
                supports_native_deadline=True,
                needed_amount=1,
                duration_s=1,
                requires_warm_reuse=True,
            )


def test_revoke_active(rig: Rig):
    s = rig.service
    s.create_grant(envelope(rig))
    s.submit_experiment(rig.spec, rig.policy, grant_id="g")
    s.revoke_grant("g", stop_active=True)
    assert rig.stops


def test_workflow_and_advisor(rig: Rig):
    s = rig.service
    s.add_target(extra_target(rig, "free", free=True))
    advisor = RightSizingAdvisor(s)
    engine = WorkflowEngine(s, advisor=advisor)
    node = WorkflowNode("job", rig.spec, rig.policy, candidate_targets=("default",))
    wf = engine.submit_workflow(WorkflowSpec((node,), grant_id="g"))
    s.create_grant(replace(envelope(rig), bound_workflow_id=wf.workflow_id))
    args = (rig.spec, rig.policy, ["default", "free"])
    assert advisor.rank_targets(*args, grant_id="g") == ["free"]
    assert advisor.rank_targets(*args, grant_id="g", workflow_id=wf.workflow_id) == [
        "free",
        "default",
    ]
    engine.tick_workflow(wf.workflow_id)
    (track,) = s.list_tracks()
    assert track.grant_id == "g" and track.workflow_id == wf.workflow_id
    s.revoke_grant("g")
    with pytest.raises(GrantExceededError, match="wrong billing scope"):
        s.submit_experiment(rig.spec, rig.policy, target_id="free", grant_id="g")
    free = s.submit_experiment(rig.spec, rig.policy, target_id="free")
    assert s.store.current(free.track_id)[2].grant_id is None
    assert s.get_grant("g").spent == 0


def test_target_inputs(rig: Rig):
    seen = []

    def resolve(spec, target):
        seen.append(target.storage_namespace_id)
        return rig.code, (), None

    s = LocalControlService(
        state_dir=rig.path / "targets",
        targets=[
            replace(extra_target(rig, k, free=True), storage_namespace_id=k)
            for k in ("a", "b")
        ],
        input_resolver=lambda spec: pytest.fail("legacy resolver called"),
        target_input_resolver=resolve,
    )
    s.submit_experiment(rig.spec, rig.policy, target_id="a")
    engine = WorkflowEngine(s)
    wf = engine.submit_workflow(
        WorkflowSpec((WorkflowNode("job", rig.spec, rig.policy, target_id="b"),))
    )
    engine.tick_workflow(wf.workflow_id)
    assert seen == ["a", "b"]


def test_revoke_during_recycle(warm: Rig):
    s = warm.service
    s.create_grant(envelope(warm))
    state = s.submit_experiment(warm.spec, warm.policy, grant_id="g")
    reset = warm.provider.recycle_hook

    def revoke(key, config):
        reset(key, config)
        s.revoke_grant("g")

    warm.provider.recycle_hook = revoke
    finish(warm, state)
    assert s.get_grant("g").revoked and s.list_leases()[0].state is L.RELEASED


def test_legacy_grants_retained(rig: Rig):
    g = envelope(rig)
    legacy = _LegacyJournal({}, {}, {}, {}, None, None, None, 0, 0, grants={"g": g})
    assert _LegacyJournal.from_json(legacy.to_json()).migrate().grants == {"g": g}


def test_strict_direct_and_legacy_workflow(rig):
    s = rig.service
    assert s.ledger.require_grant
    with pytest.raises(GrantExceededError, match="grant: paid"):
        rig.start()
    with pytest.raises(GrantExceededError):
        s.ledger.reserve("unbound", 1)
    engine = WorkflowEngine(s)
    wf = engine.submit_workflow(
        WorkflowSpec((WorkflowNode("job", rig.spec, rig.policy, target_id="default"),))
    )
    node = WorkflowEngine(rig.reload()).tick_workflow(wf.workflow_id).nodes["job"]
    assert node.error_signature.startswith("grant:") and not rig.provider.acquire_calls


def test_billing_does_not_release_grant(rig):
    s = rig.service
    g = s.create_grant(envelope(rig))
    s.submit_experiment(rig.spec, rig.policy, grant_id="g")
    (lease,) = s.list_leases()
    bill = rig.provider.get_billing()
    s.ledger.record_billed_delta(
        lease.request_id,
        5,
        observation_id="charge",
        snapshot=replace(bill, balance=5, observed_at_s=bill.observed_at_s + 1),
    )
    assert grant_available(g, s.list_leases()) == pytest.approx(0.1)
    with pytest.raises(GrantExceededError, match="grant: grant balance"):
        s.submit_experiment(rig.spec, replace(rig.policy, max_cu=1), grant_id="g")


def test_idle_hold_excludes_unsettled(warm):
    s = warm.service
    s.create_grant(envelope(warm))
    finish(warm, s.submit_experiment(warm.spec, warm.policy, grant_id="g"))
    (lease,) = s.list_leases()
    grant = s.get_grant("g")
    assert lease.realized_unsettled > 0
    assert grant_available(grant, [lease]) == pytest.approx(
        grant.max_spend - grant.spent - lease.active_segment_cap
    )


@pytest.mark.parametrize("phase", [L.ALLOCATING, L.BOOTSTRAPPING, L.OCCUPIED])
def test_crash_before_send_revoked(rig, monkeypatch, phase):
    s = rig.service
    s.create_grant(envelope(rig))
    monkeypatch.setattr(s, "_launch", s.store.state)
    key = s.submit_experiment(rig.spec, rig.policy, grant_id="g").track_id
    _, _, lease = s.store.current(key)
    if phase != L.ALLOCATING:
        desc = rig.provider.acquire(lease.request_id, rig.spec.hardware)
        s.store.save(
            lease=replace(lease, descriptor=desc, state=phase, acquire_sent=True)
        )
    count = len(rig.provider.acquire_calls)
    s.revoke_grant("g")
    state = rig.reload().reconcile_track(key)
    assert state.lease_state is L.RELEASED
    assert len(rig.provider.acquire_calls) == count and not rig.starts


@pytest.mark.parametrize(
    "field", ["heartbeat_timeout_s", "authorized_duration_s", "hard_deadline_s"]
)
def test_revoked_extensions(rig, field):
    s = rig.service
    s.create_grant(envelope(rig))
    key = s.submit_experiment(rig.spec, rig.policy, grant_id="g").track_id
    s.revoke_grant("g")
    with pytest.raises(GrantExceededError):
        s.update_policy(
            key, replace(rig.policy, **{field: getattr(rig.policy, field) + 1})
        )


def test_revoke_attempts_all_tracks(rig, monkeypatch):
    from ml_orch.contracts.errors import GenerationConflictError

    s = rig.service
    s.create_grant(envelope(rig))
    keys = [
        s.submit_experiment(
            rig.spec, replace(rig.policy, max_cu=2), grant_id="g"
        ).track_id
        for _ in range(2)
    ]
    seen = []

    def stop(key):
        seen.append(key)
        if len(seen) == 1:
            raise OSError

    monkeypatch.setattr(s, "stop_experiment", stop)
    with pytest.raises(GenerationConflictError, match="failed to stop"):
        s.revoke_grant("g", stop_active=True)
    assert set(keys) == set(seen) and s.get_grant("g").revoked


@pytest.mark.parametrize(
    "binding,reason",
    [
        ({"allowed_targets": ("other",)}, "target outside grant"),
        ({"bound_workflow_id": "other"}, "wrong workflow"),
    ],
)
def test_free_plan_bindings(rig, binding, reason):
    s = rig.service
    free = extra_target(rig, "free", free=True)
    s.add_target(free)
    s.create_grant(
        replace(
            envelope(rig),
            billing_scope=free.billing_scope,
            note="plan:digest",
            **binding,
        )
    )
    with pytest.raises(GrantExceededError, match=reason):
        s.submit_experiment(rig.spec, rig.policy, target_id="free", grant_id="g")
    assert not s.list_tracks()


def test_free_resume_rejects_plan_transfer(rig):
    s = rig.service
    s.add_target(extra_target(rig, "free", free=True))
    s.create_grant(replace(envelope(rig), note="plan:digest"))
    with pytest.raises(GrantExceededError, match="wrong billing scope"):
        s.submit_experiment(rig.spec, rig.policy, target_id="free", grant_id="g")
    state = s.submit_experiment(rig.spec, rig.policy, target_id="free")
    finish(rig, state)
    with pytest.raises(GrantExceededError, match="unknown grant"):
        s.resume_experiment(state.track_id, grant_id="missing")
    with pytest.raises(GrantExceededError, match="cannot be transferred"):
        s.resume_experiment(
            state.track_id,
            target_id="default",
            grant_id="g",
            allow_restart_from_scratch=True,
        )
    assert not rig.provider.acquire_calls
    with pytest.raises(GrantExceededError, match="wrong billing scope"):
        s.resume_experiment(
            state.track_id, grant_id="g", allow_restart_from_scratch=True
        )


@pytest.mark.parametrize("cap", [None, 1])
def test_unsent_allocation_rechecks_rate(rig, monkeypatch, cap):
    s = rig.service
    s.create_grant(envelope(rig))
    rig.provider.rate_per_hour = 1
    monkeypatch.setattr(s, "_launch", s.store.state)
    state = s.submit_experiment(rig.spec, replace(rig.policy, max_cu=cap), grant_id="g")
    assert state.lease_state is L.ALLOCATING and not s.list_leases()[0].acquire_sent
    rig.provider.rate_per_hour = 100
    result = rig.reload().reconcile_track(state.track_id)
    assert result.lease_state is L.RELEASED and not rig.provider.acquire_calls
    assert not rig.starts


def test_refusal_scrubbed_in_wal(rig, monkeypatch):
    from ml_orch.contracts.errors import TargetUnavailableError

    s = rig.service
    s.create_grant(envelope(rig))

    def fail(*args):
        raise TargetUnavailableError("quota refused Bearer hidden-data")

    monkeypatch.setattr(rig.provider, "acquire", fail)
    with pytest.raises(TargetUnavailableError):
        s.submit_experiment(rig.spec, rig.policy, grant_id="g")
    assert b"hidden-data" not in s.store.path.read_bytes()


@pytest.mark.parametrize("balance,expect_idle", [(10, True), (0.13, False)])
def test_tight_warm_hold_preserves_account_debt(warm, balance, expect_idle):
    # The hold costs .125 and the segment costs about .017. Only the account
    # still needs to reserve both after the grant has been debited.
    warm.provider.balance = balance
    service = warm.service
    service.create_grant(replace(envelope(warm), max_spend=0.15))
    state = service.submit_experiment(
        warm.spec, replace(warm.policy, max_cu=0.1), grant_id="g"
    )
    finish(warm, state)
    assert (service.list_leases()[0].state is L.IDLE) is expect_idle
