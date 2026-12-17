"""Declarative local control surface. Explicit polling and recovery, no background threads."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import (
    BillingSnapshot,
    ComputeProvider,
    HardwareRequirement,
    NodeBootstrapConfig,
)
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import BillingUnit as B
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.enums import IsolationMode
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.errors import (
    BudgetExceededError,
    GenerationConflictError,
    HardwareIncompatibleError,
    MlOrchError,
    PolicyFrozenError,
    PolicyRevConflictError,
    StorageIntegrityError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import (
    ControlService,
    ExperimentPolicy,
    ExperimentSpec,
    TrackState,
)
from ml_orch.contracts.storage import ObjectRef, StorageBackend

from .broker import HttpBroker
from .ledger import AttemptRecord, BudgetLedger, ControlStateStore, TrackRecord
from .reconciler import Reconciler, verify
from .state_machines import AttemptStateMachine

Inputs = tuple[ObjectRef, tuple[ObjectRef, ...], ObjectRef | None]


class LocalControlService(ControlService):
    def __init__(
        self,
        provider: ComputeProvider,
        storage: StorageBackend,
        state_dir: str | Path | ControlStateStore,
        *,
        input_resolver: Callable[[ExperimentSpec], Inputs] | None = None,
        bootstrap_config: NodeBootstrapConfig | None = None,
        remote_port: int = 8080,
        safety_buffer: float | None = None,
        drain_timeout_s: int = 60,
        broker: HttpBroker | None = None,
    ) -> None:
        self.provider = provider
        self.storage = storage
        self.store = (
            state_dir
            if isinstance(state_dir, ControlStateStore)
            else ControlStateStore(state_dir)
        )
        self.ledger = BudgetLedger(self.store, safety_buffer=safety_buffer)
        self.broker = broker or HttpBroker(
            provider, self.store, remote_port=remote_port
        )
        if self.broker.store is not self.store or self.broker.provider is not provider:
            raise ValueError("broker must share provider and state store")
        self.reconciler = Reconciler(provider, storage, self.store, self.broker)
        self.input_resolver = input_resolver
        self._inputs: dict[str, Inputs] = {}
        self.bootstrap_config = bootstrap_config or NodeBootstrapConfig(
            ("python3", "-m", "ml_orch.node.runtime_service")
        )
        self.drain_timeout_s = drain_timeout_s

    def register_inputs(
        self,
        spec_sha256: str,
        code_ref: ObjectRef,
        dataset_refs: tuple[ObjectRef, ...] = (),
        initial_weights_ref: ObjectRef | None = None,
    ) -> None:
        self._inputs[spec_sha256] = (code_ref, dataset_refs, initial_weights_ref)

    def get_experiment_state(self, track_id: str) -> TrackState:
        return self.store.state(track_id)

    def _refresh(self) -> None:
        unit = self.provider.capabilities().billing_unit
        snapshot = self.provider.get_billing()
        if unit is B.NONE:
            snapshot = BillingSnapshot(B.NONE, None, 0, time.time(), 0)
        if (
            not snapshot
            or snapshot.billing_unit != unit
            or (unit is not B.NONE and snapshot.balance is None)
        ):
            raise BudgetExceededError("account balance unavailable")
        self.ledger.update_account(snapshot)

    def _amount(self, policy: ExperimentPolicy, rate: float) -> float:
        unit = self.provider.capabilities().billing_unit
        if unit is B.NONE:
            return 0.0
        cap = policy.max_cu if unit is B.CU else policy.max_usd
        required = rate * (policy.hard_deadline_s / 3600.0)
        if cap is None:
            return required
        if cap <= 0 or cap < required:
            raise BudgetExceededError("budget cannot fund the hard deadline")
        return cap

    def submit_experiment(
        self,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        *,
        target_id: str | None = None,
    ) -> TrackState:
        del target_id
        inputs = (
            self.input_resolver(spec)
            if self.input_resolver
            else self._inputs[spec.compute_spec_sha256()]
        )
        with self.store.lock:
            return self._begin(
                TrackRecord(uuid4().hex, spec, policy, uuid4().hex, *inputs)
            )

    def _begin(self, t: TrackRecord) -> TrackState:
        key = t.track_id
        a = AttemptRecord(
            t.attempt_id,
            self.store.data.generations.get(key, 0) + 1,
            uuid4().hex,
            t.resume_anchor,
        )
        # Validate all scientific input bindings and wire size before admission.
        api.StartJobBody(
            api.GenerationFence("pending", a.attempt_id, a.generation),
            key,
            t.spec,
            t.policy,
            t.code_ref,
            t.dataset_refs,
            t.initial_weights_ref,
            a.resume_from,
        )
        for ref in (t.code_ref, *t.dataset_refs, t.initial_weights_ref):
            if ref and self.storage.head(ref.object_id) != ref:
                raise StorageIntegrityError(ref.object_id)
        caps = self.provider.capabilities()
        if not caps.supports_port_forward or (
            t.spec.hardware.requires_cgroup_v2_isolation
            and not caps.supports_cgroup_v2_isolation
        ):
            raise UnsupportedCapabilityError()
        rate = self.provider.estimate_rate_per_hour(t.spec.hardware)
        self._refresh()
        self.ledger.reserve(
            a.request_id, self._amount(t.policy, rate), rate, track=t, attempt=a
        )
        self.broker.emit(key, E.LEASE_STATE_CHANGED, L.ALLOCATING.value)
        self.broker.emit(key, E.ATTEMPT_STATE_CHANGED, A.PENDING.value)
        return self._launch(key)

    @staticmethod
    def _check(health: api.HealthzResponse, hw: HardwareRequirement) -> None:
        health.require_compatible()
        suitable = sum(
            g.healthy
            and g.free_memory_bytes >= hw.min_gpu_memory_bytes
            and (hw.gpu_model is None or hw.gpu_model == g.model)
            for g in health.gpu_info
        )
        if (
            not health.storage_proxy_ready
            or suitable < hw.gpu_count
            or health.ram_free_bytes < hw.min_ram_bytes
            or health.disk_free_bytes < hw.min_disk_bytes
            or health.shm_free_bytes < hw.min_shm_bytes
            or (
                hw.requires_cgroup_v2_isolation
                and health.isolation_mode is not IsolationMode.CGROUP_V2
            )
        ):
            raise HardwareIncompatibleError()

    def _launch(self, key: str) -> TrackState:
        t, a, l = self.store.current(key)
        before = self.store.state(key)
        if a.state is A.FROZEN_CONFLICT:
            raise GenerationConflictError("frozen attempt")
        if l.state is L.ALLOCATING:
            if l.acquire_sent:
                # A crash after intent publication may have lost the reply.
                self.store.save(lease=l.transition(L.ALLOCATION_UNKNOWN))
                self.broker.changes(before)
                return self.reconcile_track(key)
            l = replace(l, acquire_sent=True)
            self.store.save(lease=l)
            try:
                desc = self.provider.acquire(l.request_id, t.spec.hardware)
                if desc.request_id != l.request_id:
                    raise GenerationConflictError()
            except (
                UnsupportedCapabilityError,
                HardwareIncompatibleError,
                BudgetExceededError,
            ) as exc:
                self.store.save(
                    lease=l.transition(L.RELEASE_PENDING).transition(L.RELEASED),
                    attempt=replace(a, state=A.FAILED, error_signature=str(exc)),
                )
                self.broker.changes(before)
                raise
            except (OSError, MlOrchError, RuntimeError, ValueError):
                self.store.save(lease=l.transition(L.ALLOCATION_UNKNOWN))
                self.broker.changes(before)
                return self.store.state(key)
            l = replace(l.transition(L.BOOTSTRAPPING), descriptor=desc)
            self.store.save(lease=l)
            self.broker.changes(before)
            before = self.store.state(key)
        fence = a.fence(l)
        if l.state is L.BOOTSTRAPPING:
            try:
                assert l.descriptor
                env = dict(self.bootstrap_config.env)
                env.update(
                    ML_ORCH_LEASE_ID=fence.lease_id,
                    ML_ORCH_ATTEMPT_ID=a.attempt_id,
                    ML_ORCH_GENERATION=str(a.generation),
                    ML_ORCH_TRACK_ID=key,
                )
                if l.descriptor.gpu_ids:
                    env["ML_ORCH_GPU_IDS"] = env["CUDA_VISIBLE_DEVICES"] = ",".join(
                        l.descriptor.gpu_ids
                    )
                if l.descriptor.expires_at_s is not None:
                    env["ML_ORCH_LEASE_EXPIRES_AT_S"] = str(l.descriptor.expires_at_s)
                self.provider.bootstrap(
                    fence.lease_id, replace(self.bootstrap_config, env=env)
                )
                health = self.broker.call(fence.lease_id, lambda c: c.healthz())
                self._check(health, t.spec.hardware)
            except Exception as exc:
                self.store.save(
                    lease=l.transition(L.RELEASE_PENDING),
                    attempt=replace(a, state=A.FAILED, error_signature=str(exc)),
                )
                self.broker.changes(before)
                self.reconciler.reconcile_track(key)
                raise
            l = l.transition(L.IDLE)
            self.store.save(lease=l)
            self.broker.changes(before)
            before = self.store.state(key)
        if l.state is L.IDLE:
            l = l.transition(L.OCCUPIED)
            self.store.save(lease=l)
            self.broker.changes(before)
            before = self.store.state(key)
        body = api.StartJobBody(
            fence,
            key,
            t.spec,
            t.policy,
            t.code_ref,
            t.dataset_refs,
            t.initial_weights_ref,
            a.resume_from,
        )
        request = api.StartJobRequest("start-" + a.attempt_id, body)
        try:
            receipt = self.broker.call(fence.lease_id, lambda c: c.start_job(request))
            receipt.fence.require_current(fence)
        except (OSError, MlOrchError, ValueError):
            if l.state is L.OCCUPIED:
                self.store.save(
                    lease=l.transition(L.UNKNOWN), attempt=replace(a, state=A.UNKNOWN)
                )
                self.broker.changes(before)
            return self.store.state(key)
        if l.state is L.UNKNOWN:
            l = l.transition(L.OCCUPIED)
        if a.state is A.PENDING:
            AttemptStateMachine.assert_transition(a.state, A.PREPARING)
        self.store.save(
            attempt=replace(a, state=A.PREPARING, start_accepted=True), lease=l
        )
        self.broker.last_seen[fence] = self.broker.clock()
        self.broker.changes(before)
        return self.store.state(key)

    def abandon_allocation(self, track_id: str) -> TrackState:
        return self.reconciler.abandon_allocation(track_id)

    def reconcile_track(self, track_id: str) -> TrackState:
        with self.store.lock:
            _, a, l = self.store.current(track_id)
            if a.state is A.FROZEN_CONFLICT:
                return self.reconciler.reconcile_track(track_id)
            if l.state is L.ALLOCATION_UNKNOWN:
                self.reconciler.reconcile_track(track_id)
                _t, a, l = self.store.current(track_id)
                if l.state is L.ALLOCATION_UNKNOWN:
                    return self.store.state(track_id)
            if l.state in (L.ALLOCATING, L.BOOTSTRAPPING, L.IDLE):
                return self._launch(track_id)
            if l.state in (L.OCCUPIED, L.UNKNOWN) and not a.start_accepted:
                state = self._launch(track_id)
                if state.attempt_state is not A.UNKNOWN:
                    return state
            if (
                l.state in (L.OCCUPIED, L.UNKNOWN)
                and a.start_accepted
                and not AttemptStateMachine.is_terminal(a.state)
            ):
                try:
                    if a.stop and a.state is not A.DRAINING:
                        return self.stop_experiment(track_id)
                    if a.pending_policy and not a.stop and a.state is not A.DRAINING:
                        self.update_policy(track_id, a.pending_policy.body.policy)
                except (OSError, PolicyFrozenError):
                    pass
            return self.reconciler.reconcile_track(
                track_id, channel_reachable=l.state is L.OCCUPIED and a.start_accepted
            )

    def poll_track(self, track_id: str, *, log_offset: int | None = 0) -> TrackState:
        with self.store.lock:
            t, a, l = self.store.current(track_id)
            if (
                not a.start_accepted
                or not l.lease_id
                or l.state not in (L.OCCUPIED, L.UNKNOWN)
                or AttemptStateMachine.is_terminal(a.state)
            ):
                return self.reconcile_track(track_id)
            observed = self.broker.poll_once(
                l.lease_id, a.fence(l), log_offset=log_offset
            )
            if (
                observed and AttemptStateMachine.is_terminal(observed.state)
            ) or self.store.state(track_id).attempt_state is A.UNKNOWN:
                return self.reconciler.reconcile_track(track_id)
            if (
                observed
                and observed.authorized_remaining_s <= t.policy.heartbeat_timeout_s
            ):
                self.broker.emit(
                    track_id, E.BUDGET_WARNING, "authorization nearing deadline"
                )
            return self.store.state(track_id)

    def update_policy(self, track_id: str, policy: ExperimentPolicy) -> TrackState:
        with self.store.lock:
            t, a, l = self.store.current(track_id)
            before = self.store.state(track_id)
            if (
                not a.start_accepted
                or a.stop
                or a.state is A.DRAINING
                or AttemptStateMachine.is_terminal(a.state)
            ):
                raise PolicyFrozenError()
            fence = a.fence(l)
            if policy.policy_rev == t.policy.policy_rev:
                policy = replace(policy, policy_rev=t.policy.policy_rev + 1)
            body = api.UpdatePolicyBody(fence, t.policy.policy_rev, policy)
            request = api.UpdatePolicyRequest(
                f"policy-{a.attempt_id}-{policy.policy_rev}", body
            )
            if a.pending_policy and a.pending_policy != request:
                raise PolicyRevConflictError()
            old = self._amount(t.policy, l.estimated_rate_per_hour)
            amount = self._amount(policy, l.estimated_rate_per_hour)
            if not a.pending_policy:
                if amount > old:
                    self._refresh()
                    l = self.store.data.leases[a.request_id]
                    if self.ledger.available < amount - old:
                        self.broker.emit(
                            track_id,
                            E.BUDGET_WARNING,
                            "policy increase exceeds available balance",
                        )
                        raise BudgetExceededError()
                a = replace(a, pending_policy=request)
                l = replace(l, initial_reservation=max(old, amount))
                self.store.save(attempt=a, lease=l)
            try:
                reply = self.broker.call(
                    fence.lease_id, lambda c: c.update_policy(request)
                )
                reply.fence.require_current(fence)
                if reply.policy_rev != policy.policy_rev:
                    raise PolicyRevConflictError()
            except MlOrchError:
                self.store.save(
                    attempt=replace(a, pending_policy=None),
                    lease=replace(l, initial_reservation=old),
                )
                raise
            self.store.save(
                track=replace(t, policy=policy),
                attempt=replace(a, pending_policy=None),
                lease=replace(l, initial_reservation=amount),
            )
            self.broker.changes(before)
            return self.store.state(track_id)

    def stop_experiment(self, track_id: str) -> TrackState:
        with self.store.lock:
            _t, a, l = self.store.current(track_id)
            before = self.store.state(track_id)
            if AttemptStateMachine.is_terminal(a.state):
                return before
            if not a.start_accepted:
                raise GenerationConflictError("job acceptance unresolved")
            fence = a.fence(l)
            request = a.stop or api.StopJobRequest(
                "stop-" + a.attempt_id, api.StopJobBody(fence, self.drain_timeout_s)
            )
            a = replace(a, stop=request)
            self.store.save(attempt=a)
            reply = self.broker.call(fence.lease_id, lambda c: c.stop_job(request))
            reply.fence.require_current(fence)
            if AttemptStateMachine.is_terminal(reply.state):
                return self.reconciler.reconcile_track(track_id)
            if l.state is L.UNKNOWN:
                l = l.transition(L.OCCUPIED)
            self.store.save(attempt=replace(a, state=A.DRAINING), lease=l)
            self.broker.changes(before)
            return self.store.state(track_id)

    def resume_experiment(
        self,
        track_id: str,
        *,
        allow_restart_from_scratch: bool = False,
        target_id: str | None = None,
    ) -> TrackState:
        del target_id
        with self.store.lock:
            t, a, l = self.store.current(track_id)
            if a.state is A.FROZEN_CONFLICT or not AttemptStateMachine.is_terminal(
                a.state
            ):
                raise GenerationConflictError("active or frozen attempt")
            if l.state is L.RELEASE_PENDING:
                l = self.reconciler.release(l.request_id)
            if l.state is not L.RELEASED:
                raise GenerationConflictError("release unconfirmed")
            if self.reconciler.check_conflict(track_id):
                raise GenerationConflictError("conflicting terminal manifests")
            self.reconciler.recheck_lost(track_id)
            t, _, _ = self.store.current(track_id)
            if not t.resume_anchor and not allow_restart_from_scratch:
                raise ValueError("no verified resume anchor")
            if t.resume_anchor:
                verify(self.storage, t.resume_anchor)
            return self._begin(
                replace(t, attempt_id=uuid4().hex, latest_manifest_ref=None, result=())
            )
