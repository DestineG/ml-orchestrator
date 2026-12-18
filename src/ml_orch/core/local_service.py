"""Declarative local control surface. Explicit polling and recovery, no background threads."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ml_orch.contracts import canonical_json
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
from ml_orch.contracts.enums import IsolationMode, StorageVisibility, TargetState
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ProviderInstanceState as P
from ml_orch.contracts.errors import (
    BudgetExceededError,
    GenerationConflictError,
    HardwareIncompatibleError,
    IdempotencyConflictError,
    MlOrchError,
    PolicyFrozenError,
    PolicyRevConflictError,
    StorageIntegrityError,
    TargetUnavailableError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import (
    ControlService,
    ExperimentPolicy,
    ExperimentSpec,
    RelayPlacement,
    TrackState,
)
from ml_orch.contracts.storage import ObjectRef, StorageBackend
from ml_orch.ops.redact import redact_text

from .broker import HttpBroker, InvalidRequestError
from .grants import BudgetGrant, GrantExceededError, grant_reservation
from .ledger import (
    AttemptRecord,
    BillingScopeState,
    BudgetLedger,
    ControlStateStore,
    LeaseRecord,
    RelayQueueEntry,
    RelayReceipt,
    TrackRecord,
)
from .reconciler import Reconciler, verify
from .state_machines import AttemptStateMachine
from .targets import ExecutionTarget, TargetRecord

Inputs = tuple[ObjectRef, tuple[ObjectRef, ...], ObjectRef | None]


class LocalControlService(ControlService):
    def __init__(
        self,
        provider: ComputeProvider | None = None,
        storage: StorageBackend | None = None,
        state_dir: str | Path | ControlStateStore | None = None,
        *,
        targets: Iterable[ExecutionTarget] | None = None,
        startup_margin_s: float = 0,
        target_input_resolver: Callable[[ExperimentSpec, ExecutionTarget], Inputs]
        | None = None,
        input_resolver: Callable[[ExperimentSpec], Inputs] | None = None,
        bootstrap_config: NodeBootstrapConfig | None = None,
        remote_port: int = 8080,
        safety_buffer: float | None = None,
        drain_timeout_s: int = 60,
        require_grant_for_paid: bool = True,
        broker: HttpBroker | None = None,
    ) -> None:
        if state_dir is None or (provider is None) != (storage is None):
            raise ValueError("state_dir and paired adapters required")
        self.provider = provider
        self.storage = storage
        self.store = (
            state_dir
            if isinstance(state_dir, ControlStateStore)
            else ControlStateStore(state_dir)
        )
        self._targets: dict[str, ExecutionTarget] = {}
        self._default: str | None = None
        self.ledger = BudgetLedger(
            self.store, require_grant_for_paid=require_grant_for_paid
        )
        self.broker = broker or HttpBroker(
            provider, self.store, remote_port=remote_port
        )
        if self.broker.store is not self.store or (
            provider is not None and self.broker.provider is not provider
        ):
            raise ValueError("broker must share provider and state store")
        self.broker.resolver = self
        self.reconciler = Reconciler(self, self.store, self.broker)
        self.target_input_resolver = target_input_resolver
        self.input_resolver = input_resolver
        self._inputs: dict[tuple[str, str], Inputs] = {}
        self.bootstrap_config = bootstrap_config or NodeBootstrapConfig(
            ("python3", "-m", "ml_orch.node.runtime_service")
        )
        if provider is not None and storage is not None:
            self.add_target(
                ExecutionTarget(
                    "default",
                    provider,
                    storage,
                    remote_port=remote_port,
                    drain_timeout_s=drain_timeout_s,
                    safety_buffer=safety_buffer or 0,
                    startup_margin_s=startup_margin_s,
                ),
                default=True,
            )
        for target in targets or ():
            self.add_target(target)

    def add_target(
        self, target: ExecutionTarget, *, default: bool = False
    ) -> TargetRecord:
        record = target.record()
        key = record.target_id
        with self.store.lock:
            d = self.store.data
            if not d.targets and "default" in d.billing_scopes:
                if key != "default":
                    raise ValueError("register the legacy default target first")
                d = replace(
                    d,
                    billing_scopes={record.billing_scope: d.billing_scopes["default"]},
                    leases={
                        k: replace(l, billing_scope=record.billing_scope)
                        for k, l in d.leases.items()
                    },
                )
            if key in self._targets:
                raise ValueError("target already registered")
            old = d.targets.get(key)
            if old:
                if (
                    old.state is TargetState.REMOVED
                    or replace(old, state=TargetState.ACTIVE) != record
                ):
                    raise ValueError("target ID removed or identity mismatch")
                record = old
            scope = d.billing_scopes.get(
                record.billing_scope, BillingScopeState(record.billing_unit)
            )
            if scope.billing_unit != record.billing_unit:
                raise ValueError("billing unit mismatch")
            scope = replace(
                scope, safety_buffer=max(scope.safety_buffer, target.safety_buffer)
            )
            self.store.commit(
                replace(
                    d,
                    targets={**d.targets, key: record},
                    billing_scopes={**d.billing_scopes, record.billing_scope: scope},
                )
            )
            if default:
                self._default = key
            if default or not self._targets:
                self.ledger = BudgetLedger(
                    self.store,
                    billing_scope=record.billing_scope,
                    require_grant_for_paid=self.ledger.require_grant,
                )
            self._targets[key] = target
            return record

    def list_targets(self) -> list[TargetRecord]:
        with self.store.lock:
            return list(self.store.data.targets.values())

    def drain_target(self, target_id: str) -> TargetRecord:
        with self.store.lock:
            d = self.store.data
            if d.targets[target_id].state is TargetState.REMOVED:
                raise ValueError("removed target")
            record = replace(d.targets[target_id], state=TargetState.DRAINING)
            for q in d.relay_queue:
                if q.target_id == target_id:
                    d = d.dequeue(
                        replace(
                            d.attempts[q.attempt_id],
                            state=A.FAILED,
                            error_signature="target_draining",
                            detached=True,
                        )
                    )
            pending = {
                k: l.transition(L.RELEASE_PENDING)
                for k, l in d.leases.items()
                if l.target_id == target_id and l.state is L.IDLE
            }
            self.store.commit(
                replace(
                    d,
                    targets={**d.targets, target_id: record},
                    leases={**d.leases, **pending},
                )
            )
        for key in pending:
            self.reconciler.release(key)
        return record

    def remove_target(self, target_id: str) -> TargetRecord:
        return self._transition(target_id, TargetState.REMOVED)

    def _transition(self, key: str, state: TargetState) -> TargetRecord:
        with self.store.lock:
            d = self.store.data
            old = d.targets[key]
            if old.state is TargetState.REMOVED:
                raise ValueError("removed target")
            if state is TargetState.REMOVED and any(
                q.target_id == key for q in d.relay_queue
            ):
                raise GenerationConflictError("queued relays")
            if state is TargetState.REMOVED and any(
                l.target_id == key and l.state is not L.RELEASED
                for l in d.leases.values()
            ):
                raise GenerationConflictError("unsettled leases")
            record = replace(old, state=state)
            self.store.commit(replace(d, targets={**d.targets, key: record}))
            if state is TargetState.REMOVED:
                self._targets.pop(key, None)
                if self._default == key:
                    self._default = None
            return record

    def resolve(self, target_id: str) -> ExecutionTarget:
        with self.store.lock:
            if (
                target_id not in self._targets
                or self.store.data.targets[target_id].state is TargetState.REMOVED
            ):
                raise TargetUnavailableError(target_id)
            return self._targets[target_id]

    def _active(self, target_id: str | None) -> ExecutionTarget:
        with self.store.lock:
            records = self.store.data.targets
            if target_id is None:
                target_id = self._default
            if target_id is None:
                active = [
                    k for k in self._targets if records[k].state is TargetState.ACTIVE
                ]
                if len(active) != 1:
                    raise ValueError("select an active target")
                target_id = active[0]
            if (
                target_id in records
                and records[target_id].state is not TargetState.ACTIVE
            ):
                raise ValueError("inactive target")
            return self.resolve(target_id)

    def create_grant(
        self,
        grant: BudgetGrant | None = None,
        *,
        billing_scope: str | None = None,
        max_spend: float | None = None,
        expires_at_s: float | None = None,
        grant_id: str | None = None,
        allowed_targets: tuple[str, ...] = (),
        allow_warm_reuse: bool = True,
        allow_resume: bool = True,
        max_single_job_spend: float | None = None,
        bound_workflow_id: str | None = None,
        acknowledged_best_effort_stop: bool = False,
        note: str | None = None,
    ) -> BudgetGrant:
        if grant is None:
            if billing_scope is None or max_spend is None or expires_at_s is None:
                raise ValueError("scope, amount and expiration required")
            grant = BudgetGrant(
                grant_id if grant_id is not None else uuid4().hex,
                billing_scope,
                max_spend,
                expires_at_s,
                allowed_targets,
                allow_warm_reuse=allow_warm_reuse,
                allow_resume=allow_resume,
                max_single_job_spend=max_single_job_spend,
                bound_workflow_id=bound_workflow_id,
                acknowledged_best_effort_stop=acknowledged_best_effort_stop,
                created_at_s=time.time(),
                note=note,
            )
        with self.store.lock:
            d = self.store.data
            if grant.grant_id in d.grants:
                raise ValueError("duplicate grant")
            self.store.commit(replace(d, grants={**d.grants, grant.grant_id: grant}))
        return grant

    def get_grant(self, grant_id: str) -> BudgetGrant:
        with self.store.lock:
            return self.store.data.grants[grant_id]

    def list_grants(self) -> list[BudgetGrant]:
        with self.store.lock:
            return list(self.store.data.grants.values())

    def list_tracks(self, target_id: str | None = None) -> list[TrackRecord]:
        with self.store.lock:
            return [
                t
                for t in self.store.data.tracks.values()
                if target_id is None or t.target_id == target_id
            ]

    def list_billing_scopes(self) -> dict[str, BillingScopeState]:
        with self.store.lock:
            return dict(self.store.data.billing_scopes)

    def revoke_grant(self, grant_id: str, *, stop_active: bool = False) -> BudgetGrant:
        with self.store.lock:
            d = self.store.data
            grant = replace(d.grants[grant_id], revoked=True)
            pending = {
                key: lease.transition(L.RELEASE_PENDING)
                for key, lease in d.leases.items()
                if lease.grant_id == grant_id and lease.state is L.IDLE
            }
            self.store.commit(
                replace(
                    d,
                    grants={**d.grants, grant_id: grant},
                    leases={**d.leases, **pending},
                )
            )
        failures = []
        for key in pending:
            try:
                self.reconciler.release(key)
            except Exception:  # noqa: BLE001 - continue independent releases
                failures.append(key)
        if stop_active:
            with self.store.lock:
                d = self.store.data
                keys = [
                    t.track_id
                    for t in d.tracks.values()
                    if t.grant_id == grant_id
                    and d.targets[t.target_id].billing_unit is not B.NONE
                ]
            for key in keys:
                try:
                    with self.store.track_lock(key):
                        current, attempt, _ = self.store.snapshot(key)
                        if (
                            current.grant_id == grant_id
                            and not AttemptStateMachine.is_terminal(attempt.state)
                        ):
                            self.stop_experiment(key)
                except Exception:  # noqa: BLE001 - isolate provider failures
                    failures.append(key)
        if failures:
            raise GenerationConflictError(
                "grant revoked but failed to stop: " + ", ".join(failures)
            )
        return self.get_grant(grant_id)

    def list_leases(self, target_id: str | None = None) -> list[LeaseRecord]:
        with self.store.lock:
            return [
                l
                for l in self.store.data.leases.values()
                if target_id is None or l.target_id == target_id
            ]

    def _release_idle(self, lease: LeaseRecord) -> LeaseRecord:
        with self.store.lock:
            current = self.store.data.leases[lease.request_id]
            if current.state is not L.IDLE or current.lease_epoch != lease.lease_epoch:
                return current
            self.store.save(lease=current.transition(L.RELEASE_PENDING))
        return self.reconciler.release(lease.request_id)

    def release_idle_leases(self, target_id: str | None = None) -> list[LeaseRecord]:
        return [
            self._release_idle(l)
            for l in self.list_leases(target_id)
            if l.state is L.IDLE
        ]

    def sweep_idle(self, target_id: str | None = None) -> list[LeaseRecord]:
        return [
            self._release_idle(l)
            for l in self.list_leases(target_id)
            if l.state is L.IDLE
            and (l.idle_until_s or 0) <= time.time()
            and l.target_id in self._targets
        ]

    def reconcile_all(self) -> list[TrackState]:
        self.sweep_idle()
        for lease in self.list_leases():
            if lease.state is L.RECYCLING and lease.target_id in self._targets:
                self.reconciler.reconcile_lease(lease.request_id)
        self._dispatch_relay_queue()
        with self.store.lock:
            d = self.store.data
            keys = [
                key
                for key in d.tracks
                if not d.attempts[d.tracks[key].attempt_id].detached
            ]

            orphans = [
                req_id
                for req_id, lease in d.leases.items()
                if lease.owner_attempt_id is None and lease.state is L.RELEASE_PENDING
            ]
        states = []
        for key in keys:
            try:
                states.append(self.reconcile_track(key))
            except TargetUnavailableError:
                continue
        for req_id in orphans:
            try:
                self.reconciler.release(req_id)
            except TargetUnavailableError:
                continue
        return states

    def register_inputs(
        self,
        spec_sha256: str,
        code_ref: ObjectRef,
        dataset_refs: tuple[ObjectRef, ...] = (),
        initial_weights_ref: ObjectRef | None = None,
        *,
        target_id: str | None = None,
    ) -> None:
        target = self._active(target_id)
        self._inputs[target.target_id, spec_sha256] = (
            code_ref,
            dataset_refs,
            initial_weights_ref,
        )

    def get_experiment_state(self, track_id: str) -> TrackState:
        with self.store.lock:
            self.resolve(self.store.snapshot(track_id)[0].target_id)
            return self.store.state(track_id)

    def _refresh(self, target: ExecutionTarget | None = None) -> None:
        target = target or self._active(None)
        unit = target.provider.capabilities().billing_unit
        snapshot = target.provider.get_billing() if unit is not B.NONE else None
        if unit is B.NONE:
            snapshot = BillingSnapshot(B.NONE, None, 0, time.time(), 0)
        if (
            not snapshot
            or snapshot.billing_unit != unit
            or (unit is not B.NONE and snapshot.balance is None)
        ):
            raise BudgetExceededError("account balance unavailable")
        self.ledger.for_scope(target.billing_scope).update_account(snapshot)

    def _amount(
        self,
        policy: ExperimentPolicy,
        rate: float,
        target: ExecutionTarget,
        margin: float,
    ) -> float:
        unit = target.provider.capabilities().billing_unit
        if unit is B.NONE:
            return 0.0
        cap = policy.max_cu if unit is B.CU else policy.max_usd
        required = rate * ((policy.hard_deadline_s + margin) / 3600.0)
        if cap is None:
            return required
        if cap <= 0 or cap < required:
            raise BudgetExceededError("budget cannot fund the hard deadline")
        return cap

    def _resolve_inputs(self, target: ExecutionTarget, spec: ExperimentSpec) -> Inputs:
        binding = (target.target_id, spec.compute_spec_sha256())
        if binding in self._inputs:
            return self._inputs[binding]
        if self.target_input_resolver:
            return self.target_input_resolver(spec, target)
        if self.input_resolver:
            return self.input_resolver(spec)
        raise KeyError(binding)

    def submit_experiment(
        self,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        *,
        target_id: str | None = None,
        relay: RelayPlacement | None = None,
        grant_id: str | None = None,
    ) -> TrackState:
        digest = self._digest(
            relay,
            [
                "submit",
                spec.to_dict(),
                policy.to_dict(),
                target_id,
                *([grant_id] if grant_id is not None else []),
            ],
        )
        if relay:
            replay = self._replay(relay, digest)
            if replay:
                return replay
            target_id = self._affinity_target(relay, target_id)
        target = self._active(target_id)
        if grant_id is not None:
            with self.store.lock:
                self.store.data.grant_for_target(grant_id, target, None)
        inputs = self._resolve_inputs(target, spec)
        key = uuid4().hex
        with self.store.track_lock(key):
            started = self._begin(
                TrackRecord(
                    key,
                    spec,
                    policy,
                    uuid4().hex,
                    *inputs,
                    target_id=target.target_id,
                    grant_id=grant_id,
                ),
                relay,
                digest,
            )
        self._dispatch_relay_queue()
        return self.store.state(started.track_id)

    def _submit_workflow_track(
        self,
        track_id: str,
        attempt_id: str,
        target_id: str,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        inputs: Inputs,
        relay: RelayPlacement | None = None,
        workflow_id: str | None = None,
        grant_id: str | None = None,
    ) -> TrackState:
        """Enroll a durable workflow intent using the regular admission path."""
        track = TrackRecord(
            track_id,
            spec,
            policy,
            attempt_id,
            *inputs,
            target_id=target_id,
            grant_id=grant_id,
            workflow_id=workflow_id,
        )
        with self.store.track_lock(track_id):
            with self.store.lock:
                existing = self.store.data.tracks.get(track_id)
                if existing:
                    if existing.attempt_id != attempt_id:
                        raise IdempotencyConflictError()
                    return self.store.state(track_id)
            digest = self._digest(relay, ["workflow", track.to_dict()])
            if relay:
                self._affinity_target(relay, target_id)
            self._begin(track, relay, digest)
        self._dispatch_relay_queue()
        return self.store.state(track_id)

    @staticmethod
    def _digest(relay: RelayPlacement | None, payload: list[object]) -> str:
        return (
            hashlib.sha256(canonical_json([relay.to_dict(), *payload])).hexdigest()
            if relay
            else ""
        )

    def _replay(self, relay: RelayPlacement, digest: str) -> TrackState | None:
        with self.store.lock:
            receipt = self.store.data.relay_receipts.get(relay.idempotency_key)
            if receipt is None:
                return None
            if receipt.digest != digest:
                raise IdempotencyConflictError()
            return self.store.state(receipt.track_id)

    def _affinity_target(self, relay: RelayPlacement, target_id: str | None) -> str:
        with self.store.lock:
            d = self.store.data
            after = d.tracks.get(relay.after_track_id)
            if (
                not after
                or after.attempt_id != relay.after_attempt_id
                or target_id not in (None, after.target_id)
            ):
                raise GenerationConflictError()
            if d.targets[after.target_id].state is not TargetState.ACTIVE:
                raise TargetUnavailableError(after.target_id)
            return after.target_id

    def _begin(
        self, t: TrackRecord, relay: RelayPlacement | None = None, digest: str = ""
    ) -> TrackState:
        key = t.track_id
        target = self._active(t.target_id)
        with self.store.lock:
            generation = self.store.data.generations.get(key, 0) + 1
            self.ledger.for_scope(target.billing_scope).check_grant(
                self.store.data, t, target, 0, is_resume=generation > 1
            )
        a = AttemptRecord(
            t.attempt_id,
            generation,
            None,
            t.resume_anchor,
            track_id=key,
            target_id=t.target_id,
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
            if ref and target.storage.head(ref.object_id) != ref:
                raise StorageIntegrityError(ref.object_id)
        caps = target.provider.capabilities()
        if not caps.supports_port_forward or (
            t.spec.hardware.requires_cgroup_v2_isolation
            and not caps.supports_cgroup_v2_isolation
        ):
            raise UnsupportedCapabilityError()
        warm = (
            t.policy.allow_warm_reuse
            and target.idle_ttl_s > 0
            and caps.supports_recycle
        )
        if relay:
            if not warm:
                raise UnsupportedCapabilityError("warm relay unavailable")
            with self.store.lock:
                replay = self._replay(relay, digest)
                if replay:
                    return replay
                self._affinity_target(relay, t.target_id)
                d = self.store.data
                prior = d.attempts[relay.after_attempt_id]
                lease = d.leases.get(prior.request_id or "")
                if not lease:
                    raise GenerationConflictError()
                if (
                    not lease.hardware_profile
                    or lease.hardware_profile.gpu_count != t.spec.hardware.gpu_count
                ):
                    raise HardwareIncompatibleError()
                eligible = (
                    lease.state
                    in (L.ALLOCATING, L.BOOTSTRAPPING, L.OCCUPIED, L.RECYCLING, L.IDLE)
                    and (lease.owner_attempt_id or lease.last_attempt_id)
                    == prior.attempt_id
                    and (
                        lease.reuse_enabled
                        or not (
                            caps.supports_self_release or caps.supports_idle_watchdog
                        )
                    )
                    and (not prior.stop or prior.detached)
                    and (
                        lease.state is not L.IDLE
                        or (lease.idle_until_s or 0) > time.time()
                    )
                )
                if not eligible and not relay.allow_cold_fallback:
                    raise GenerationConflictError("affinity unavailable")
                entry = RelayQueueEntry(
                    key,
                    a.attempt_id,
                    t.target_id,
                    time.time(),
                    lease.request_id,
                    relay.idempotency_key,
                    relay.allow_cold_fallback,
                )
                self.store.commit_operation(
                    replace(
                        d.enroll(t, a),
                        relay_queue=(*d.relay_queue, entry),
                        relay_receipts={
                            **d.relay_receipts,
                            relay.idempotency_key: RelayReceipt(digest, key),
                        },
                    )
                )
            if not eligible:
                try:
                    return self._cold(t, a, target)
                except (BudgetExceededError, TargetUnavailableError) as exc:
                    reason = (
                        "budget_exceeded"
                        if isinstance(exc, BudgetExceededError)
                        else "relay_lease_lost"
                    )
                    self._fail_queued(entry, reason)
                    raise
            return self.store.state(key)
        if warm:
            self.sweep_idle(t.target_id)
            for candidate in self._candidates(t):
                try:
                    claimed = self._claim(t, a, candidate, target)
                except BudgetExceededError:
                    self._release_idle(candidate)
                    raise
                if claimed:
                    return self._launch(key)
        return self._cold(t, a, target)

    def _segment_amount(
        self, t: TrackRecord, rate: float, target: ExecutionTarget, margin: float
    ) -> float:
        policy = t.policy
        if (
            target.provider.capabilities().billing_unit is B.CU
            and policy.max_cu is not None
        ):
            policy = replace(policy, max_cu=max(0.0, policy.max_cu - t.spent_cu))
        elif (
            target.provider.capabilities().billing_unit is B.USD
            and policy.max_usd is not None
        ):
            policy = replace(policy, max_usd=max(0.0, policy.max_usd - t.spent_usd))
        return self._amount(policy, rate, target, margin)

    def _cold(
        self, t: TrackRecord, a: AttemptRecord, target: ExecutionTarget
    ) -> TrackState:
        key = t.track_id
        rate = target.provider.estimate_rate_per_hour(t.spec.hardware)
        amount = self._segment_amount(t, rate, target, target.startup_margin_s)
        with self.store.mutex("billing", target.billing_scope):
            self._refresh(target)
            self.ledger.for_scope(target.billing_scope).reserve(
                uuid4().hex,
                amount,
                rate,
                track=t,
                attempt=a,
                target=target,
                startup_margin_s=target.startup_margin_s,
                workflow_id=t.workflow_id,
                is_resume=a.generation > 1,
            )
        self.broker.emit(key, E.LEASE_STATE_CHANGED, L.ALLOCATING.value)
        self.broker.emit(key, E.ATTEMPT_STATE_CHANGED, A.PENDING.value)
        return self._launch(key)

    @staticmethod
    def _gpu_matches(required: str | None, actual: str) -> bool:
        if required is None:
            return True
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(required.casefold())}(?![a-z0-9])",
                actual.casefold(),
            )
        )

    @staticmethod
    def _check(health: api.HealthzResponse, hw: HardwareRequirement) -> None:
        health.require_compatible()
        suitable = sum(
            g.healthy
            and g.free_memory_bytes >= hw.min_gpu_memory_bytes
            and LocalControlService._gpu_matches(hw.gpu_model, g.model)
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

    @staticmethod
    def _idle_env(l: LeaseRecord, target: ExecutionTarget) -> dict[str, str]:
        ttl = (
            min(l.idle_ttl_s, target.idle_ttl_s) if l.reuse_enabled or l.handoff else 0
        )
        return {
            "ML_ORCH_IDLE_TTL_S": str(ttl),
            "ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S": str(
                ttl + target.idle_watchdog_margin_s if ttl else 0
            ),
            "ML_ORCH_HANDOFF_TOKEN": l.handoff.token if l.handoff else "",
        }

    def _authorized(
        self,
        t: TrackRecord,
        a: AttemptRecord,
        lease: LeaseRecord,
        target: ExecutionTarget,
        start: api.StartJobRequest | None = None,
    ) -> bool:
        """Publish send intent in the same transaction as the final grant check."""
        with self.store.lock:
            try:
                if lease.state is L.ALLOCATING and not lease.acquire_sent:
                    rate = target.provider.estimate_rate_per_hour(t.spec.hardware)
                    required = self._segment_amount(
                        t, rate, target, target.startup_margin_s
                    )
                    if required > lease.initial_reservation:
                        raise GrantExceededError(
                            "grant: allocation reservation insufficient"
                        )
                self.ledger.for_scope(lease.billing_scope).check_grant(
                    self.store.data,
                    t,
                    target,
                    grant_reservation(lease),
                    exclude_request_id=lease.request_id,
                    is_resume=a.generation > 1,
                    warm=lease.lease_epoch > 0,
                )
                if start:
                    self.store.save(attempt=replace(a, start_intent=start))
                elif lease.state is L.ALLOCATING:
                    self.store.save(lease=replace(lease, acquire_sent=True))
                return True
            except BudgetExceededError as exc:
                pending = lease.transition(L.RELEASE_PENDING)
                local_only = lease.state is L.ALLOCATING
                self.store.save(
                    lease=pending.transition(L.RELEASED) if local_only else pending,
                    attempt=replace(
                        a,
                        state=A.FAILED,
                        detached=local_only,
                        segment_closed=local_only,
                        error_signature=str(exc),
                    ),
                )
        if not local_only:
            self.reconciler.release(lease.request_id)
        return False

    def _launch(self, key: str) -> TrackState:
        t, a, l = self.store.current(key)
        target = self.resolve(t.target_id)
        before = self.store.state(key)
        a.require_active_on(l)
        if a.state is A.FROZEN_CONFLICT:
            raise GenerationConflictError("frozen attempt")
        if l.state is L.ALLOCATING:
            with self.store.request_os_lock(l.request_id):
                t, a, l = self.store.current(key)
                if l.state is not L.ALLOCATING:
                    return self._reconcile_track(key)
                if l.acquire_sent:
                    # A crash after intent publication may have lost the reply.
                    self.store.save(lease=l.transition(L.ALLOCATION_UNKNOWN))
                    self.broker.changes(before)
                    return self._reconcile_track(key)
                if not self._authorized(t, a, l, target):
                    return self.store.state(key)
                l = replace(l, acquire_sent=True)
                try:
                    desc = target.provider.acquire(l.request_id, t.spec.hardware)
                    if desc.request_id != l.request_id:
                        raise GenerationConflictError()
                except (
                    UnsupportedCapabilityError,
                    HardwareIncompatibleError,
                    BudgetExceededError,
                    TargetUnavailableError,
                ) as exc:
                    self.store.save(
                        lease=l.transition(L.RELEASE_PENDING).transition(L.RELEASED),
                        attempt=replace(
                            a,
                            state=A.FAILED,
                            detached=True,
                            error_signature=redact_text(str(exc)),
                        ),
                    )
                    self.broker.changes(before)
                    raise type(exc)(redact_text(str(exc))) from None
                except (OSError, MlOrchError, RuntimeError, ValueError):
                    self.store.save(lease=l.transition(L.ALLOCATION_UNKNOWN))
                    self.broker.changes(before)
                    return self.store.state(key)
                l = replace(
                    l.transition(L.BOOTSTRAPPING),
                    descriptor=desc,
                    acquired_at_s=time.time(),
                    segment_started_at_s=time.time(),
                )
                try:
                    self.store.save(lease=l)
                except GenerationConflictError:
                    orphan_id = f"orphan-{uuid4().hex}"
                    with self.store.lock:
                        d = self.store.data
                        orphan = LeaseRecord(
                            request_id=orphan_id,
                            initial_reservation=l.initial_reservation,
                            estimated_rate_per_hour=l.estimated_rate_per_hour,
                            state=L.RELEASE_PENDING,
                            descriptor=desc,
                            acquire_sent=True,
                            target_id=t.target_id,
                            billing_scope=l.billing_scope,
                        )
                        self.store.commit(
                            replace(d, leases={**d.leases, orphan_id: orphan})
                        )
                    with suppress(OSError, MlOrchError, RuntimeError):
                        self.reconciler.release(orphan_id)
                    raise
            self.broker.changes(before)
            before = self.store.state(key)
        fence = a.fence(l)
        if l.state is L.BOOTSTRAPPING:
            if not a.start_intent and not self._authorized(t, a, l, target):
                return self.store.state(key)
            try:
                assert l.descriptor
                config = target.bootstrap_config or self.bootstrap_config
                env = dict(config.env)
                env.update(self._idle_env(l, target))
                env.update(
                    ML_ORCH_LEASE_ID=fence.lease_id,
                    ML_ORCH_LEASE_EPOCH=str(l.lease_epoch),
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
                target.provider.bootstrap(fence.lease_id, replace(config, env=env))
                health = self.broker.call(
                    fence.lease_id, lambda c: c.healthz(), target_id=t.target_id
                )
                self._check(health, t.spec.hardware)
            except Exception as exc:
                self.store.save(
                    lease=l.transition(L.RELEASE_PENDING),
                    attempt=replace(
                        a, state=A.FAILED, error_signature=redact_text(str(exc))
                    ),
                )
                self.broker.changes(before)
                self.reconciler.reconcile_track(key)
                raise
            l = l.transition(L.IDLE).transition(L.OCCUPIED)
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
            a.lease_epoch,
        )
        request = a.start_intent or api.StartJobRequest("start-" + a.attempt_id, body)
        if not a.start_intent:
            if not self._authorized(t, a, l, target, request):
                return self.store.state(key)
            a = replace(a, start_intent=request)
        try:
            receipt = self.broker.call(
                fence.lease_id, lambda c: c.start_job(request), target_id=t.target_id
            )
            receipt.fence.require_current(fence)
        except InvalidRequestError as exc:
            self.store.save(
                lease=l.transition(L.RELEASE_PENDING),
                attempt=replace(
                    a, state=A.FAILED, error_signature=redact_text(str(exc))
                ),
            )
            self.broker.changes(before)
            self.reconciler.release(l.request_id)
            raise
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
        self.broker.last_seen[t.target_id, fence] = self.broker.clock()
        self.broker.changes(before)
        return self.store.state(key)

    def abandon_allocation(self, track_id: str) -> TrackState:
        return self.reconciler.abandon_allocation(track_id)

    def reconcile_track(self, track_id: str) -> TrackState:
        self._reconcile_track(track_id)
        self._dispatch_relay_queue()
        return self.store.state(track_id)

    def _reconcile_track(self, track_id: str) -> TrackState:
        with self.store.track_lock(track_id):
            _, attempt, lease = self.store.snapshot(track_id)
            if not lease:
                return self.store.state(track_id)
            if attempt.detached or lease.owner_attempt_id != attempt.attempt_id:
                return self.reconciler.reconcile_track(track_id)
            self.resolve(self.store.snapshot(track_id)[0].target_id)
            _, a, l = self.store.current(track_id)
            if a.state is A.FROZEN_CONFLICT:
                return self.reconciler.reconcile_track(track_id)
            if l.state is L.ALLOCATION_UNKNOWN:
                self.reconciler.reconcile_track(track_id)
                _t, a, l = self.store.current(track_id)
                if l.state is L.ALLOCATION_UNKNOWN:
                    return self.store.state(track_id)
            if l.state in (L.ALLOCATING, L.BOOTSTRAPPING):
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
                except (OSError, PolicyFrozenError, GrantExceededError):
                    pass
            return self.reconciler.reconcile_track(
                track_id, channel_reachable=l.state is L.OCCUPIED and a.start_accepted
            )

    def poll_track(self, track_id: str, *, log_offset: int | None = 0) -> TrackState:
        self.sweep_idle()
        self._dispatch_relay_queue()
        self._poll_track(track_id, log_offset)
        self._dispatch_relay_queue()
        return self.store.state(track_id)

    def _poll_track(self, track_id: str, log_offset: int | None) -> TrackState:
        with self.store.track_lock(track_id):
            if self.store.snapshot(track_id)[2] is None:
                return self.store.state(track_id)
            self.resolve(self.store.snapshot(track_id)[0].target_id)
            t, a, l = self.store.current(track_id)
            if (
                not a.start_accepted
                or not l.lease_id
                or l.state not in (L.OCCUPIED, L.UNKNOWN)
                or AttemptStateMachine.is_terminal(a.state)
            ):
                return self._reconcile_track(track_id)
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
        with self.store.track_lock(track_id):
            target = self.resolve(self.store.current(track_id)[0].target_id)
            t, a, l = self.store.current(track_id)
            before = self.store.state(track_id)
            caps = target.provider.capabilities()
            if (
                policy.allow_warm_reuse
                and not l.reuse_enabled
                and (caps.supports_self_release or caps.supports_idle_watchdog)
            ):
                raise PolicyFrozenError()
            if (
                not a.start_accepted
                or a.stop
                or a.state is A.DRAINING
                or AttemptStateMachine.is_terminal(a.state)
            ):
                raise PolicyFrozenError()
            a.require_active_on(l)
            fence = a.fence(l)
            if policy.policy_rev == t.policy.policy_rev:
                policy = replace(policy, policy_rev=t.policy.policy_rev + 1)
            body = api.UpdatePolicyBody(fence, t.policy.policy_rev, policy)
            request = api.UpdatePolicyRequest(
                f"policy-{a.attempt_id}-{policy.policy_rev}", body
            )
            if a.pending_policy and a.pending_policy != request:
                raise PolicyRevConflictError()
            old = (
                a.previous_reservation
                if a.previous_reservation is not None
                else a.reserved_budget
            )
            amount = self._segment_amount(
                replace(t, policy=policy),
                l.estimated_rate_per_hour,
                target,
                l.startup_margin_s,
            )
            unit = target.provider.capabilities().billing_unit
            start = (
                l.segment_started_at_s
                if l.segment_started_at_s is not None
                else l.acquired_at_s
            )
            elapsed = max(0.0, time.time() - start) if start is not None else 0.0
            rate = 0.0 if unit is B.NONE else l.estimated_rate_per_hour
            accrued = min(old, rate * (elapsed + 60.0) / 3600.0)
            if not a.pending_policy and unit is not B.NONE and amount < accrued:
                raise PolicyFrozenError("policy reduction below accrued spend")

            def validate_extension() -> None:
                if (unit is not B.NONE or t.grant_id) and (
                    amount > old
                    or policy.hard_deadline_s > t.policy.hard_deadline_s
                    or policy.authorized_duration_s > t.policy.authorized_duration_s
                    or policy.heartbeat_timeout_s > t.policy.heartbeat_timeout_s
                    or (policy.max_cu or 0) > (t.policy.max_cu or 0)
                    or (policy.max_usd or 0) > (t.policy.max_usd or 0)
                ):
                    if t.grant_id:
                        grant = self.store.data.grants.get(t.grant_id)
                        if (
                            not grant
                            or grant.revoked
                            or grant.expires_at_s <= time.time()
                        ):
                            raise GrantExceededError("grant: inactive grant")
                    self.ledger.for_scope(l.billing_scope).check_grant(
                        self.store.data,
                        replace(t, policy=policy),
                        target,
                        amount,
                        exclude_request_id=l.request_id,
                        is_resume=a.generation > 1,
                        warm=l.lease_epoch > 0,
                    )

            if a.pending_policy:
                with self.store.lock:
                    validate_extension()
            ambiguous = a.pending_policy_ambiguous or a.pending_policy is not None
            if not a.pending_policy:
                with self.store.mutex("billing", target.billing_scope):
                    if amount > old:
                        self._refresh(target)
                    with self.store.lock:
                        l = self.store.data.leases[l.request_id]
                        validate_extension()
                        if amount > old and self.ledger.for_scope(
                            l.billing_scope
                        ).available < max(0.0, amount - l.active_segment_cap):
                            self.broker.emit(
                                track_id,
                                E.BUDGET_WARNING,
                                "policy increase exceeds available balance",
                            )
                            raise BudgetExceededError()
                        # A crash after sending is indistinguishable from a lost response.
                        a = replace(
                            a,
                            pending_policy=request,
                            pending_policy_ambiguous=True,
                            previous_reservation=old,
                            pending_reservation=amount,
                        )
                        l = l.with_cap(max(l.active_segment_cap, amount))
                        self.store.save(attempt=a, lease=l)

            def mark_retry() -> None:
                nonlocal ambiguous
                ambiguous = True

            cleared = a.clear_pending_policy()
            try:
                reply = self.broker.call(
                    fence.lease_id,
                    lambda c: c.update_policy(request),
                    target_id=t.target_id,
                    on_retry=mark_retry,
                )
            except (
                PolicyFrozenError,
                PolicyRevConflictError,
                GenerationConflictError,
                IdempotencyConflictError,
                InvalidRequestError,
            ):
                if not ambiguous:
                    self.store.save(attempt=cleared, lease=l.with_cap(old))
                raise
            reply.fence.require_current(fence)
            if reply.policy_rev != policy.policy_rev:
                raise PolicyRevConflictError()
            elapsed_after = max(0.0, time.time() - start) if start is not None else 0.0
            committed_amount = max(
                amount,
                min(old, rate * (elapsed_after + 60.0) / 3600.0),
            )
            self.store.save(
                track=replace(t, policy=policy),
                attempt=replace(cleared, reserved_budget=committed_amount),
                lease=BudgetLedger._configure(
                    l.with_cap(committed_amount), replace(t, policy=policy), target
                ),
            )
            self.broker.changes(before)
            return self.store.state(track_id)

    def stop_experiment(self, track_id: str) -> TrackState:
        with self.store.track_lock(track_id):
            with self.store.lock:
                _, queued, bound = self.store.snapshot(track_id)
                if not bound:
                    if queued.state is A.PENDING:
                        self.store.commit_operation(
                            self.store.data.dequeue(
                                replace(queued, state=A.STOPPED, detached=True)
                            )
                        )
                    return self.store.state(track_id)
                if bound.state is L.ALLOCATING and not bound.acquire_sent:
                    queued.require_active_on(bound)
                    self.store.save(
                        lease=bound.transition(L.RELEASE_PENDING).transition(
                            L.RELEASED
                        ),
                        attempt=replace(queued, state=A.STOPPED, detached=True),
                    )
                    return self.store.state(track_id)
            target = self.resolve(self.store.current(track_id)[0].target_id)
            _t, a, l = self.store.current(track_id)
            before = self.store.state(track_id)
            if AttemptStateMachine.is_terminal(a.state):
                return before
            if not a.start_accepted:
                raise GenerationConflictError("job acceptance unresolved")
            a.require_active_on(l)
            fence = a.fence(l)
            request = a.stop or api.StopJobRequest(
                "stop-" + a.attempt_id, api.StopJobBody(fence, target.drain_timeout_s)
            )
            a = replace(a, stop=request)
            self.store.save(attempt=a)
            reply = self.broker.call(
                fence.lease_id,
                lambda c: c.stop_job(request),
                target_id=target.target_id,
            )
            reply.fence.require_current(fence)
            if AttemptStateMachine.is_terminal(reply.state):
                return self._reconcile_track(track_id)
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
        relay: RelayPlacement | None = None,
        grant_id: str | None = None,
    ) -> TrackState:
        digest = self._digest(
            relay,
            [
                "resume",
                track_id,
                allow_restart_from_scratch,
                target_id,
                *([grant_id] if grant_id is not None else []),
            ],
        )
        with self.store.track_lock(track_id):
            if relay:
                replay = self._replay(relay, digest)
                if replay:
                    return replay
                target_id = self._affinity_target(relay, target_id)
            t, a, l = self.store.snapshot(track_id)
            target = self.resolve(t.target_id)
            if a.state is A.FROZEN_CONFLICT or not AttemptStateMachine.is_terminal(
                a.state
            ):
                raise GenerationConflictError("active or frozen attempt")
            destination = self._active(t.target_id if target_id is None else target_id)
            if grant_id is not None:
                with self.store.lock:
                    approval = self.store.data.grant_for_target(
                        grant_id, destination, t.workflow_id
                    )
                if grant_id != t.grant_id and (approval.note or "").startswith("plan:"):
                    raise GrantExceededError("grant: plan grant cannot be transferred")
            crossing = destination.target_id != t.target_id
            if crossing and (
                destination.storage_namespace_id != target.storage_namespace_id
                or any(
                    binding.storage.capabilities().visibility
                    is StorageVisibility.NODE_LOCAL
                    for binding in (target, destination)
                )
            ):
                raise ValueError("incompatible storage namespace")
            if l is not None and not a.detached:
                if l.state is L.RELEASE_PENDING and not crossing:
                    l = self.reconciler.release(l.request_id)
                if l.state is not L.RELEASED:
                    raise GenerationConflictError("release unconfirmed")
            if self.reconciler.check_conflict(track_id):
                raise GenerationConflictError("conflicting terminal manifests")
            self.reconciler.recheck_lost(track_id)
            t, _, _ = self.store.snapshot(track_id)
            if not t.resume_anchor and not allow_restart_from_scratch:
                raise ValueError("no verified resume anchor")
            if t.resume_anchor:
                if (
                    destination.storage.head(t.resume_anchor.object_id)
                    != t.resume_anchor
                ):
                    raise StorageIntegrityError(t.resume_anchor.object_id)
                verify(destination.storage, t.resume_anchor)
            if crossing:
                for ref in (t.code_ref, *t.dataset_refs, t.initial_weights_ref):
                    if ref:
                        if destination.storage.head(ref.object_id) != ref:
                            raise StorageIntegrityError(ref.object_id)
                        verify(destination.storage, ref)
            started = self._begin(
                replace(
                    t,
                    attempt_id=uuid4().hex,
                    latest_manifest_ref=None,
                    result=(),
                    target_id=destination.target_id,
                    grant_id=t.grant_id if grant_id is None else grant_id,
                ),
                relay,
                digest,
            )
        self._dispatch_relay_queue()
        return self.store.state(started.track_id)

    def _probe(self, l: LeaseRecord, hw: HardwareRequirement) -> None:
        target = self.resolve(l.target_id)
        if not l.lease_id or target.provider.inspect(l.lease_id).state is not P.RUNNING:
            raise TargetUnavailableError()
        health = self.broker.call(
            l.lease_id, lambda c: c.healthz(), target_id=l.target_id
        )
        if (
            health.lease_epoch != l.lease_epoch
            or health.bound_fence is not None
            or (l.handoff and health.handoff_token != l.handoff.token)
            or (
                target.provider.capabilities().supports_idle_watchdog
                and not health.idle_guard_ready
            )
            or any(not gpu.healthy for gpu in health.gpu_info)
        ):
            raise GenerationConflictError()
        self._check(health, hw)

    def _candidates(self, t: TrackRecord) -> list[LeaseRecord]:
        inputs = set(t.input_digests)
        return sorted(
            (
                l
                for l in self.list_leases(t.target_id)
                if l.state is L.IDLE
                and l.hardware_profile
                and l.hardware_profile.gpu_count == t.spec.hardware.gpu_count
            ),
            key=lambda l: (
                -len(inputs.intersection(l.cached_digests)),
                l.idle_since_s or 0,
                l.request_id,
            ),
        )

    def _claim(
        self, t: TrackRecord, a: AttemptRecord, l: LeaseRecord, target: ExecutionTarget
    ) -> bool:
        try:
            if (l.idle_until_s or 0) <= time.time():
                raise TargetUnavailableError()
            self._probe(l, t.spec.hardware)
        except HardwareIncompatibleError:
            return False
        except Exception:  # noqa: BLE001 - fail closed on any provider error
            self._release_idle(l)
            return False
        amount = self._segment_amount(
            t, l.estimated_rate_per_hour, target, l.startup_margin_s
        )
        with self.store.mutex("billing", l.billing_scope):
            self._refresh(target)
            with self.store.lock:
                current = self.store.data.leases[l.request_id]
                if current.state is not L.IDLE or current.lease_epoch != l.lease_epoch:
                    return False
                queue = self.store.data.relay_queue
                head = next(
                    (q for q in queue if q.affinity_request_id == l.request_id), None
                )
                if not head:
                    head = next(
                        (
                            q
                            for q in queue
                            if q.target_id == l.target_id
                            and q.affinity_request_id is None
                        ),
                        None,
                    )
                if head and head.attempt_id != a.attempt_id:
                    return False
                self.ledger.for_scope(l.billing_scope).bind_attempt_to_lease(
                    current,
                    t,
                    a,
                    target,
                    amount,
                    workflow_id=t.workflow_id,
                    is_resume=a.generation > 1,
                )
        return True

    def _fail_queued(self, entry: RelayQueueEntry, reason: str) -> None:
        with self.store.lock:
            d = self.store.data
            if entry in d.relay_queue:
                attempt = replace(
                    d.attempts[entry.attempt_id],
                    state=A.FAILED,
                    error_signature=reason,
                    detached=True,
                )
                self.store.commit_operation(d.dequeue(attempt))

    def _dispatch_relay_queue(self) -> None:
        with self.store.lock:
            queue = self.store.data.relay_queue
        for entry in sorted(queue, key=lambda q: q.affinity_request_id is None):
            if entry.target_id not in self._targets:
                continue
            try:
                self._dispatch_entry(entry)
            except (OSError, MlOrchError, RuntimeError, ValueError):
                # Another controller may have won, or this target may be offline.
                # The WAL retains any unfinished queue or launch intent.
                continue

    def _dispatch_entry(self, entry: RelayQueueEntry) -> None:
        with self.store.track_lock(entry.track_id):
            with self.store.lock:
                d = self.store.data
                if entry not in d.relay_queue:
                    return
                t = d.tracks[entry.track_id]
                a = d.attempts[entry.attempt_id]
                active = d.targets[t.target_id].state is TargetState.ACTIVE
                l = d.leases.get(entry.affinity_request_id or "")
            reason = "target_draining" if not active else "relay_lease_lost"
            if active:
                target = self.resolve(t.target_id)
                if l and l.state in (
                    L.ALLOCATING,
                    L.BOOTSTRAPPING,
                    L.RECYCLING,
                    L.OCCUPIED,
                    L.ALLOCATION_UNKNOWN,
                    L.UNKNOWN,
                ):
                    if not l.lease_id or l.state not in (L.OCCUPIED, L.UNKNOWN):
                        return
                    try:
                        if target.provider.inspect(l.lease_id).state not in (
                            P.ABSENT,
                            P.UNHEALTHY,
                        ):
                            return
                    except (OSError, MlOrchError, RuntimeError):
                        return
                candidates = (
                    ([l] if l and l.state is L.IDLE else [])
                    if entry.affinity_request_id
                    else self._candidates(t)
                )
                if not entry.affinity_request_id and not candidates:
                    return
                for candidate in candidates:
                    try:
                        claimed = self._claim(t, a, candidate, target)
                    except BudgetExceededError:
                        self._fail_queued(entry, "budget_exceeded")
                        self._release_idle(candidate)
                        return
                    if claimed:
                        self._launch(t.track_id)
                        return
                    with self.store.lock:
                        d = self.store.data
                        current = d.leases[candidate.request_id]
                        head = next(
                            (
                                q
                                for q in d.relay_queue
                                if q.affinity_request_id == candidate.request_id
                            ),
                            None,
                        )
                        if current.state in (L.OCCUPIED, L.RECYCLING) or (
                            current.state is L.IDLE
                            and (
                                current.lease_epoch != candidate.lease_epoch
                                or (
                                    head is not None and head.attempt_id != a.attempt_id
                                )
                            )
                        ):
                            return
                if entry.allow_cold_fallback:
                    try:
                        self._cold(t, a, target)
                        return
                    except BudgetExceededError:
                        reason = "budget_exceeded"
                    except TargetUnavailableError:
                        pass
            self._fail_queued(entry, reason)
