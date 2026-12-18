"""OS-locked control journal. Each atomic image includes all outstanding intents."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock, get_ident, local
from uuid import uuid4
from weakref import WeakValueDictionary

from ml_orch.contracts import (
    Amount,
    Count,
    Digest,
    HeaderToken,
    Message,
    Name,
    Positive,
)
from ml_orch.contracts.compute import (
    BillingSnapshot,
    HardwareRequirement,
    LeaseDescriptor,
)
from ml_orch.contracts.enums import AttemptState, BillingUnit, LeaseState, TargetState
from ml_orch.contracts.errors import (
    BudgetExceededError,
    GenerationConflictError,
    TargetUnavailableError,
)
from ml_orch.contracts.runtime_api import (
    GenerationFence,
    StartJobRequest,
    StopJobRequest,
    UpdatePolicyRequest,
)
from ml_orch.contracts.spec_policy import (
    ExperimentPolicy,
    ExperimentSpec,
    TrackState,
    UsageSummary,
)
from ml_orch.contracts.storage import ManifestDocument, ObjectRef

from ._locks import exclusive_file_lock
from .grants import (
    BudgetGrant,
    GrantExceededError,
    check_grant_admission,
    grant_available,
)
from .state_machines import AttemptStateMachine, LeaseStateMachine
from .targets import ExecutionTarget, TargetRecord

WAL_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class RelayReceipt(Message):
    digest: Digest
    track_id: Name


@dataclass(frozen=True)
class RelayQueueEntry(Message):
    track_id: Name
    attempt_id: Name
    target_id: Name
    enqueued_at_s: Amount
    affinity_request_id: Name | None = None
    idempotency_key: HeaderToken | None = None
    allow_cold_fallback: bool = False


@dataclass(frozen=True)
class Handoff(Message):
    epoch: Positive
    attempt_id: Name
    token: HeaderToken
    deadline_s: Amount


@dataclass(frozen=True)
class LeaseRecord(Message):
    request_id: Name
    initial_reservation: Amount
    estimated_rate_per_hour: Amount
    state: LeaseState = LeaseState.ALLOCATING
    descriptor: LeaseDescriptor | None = None
    billed_since_reserve: Amount = 0
    acquire_sent: bool = False
    target_id: Name = "default"
    billing_scope: Name = "default"
    startup_margin_s: Amount = 0
    reserved_at_observation_s: Amount | None = None
    owner_attempt_id: Name | None = None
    owner_track_id: Name | None = None
    last_attempt_id: Name | None = None
    lease_epoch: Count = 0
    reuse_enabled: bool = False
    idle_ttl_s: Count = 0
    idle_until_s: Amount | None = None
    hold_started_at_s: Amount | None = None
    idle_since_s: Amount | None = None
    recycle_started_at_s: Amount | None = None
    handoff: Handoff | None = None
    realized_unsettled: Amount = 0
    active_segment_cap: Amount = 0
    prior_reserved: Amount = 0
    acquired_at_s: Amount | None = None
    segment_started_at_s: Amount | None = None
    hardware_profile: HardwareRequirement | None = None
    cached_digests: tuple[Digest, ...] = ()
    grant_id: Name | None = None

    def with_cap(self, cap: float) -> LeaseRecord:
        return replace(
            self,
            active_segment_cap=cap,
            initial_reservation=cap + self.realized_unsettled,
        )

    @property
    def lease_id(self) -> str | None:
        return self.descriptor.lease_id if self.descriptor else None

    @property
    def reserved_remaining(self) -> float:
        if self.state is LeaseState.RELEASED:
            return 0.0
        return max(
            0.0,
            (
                self.active_segment_cap + self.realized_unsettled
                or self.initial_reservation
            )
            - self.billed_since_reserve,
        )

    def transition(self, state: LeaseState) -> LeaseRecord:
        LeaseStateMachine.assert_transition(self.state, state)
        if state in (LeaseState.RELEASED, LeaseState.RECYCLING):
            return replace(
                self,
                state=state,
                last_attempt_id=self.owner_attempt_id or self.last_attempt_id,
                owner_attempt_id=None,
                owner_track_id=None,
            )
        return replace(self, state=state)


@dataclass(frozen=True)
class AttemptRecord(Message):
    attempt_id: Name
    generation: Positive
    request_id: Name | None = None
    resume_from: ObjectRef | None = None
    state: AttemptState = AttemptState.PENDING
    error_signature: str | None = None
    checkpoint_seq: int = -1
    start_accepted: bool = False
    pending_policy: UpdatePolicyRequest | None = None
    stop: StopJobRequest | None = None
    terminal: ManifestDocument | None = None
    target_id: Name = "default"
    pending_policy_ambiguous: bool = False
    previous_reservation: Amount | None = None
    pending_reservation: Amount | None = None
    track_id: Name | None = None
    lease_epoch: Count = 0
    detached: bool = False
    segment_closed: bool = False
    start_intent: StartJobRequest | None = None
    reserved_budget: Amount = 0
    low_util_warned: bool = False
    summary: UsageSummary | None = None
    gpu_samples: Count = 0

    def require_active_on(self, lease: LeaseRecord) -> None:
        if (
            self.detached
            or lease.owner_attempt_id != self.attempt_id
            or lease.lease_epoch != self.lease_epoch
        ):
            raise GenerationConflictError("stale lease owner")

    def clear_pending_policy(self) -> AttemptRecord:
        return replace(
            self,
            pending_policy=None,
            pending_policy_ambiguous=False,
            previous_reservation=None,
            pending_reservation=None,
        )

    def fence(self, lease: LeaseRecord) -> GenerationFence:
        if (
            not lease.lease_id
            or lease.request_id != self.request_id
            or lease.target_id != self.target_id
        ):
            raise GenerationConflictError()
        return GenerationFence(lease.lease_id, self.attempt_id, self.generation)


@dataclass(frozen=True)
class TrackRecord(Message):
    track_id: Name
    spec: ExperimentSpec
    policy: ExperimentPolicy
    attempt_id: Name
    code_ref: ObjectRef
    dataset_refs: tuple[ObjectRef, ...]
    initial_weights_ref: ObjectRef | None
    resume_anchor: ObjectRef | None = None
    latest_manifest_ref: ObjectRef | None = None
    result: tuple[ObjectRef, ...] = ()
    target_id: Name = "default"
    spent_cu: Amount = 0
    spent_usd: Amount = 0
    grant_id: Name | None = None
    workflow_id: Name | None = None

    @property
    def input_digests(self) -> tuple[str, ...]:
        return tuple(
            ref.sha256
            for ref in (
                self.code_ref,
                *self.dataset_refs,
                self.initial_weights_ref,
                self.resume_anchor,
            )
            if ref
        )


@dataclass(frozen=True)
class BillingScopeState(Message):
    billing_unit: BillingUnit
    safety_buffer: Amount = 0
    billing: BillingSnapshot | None = None
    unattributed_cu: Amount = 0
    unpaired_last_drop: Amount = 0
    observations: Mapping[Name, Name] = field(default_factory=dict)

    @property
    def account_balance(self) -> float | None:
        return self.billing.balance if self.billing else None

    @property
    def last_observed_at_s(self) -> float | None:
        return self.billing.observed_at_s if self.billing else None


@dataclass(frozen=True)
class Journal(Message):
    tracks: Mapping[str, TrackRecord] = field(default_factory=dict)
    attempts: Mapping[str, AttemptRecord] = field(default_factory=dict)
    leases: Mapping[str, LeaseRecord] = field(default_factory=dict)
    generations: Mapping[str, int] = field(default_factory=dict)
    targets: Mapping[str, TargetRecord] = field(default_factory=dict)
    billing_scopes: Mapping[str, BillingScopeState] = field(default_factory=dict)
    schema_version: Positive = WAL_SCHEMA_VERSION
    relay_queue: tuple[RelayQueueEntry, ...] = ()
    relay_receipts: Mapping[HeaderToken, RelayReceipt] = field(default_factory=dict)
    grants: Mapping[Name, BudgetGrant] = field(default_factory=dict)

    def grant_for_target(
        self, grant_id: str, target: ExecutionTarget, workflow_id: str | None
    ) -> BudgetGrant:
        grant = self.grants.get(grant_id)
        if grant is None:
            raise GrantExceededError("grant: unknown grant")
        if grant.billing_scope != target.billing_scope:
            raise GrantExceededError("grant: wrong billing scope")
        if (grant.note or "").startswith("plan:"):
            if grant.allowed_targets and target.target_id not in grant.allowed_targets:
                raise GrantExceededError("grant: target outside grant")
            if (
                grant.bound_workflow_id is not None
                and grant.bound_workflow_id != workflow_id
            ):
                raise GrantExceededError("grant: wrong workflow")
        return grant

    def debit(self, lease: LeaseRecord, cost: float) -> Journal:
        if not lease.grant_id or cost <= 0:
            return self
        grant = self.grants.get(lease.grant_id)
        if grant is None:
            return self
        return replace(
            self,
            grants={
                **self.grants,
                grant.grant_id: replace(grant, spent=grant.spent + cost),
            },
        )

    def enroll(self, track: TrackRecord, attempt: AttemptRecord) -> Journal:
        if (
            track.attempt_id != attempt.attempt_id
            or track.target_id != attempt.target_id
            or attempt.generation != self.generations.get(track.track_id, 0) + 1
            or attempt.attempt_id in self.attempts
            or self.targets[track.target_id].state is not TargetState.ACTIVE
        ):
            raise GenerationConflictError()
        return replace(
            self,
            tracks={**self.tracks, track.track_id: track},
            attempts={**self.attempts, attempt.attempt_id: attempt},
            generations={**self.generations, track.track_id: attempt.generation},
        )

    def dequeue(self, attempt: AttemptRecord) -> Journal:
        return replace(
            self,
            attempts={**self.attempts, attempt.attempt_id: attempt},
            relay_queue=tuple(
                q for q in self.relay_queue if q.attempt_id != attempt.attempt_id
            ),
        )

    @property
    def billing(self) -> BillingSnapshot | None:
        if len(self.billing_scopes) == 1:
            return next(iter(self.billing_scopes.values())).billing
        return None


@dataclass(frozen=True)
class _LegacyJournal(Message):
    """Pre-registry WAL, bound to the default adapter on first registration."""

    tracks: Mapping[str, TrackRecord]
    attempts: Mapping[str, AttemptRecord]
    leases: Mapping[str, LeaseRecord]
    generations: Mapping[str, int]
    billing: BillingSnapshot | None
    last_billing_observed_at_s: Amount | None
    last_account_balance: float | None
    safety_buffer: Amount
    unattributed_cu: Amount
    grants: Mapping[Name, BudgetGrant] = field(default_factory=dict)

    def migrate(self) -> Journal:
        # Earlier controllers credited aggregate drops without lease evidence.
        scopes = {}
        if self.billing:
            scopes["default"] = BillingScopeState(
                self.billing.billing_unit,
                self.safety_buffer,
                self.billing,
                self.unattributed_cu
                + sum(l.billed_since_reserve for l in self.leases.values()),
            )
        return Journal(
            self.tracks,
            self.attempts,
            {k: replace(l, billed_since_reserve=0) for k, l in self.leases.items()},
            self.generations,
            billing_scopes=scopes,
            grants=self.grants,
        )


def _validate_journal(image: Journal) -> None:
    if image.schema_version != WAL_SCHEMA_VERSION:
        raise ValueError("unsupported WAL version")
    owners: set[str] = set()
    tracks: set[str] = set()
    for lease in image.leases.values():
        owner, track = lease.owner_attempt_id, lease.owner_track_id
        if (
            lease.state in (LeaseState.IDLE, LeaseState.RECYCLING, LeaseState.RELEASED)
            and (owner or track)
            or lease.state is LeaseState.OCCUPIED
            and not owner
            or owner in owners
            or track in tracks
        ):
            raise GenerationConflictError("invalid lease ownership")
        if owner:
            owners.add(owner)
        if track:
            tracks.add(track)
    active: set[str] = set()
    for a in image.attempts.values():
        if (
            a.request_id
            and not a.detached
            and not AttemptStateMachine.is_terminal(a.state)
        ):
            if a.request_id in active:
                raise GenerationConflictError("multiple active attempts on a lease")
            active.add(a.request_id)
    if len({q.attempt_id for q in image.relay_queue}) != len(image.relay_queue):
        raise GenerationConflictError("duplicate queued attempt")


def _upgrade(image: Journal) -> Journal:
    tracks = {t.attempt_id: t.track_id for t in image.tracks.values()}
    attempts = dict(image.attempts)
    leases = {
        k: replace(l, active_segment_cap=l.initial_reservation, reuse_enabled=False)
        for k, l in image.leases.items()
    }
    for key, a in attempts.items():
        if a.request_id is None:
            raise ValueError("missing legacy request")
        lease = leases[a.request_id]
        track = tracks.get(key) or (a.terminal.track_id if a.terminal else a.track_id)
        detached = lease.state is LeaseState.RELEASED
        attempts[key] = replace(
            a,
            track_id=track,
            detached=detached,
            reserved_budget=lease.initial_reservation,
        )
        # A legacy bootstrap could crash between IDLE and start acceptance.
        if lease.state is LeaseState.IDLE:
            lease = lease.transition(LeaseState.OCCUPIED)
        leases[a.request_id] = replace(
            lease,
            hardware_profile=image.tracks[track].spec.hardware
            if track in image.tracks and track is not None
            else lease.hardware_profile,
            last_attempt_id=key,
            owner_attempt_id=None if detached else key,
            owner_track_id=None if detached else track,
        )
    return replace(
        image, schema_version=WAL_SCHEMA_VERSION, attempts=attempts, leases=leases
    )


# Different service instances can point at the same WAL in this process.
_mutex_guard = RLock()
_operation_locks: WeakValueDictionary[tuple[Path, str, str], RLock] = (
    WeakValueDictionary()
)


def _finalize_segment(
    track: TrackRecord,
    attempt: AttemptRecord,
    lease: LeaseRecord,
    unit: BillingUnit,
    now: float,
) -> tuple[TrackRecord, AttemptRecord, float]:
    if attempt.segment_closed:
        return track, attempt, 0.0
    cap = attempt.reserved_budget
    if attempt.pending_policy_ambiguous or attempt.pending_reservation is not None:
        cap = max(
            cap, attempt.previous_reservation or 0.0, attempt.pending_reservation or 0.0
        )
    start = lease.segment_started_at_s
    if start is None:
        start = lease.acquired_at_s
    elapsed = max(0.0, now - start) if start is not None else 0.0
    rate = 0.0 if unit is BillingUnit.NONE else lease.estimated_rate_per_hour
    cost = min(cap, rate * (elapsed + 60.0) / 3600.0)
    track = replace(
        track,
        spent_cu=track.spent_cu + (cost if unit is BillingUnit.CU else 0.0),
        spent_usd=track.spent_usd + (cost if unit is BillingUnit.USD else 0.0),
    )
    return track, replace(attempt, segment_closed=True), cost


class ControlStateStore:
    """Serialize writers across instances and processes. Publish in memory only after durable replace."""

    def __init__(self, state_dir: str | Path) -> None:
        self._operation = local()
        self._locked = False
        self.path = Path(state_dir).resolve() / "control.wal"
        self._mutex = self.mutex("store", str(self.path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Journal
        with self.lock:
            pass

    def _load(self) -> Journal:
        if not self.path.exists():
            return Journal()
        raw = self.path.read_bytes()
        fields = json.loads(raw)
        if not isinstance(fields, dict) or fields.get("schema_version", 1) not in (
            1,
            WAL_SCHEMA_VERSION,
        ):
            raise ValueError("unsupported WAL version")
        if not {"tracks", "attempts", "leases", "generations"}.issubset(fields):
            raise ValueError("incomplete WAL")
        if fields.get("schema_version") == WAL_SCHEMA_VERSION:
            image = Journal.from_json(raw)
            _validate_journal(image)
            return image
        if "last_billing_observed_at_s" in fields:
            image = _LegacyJournal.from_json(raw).migrate()
        else:
            image = Journal.from_json(raw)
        image = _upgrade(image)
        self._publish(image)
        return image

    @property
    def lock(self) -> AbstractContextManager[None]:
        return self._transaction()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Nested operations share one snapshot and one OS lock."""
        with self._mutex:
            if self._locked:
                yield
                return
            with (
                self.path.with_suffix(".lock").open("a+b") as handle,
                exclusive_file_lock(handle),
            ):
                try:
                    self.data = self._load()
                    self._locked = True
                    yield
                finally:
                    self._locked = False

    def commit(self, image: Journal) -> None:
        with self._mutex:
            if not self._locked:
                raise RuntimeError("commit requires a locked transaction")
            self._publish(image)

    def _publish(self, image: Journal) -> None:
        _validate_journal(image)
        # Callers hold lock across read, validation and write.
        tmp = self.path.with_suffix(f".{os.getpid()}.{get_ident()}.{uuid4().hex}.tmp")
        try:
            with tmp.open("xb") as file:
                file.write(image.to_json())
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)
        self.data = image
        if os.name == "posix":
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def mutex(self, kind: str, key: str) -> RLock:
        with _mutex_guard:
            return _operation_locks.setdefault((self.path, kind, key), RLock())

    @contextmanager
    def request_os_lock(self, request_id: str) -> Iterator[None]:
        """Serialize acquire() and reconcile_allocation() for one request across OS processes."""
        with self.mutex("req-os", request_id):
            held: set[str] = getattr(self._operation, "req_locks", set())
            if request_id in held:
                yield
                return
            lock_dir = self.path.parent / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_path = (
                lock_dir / f"req_{hashlib.sha256(request_id.encode()).hexdigest()}.lock"
            )
            with lock_path.open("a+b") as handle, exclusive_file_lock(handle):
                next_held = held | {request_id}
                self._operation.req_locks = next_held
                try:
                    yield
                finally:
                    self._operation.req_locks = held

    @contextmanager
    def track_lock(self, key: str) -> Iterator[None]:
        """Serialize local I/O and compare the complete track snapshot on each write."""
        with self.mutex("track", key):
            if getattr(self._operation, "key", None) == key:
                yield
                return
            with self.lock:
                expected = (
                    self._operation_snapshot(key) if key in self.data.tracks else None
                )
            previous = (
                getattr(self._operation, "key", None),
                getattr(self._operation, "expected", None),
            )
            self._operation.key, self._operation.expected = key, expected
            try:
                yield
            finally:
                self._operation.key, self._operation.expected = previous

    def request_lock(self, request_id: str) -> AbstractContextManager[None]:
        with self.lock:
            lease = self.data.leases[request_id]
            if lease.state is LeaseState.RELEASED:
                return nullcontext()
            key = lease.owner_track_id
        return self.track_lock(key) if key is not None else nullcontext()

    def _operation_snapshot(
        self, key: str
    ) -> tuple[TrackRecord, AttemptRecord, LeaseRecord | None]:
        track, attempt, lease = self.snapshot(key)
        return track, attempt, None if attempt.detached else lease

    def validate_operation(self) -> None:
        key = getattr(self._operation, "key", None)
        if key is None:
            return
        actual = self._operation_snapshot(key) if key in self.data.tracks else None
        if actual != self._operation.expected or (
            actual
            and self.data.targets[actual[0].target_id].state is TargetState.REMOVED
        ):
            raise GenerationConflictError("stale track operation")

    def commit_operation(self, image: Journal) -> None:
        self.validate_operation()
        self.commit(image)
        key = getattr(self._operation, "key", None)
        if key is not None and key in self.data.tracks:
            self._operation.expected = self._operation_snapshot(key)

    def save(
        self,
        *,
        track: TrackRecord | None = None,
        attempt: AttemptRecord | None = None,
        lease: LeaseRecord | None = None,
    ) -> None:
        with self.lock:
            d = self.data
            # A grant can be revoked while the provider is recycling. Reject
            # publication so the reconciler takes its normal release path.
            if (
                lease
                and lease.grant_id
                and lease.state is LeaseState.IDLE
                and lease.idle_until_s is not None
            ):
                grant = d.grants[lease.grant_id]
                if grant.revoked or grant.expires_at_s <= time.time():
                    raise GenerationConflictError("grant no longer permits idle hold")
                lease = replace(
                    lease, idle_until_s=min(lease.idle_until_s, grant.expires_at_s)
                )
            # Direct releases (including launch failures) close in the same WAL
            # image as the terminal state. Unallocated attempts have no paid time.
            if (
                attempt
                and lease
                and attempt.track_id
                and attempt.request_id == lease.request_id
                and lease.owner_attempt_id == attempt.attempt_id
                and AttemptStateMachine.is_terminal(attempt.state)
                and not attempt.segment_closed
            ):
                track, attempt, cost = _finalize_segment(
                    track or d.tracks[attempt.track_id],
                    attempt,
                    lease,
                    d.billing_scopes[lease.billing_scope].billing_unit,
                    time.time(),
                )
                d = d.debit(lease, cost)
            if (
                lease
                and lease.grant_id
                and lease.state is LeaseState.RELEASED
                and lease.hold_started_at_s is not None
                and d.leases[lease.request_id].state is not LeaseState.RELEASED
            ):
                elapsed = max(0.0, time.time() - lease.hold_started_at_s)
                d = d.debit(lease, elapsed * lease.estimated_rate_per_hour / 3600)
            if track:
                d = replace(d, tracks={**d.tracks, track.track_id: track})
            if attempt:
                d = replace(d, attempts={**d.attempts, attempt.attempt_id: attempt})
            if lease:
                d = replace(d, leases={**d.leases, lease.request_id: lease})
            self.commit_operation(d)

    def current(self, track_id: str) -> tuple[TrackRecord, AttemptRecord, LeaseRecord]:
        t, a, l = self.snapshot(track_id)
        if l is None:
            raise GenerationConflictError("unbound attempt")
        return t, a, l

    def snapshot(
        self, track_id: str
    ) -> tuple[TrackRecord, AttemptRecord, LeaseRecord | None]:
        with self.lock:
            d = self.data
        t = d.tracks[track_id]
        a = d.attempts[t.attempt_id]
        if (
            a.generation != d.generations[track_id]
            or a.target_id != t.target_id
            or (
                a.request_id is not None
                and d.leases[a.request_id].target_id != t.target_id
            )
        ):
            raise GenerationConflictError()
        return t, a, d.leases[a.request_id] if a.request_id is not None else None

    def state(self, track_id: str) -> TrackState:
        t, a, l = self.snapshot(track_id)
        return TrackState(
            track_id,
            t.spec.compute_spec_sha256(),
            t.policy.policy_rev,
            a.state,
            a.attempt_id,
            a.generation,
            l.lease_id if l else None,
            l.state
            if l
            and (
                l.owner_attempt_id == a.attempt_id
                or (
                    l.last_attempt_id == a.attempt_id
                    and l.state in (LeaseState.RELEASE_PENDING, LeaseState.RELEASED)
                )
            )
            else None,
            t.resume_anchor,
            t.latest_manifest_ref,
            t.target_id,
        )


class BudgetLedger:
    """A view over one account. All views admit against the same durable image."""

    def __init__(
        self,
        store: ControlStateStore,
        *,
        billing_scope: str = "default",
        safety_buffer: float | None = None,
        require_grant_for_paid: bool = True,
    ) -> None:
        self.require_grant = require_grant_for_paid
        self.store = store
        self.billing_scope = billing_scope
        self._buffer = safety_buffer

    def for_scope(self, billing_scope: str) -> BudgetLedger:
        return BudgetLedger(
            self.store,
            billing_scope=billing_scope,
            require_grant_for_paid=self.require_grant,
        )

    @property
    def account_balance(self) -> float | None:
        with self.store.lock:
            scope = self.store.data.billing_scopes.get(self.billing_scope)
            return scope.account_balance if scope else None

    @property
    def available(self) -> float:
        with self.store.lock:
            d = self.store.data
            scope = d.billing_scopes.get(self.billing_scope)
            if scope and scope.billing_unit is BillingUnit.NONE:
                return float("inf")
            if not scope or scope.account_balance is None:
                return float("-inf")
            return (
                scope.account_balance
                - sum(
                    l.reserved_remaining
                    for l in d.leases.values()
                    if l.billing_scope == self.billing_scope
                )
                - scope.safety_buffer
            )

    def update_account(self, snapshot: BillingSnapshot) -> None:
        self.record_billed_delta(None, 0, snapshot=snapshot)

    def check_grant(
        self,
        d: Journal,
        track: TrackRecord,
        target: ExecutionTarget,
        amount: float,
        *,
        workflow_id: str | None = None,
        is_resume: bool = False,
        warm: bool = False,
        exclude_request_id: str | None = None,
    ) -> None:
        free = d.billing_scopes[self.billing_scope].billing_unit is BillingUnit.NONE
        if track.grant_id is None:
            if not free and self.require_grant:
                raise GrantExceededError("grant: paid target requires an active grant")
            return
        owner = workflow_id if workflow_id is not None else track.workflow_id
        grant = d.grant_for_target(track.grant_id, target, owner)
        if free:
            return
        check_grant_admission(
            grant,
            d.leases.values(),
            billing_scope=self.billing_scope,
            target_id=target.target_id,
            supports_native_deadline=target.provider.capabilities().supports_native_deadline,
            needed_amount=amount,
            duration_s=track.policy.hard_deadline_s,
            workflow_id=owner,
            is_resume=is_resume,
            requires_warm_reuse=warm,
            exclude_request_id=exclude_request_id,
        )

    def reserve(
        self,
        request_id: str,
        amount: float,
        estimated_rate_per_hour: float = 0,
        *,
        track: TrackRecord | None = None,
        attempt: AttemptRecord | None = None,
        startup_margin_s: float = 0,
        target: ExecutionTarget | None = None,
        workflow_id: str | None = None,
        is_resume: bool = False,
    ) -> LeaseRecord:
        with self.store.lock:
            d = self.store.data
            scope = d.billing_scopes.get(self.billing_scope)
            if scope and scope.billing_unit is BillingUnit.NONE:
                amount = 0
            lease = LeaseRecord(
                request_id,
                amount,
                estimated_rate_per_hour,
                target_id=track.target_id if track else "default",
                billing_scope=self.billing_scope,
                startup_margin_s=startup_margin_s,
                active_segment_cap=amount,
                owner_attempt_id=attempt.attempt_id if attempt else None,
                owner_track_id=track.track_id if track else None,
                hardware_profile=track.spec.hardware if track else None,
                reserved_at_observation_s=scope.last_observed_at_s if scope else None,
            )
            if (
                self.require_grant
                and scope
                and scope.billing_unit is not BillingUnit.NONE
                and (track is None or track.grant_id is None)
            ):
                raise GrantExceededError("grant: paid target requires an active grant")
            if request_id in d.leases:
                raise ValueError("duplicate reservation")
            if self.available < amount:
                raise BudgetExceededError()
            if track or attempt:
                if (
                    not track
                    or not attempt
                    or not target
                    or target.target_id != track.target_id
                    or target.billing_scope != self.billing_scope
                ):
                    raise GenerationConflictError()
                if (
                    target.max_active_leases is not None
                    and sum(
                        l.target_id == target.target_id
                        and l.state is not LeaseState.RELEASED
                        for l in d.leases.values()
                    )
                    >= target.max_active_leases
                ):
                    raise TargetUnavailableError("lease limit reached")
                self.check_grant(
                    d,
                    track,
                    target,
                    amount,
                    workflow_id=workflow_id,
                    is_resume=is_resume,
                )
                if scope and scope.billing_unit is not BillingUnit.NONE:
                    lease = replace(lease, grant_id=track.grant_id)
                self.check_cap(track, amount)
                lease = self._configure(lease, track, target)
                d = self._assign(d, track, attempt, lease, amount)
            self.store.commit_operation(
                replace(d, leases={**d.leases, request_id: lease})
            )
            return lease

    @staticmethod
    def _configure(
        lease: LeaseRecord, track: TrackRecord, target: ExecutionTarget
    ) -> LeaseRecord:
        ttl = track.policy.idle_ttl_s
        return replace(
            lease,
            reuse_enabled=track.policy.allow_warm_reuse,
            idle_ttl_s=target.idle_ttl_s
            if ttl is None
            else min(ttl, target.idle_ttl_s),
        )

    @staticmethod
    def _assign(
        d: Journal,
        track: TrackRecord,
        attempt: AttemptRecord,
        lease: LeaseRecord,
        amount: float,
    ) -> Journal:
        bound = replace(
            attempt,
            request_id=lease.request_id,
            track_id=track.track_id,
            reserved_budget=amount,
            lease_epoch=lease.lease_epoch,
        )
        if attempt.attempt_id not in d.attempts:
            return d.enroll(track, bound)
        if (
            d.attempts[attempt.attempt_id] != attempt
            or attempt.request_id is not None
            or attempt.state is not AttemptState.PENDING
            or d.tracks[track.track_id] != track
            or d.targets[track.target_id].state is not TargetState.ACTIVE
        ):
            raise GenerationConflictError()
        return d.dequeue(bound)

    def check_cap(self, track: TrackRecord, amount: float) -> None:
        unit = self.store.data.billing_scopes[self.billing_scope].billing_unit
        if unit is BillingUnit.NONE:
            return
        spent, cap = (
            (track.spent_cu, track.policy.max_cu)
            if unit is BillingUnit.CU
            else (track.spent_usd, track.policy.max_usd)
        )
        if cap is not None and spent + amount > cap:
            raise BudgetExceededError("track cap exceeded")

    def bind_attempt_to_lease(
        self,
        lease: LeaseRecord,
        track: TrackRecord,
        attempt: AttemptRecord,
        target: ExecutionTarget,
        seg_amount: float,
        *,
        workflow_id: str | None = None,
        is_resume: bool = False,
    ) -> LeaseRecord:
        with self.store.lock:
            d = self.store.data
            now = time.time()
            if (
                d.leases[lease.request_id] != lease
                or lease.state is not LeaseState.IDLE
                or target.target_id != track.target_id
                or lease.target_id != track.target_id
                or lease.billing_scope != self.billing_scope
                or lease.idle_until_s is None
                or lease.idle_until_s <= now
            ):
                raise GenerationConflictError()
            self.check_cap(track, seg_amount)
            scope = d.billing_scopes[self.billing_scope]
            start = next(
                (
                    stamp
                    for stamp in (
                        lease.hold_started_at_s,
                        lease.idle_since_s,
                        lease.recycle_started_at_s,
                    )
                    if stamp is not None
                ),
                now,
            )
            rate = (
                0.0
                if scope.billing_unit is BillingUnit.NONE
                else lease.estimated_rate_per_hour
            )
            burn = rate * max(0.0, now - start) / 3600.0
            d = d.debit(lease, burn)
            self.check_grant(
                d,
                track,
                target,
                seg_amount,
                workflow_id=workflow_id,
                is_resume=is_resume,
                warm=True,
                exclude_request_id=lease.request_id,
            )
            realized = lease.realized_unsettled + max(
                0.0, burn - lease.billed_since_reserve
            )
            if self.available + lease.reserved_remaining < realized + seg_amount:
                raise BudgetExceededError()
            lease = replace(
                self._configure(lease.transition(LeaseState.OCCUPIED), track, target),
                owner_attempt_id=attempt.attempt_id,
                owner_track_id=track.track_id,
                grant_id=track.grant_id
                if scope.billing_unit is not BillingUnit.NONE
                else None,
                segment_started_at_s=now,
                hold_started_at_s=None,
                realized_unsettled=realized,
                billed_since_reserve=0.0,
                reserved_at_observation_s=scope.last_observed_at_s,
                idle_since_s=None,
                idle_until_s=None,
            ).with_cap(seg_amount)
            d = self._assign(d, track, attempt, lease, seg_amount)
            self.store.commit_operation(
                replace(d, leases={**d.leases, lease.request_id: lease})
            )
            return lease

    def close_segment(
        self, track: TrackRecord, attempt: AttemptRecord, target: ExecutionTarget
    ) -> LeaseRecord:
        with self.store.lock:
            d = self.store.data
            assert attempt.request_id
            lease = d.leases[attempt.request_id]
            attempt.require_active_on(lease)
            now = time.time()
            scope = d.billing_scopes[self.billing_scope]
            unit = scope.billing_unit
            rate = 0.0 if unit is BillingUnit.NONE else lease.estimated_rate_per_hour
            track, attempt, cost = _finalize_segment(track, attempt, lease, unit, now)
            d = d.debit(lease, cost)
            hold = (
                rate
                * (
                    lease.idle_ttl_s
                    + target.recycle_timeout_s
                    + target.idle_watchdog_margin_s
                    + 30.0
                )
                / 3600.0
            )
            epoch = lease.lease_epoch + 1
            # Previously paired debits belong to the closing segment only.
            pending = lease.realized_unsettled + max(
                0.0, cost - lease.billed_since_reserve
            )
            closed = replace(
                lease.transition(LeaseState.RECYCLING),
                lease_epoch=epoch,
                recycle_started_at_s=now,
                hold_started_at_s=now,
                handoff=Handoff(
                    epoch,
                    attempt.attempt_id,
                    uuid4().hex,
                    now + target.recycle_timeout_s,
                ),
                prior_reserved=lease.initial_reservation,
                realized_unsettled=pending,
                billed_since_reserve=0.0,
                cached_digests=track.input_digests,
            ).with_cap(hold)
            leases = {**d.leases, lease.request_id: closed}
            scope = self._settle(scope, leases)
            closed = leases[lease.request_id]
            grant = d.grants.get(lease.grant_id) if lease.grant_id else None
            if (
                self.available + lease.reserved_remaining < closed.reserved_remaining
                or (
                    self.require_grant
                    and unit is not BillingUnit.NONE
                    and grant is None
                )
                or (
                    grant
                    and (
                        grant.revoked
                        or not grant.allow_warm_reuse
                        or now >= grant.expires_at_s
                        or grant_available(grant, d.leases.values(), lease.request_id)
                        < closed.active_segment_cap
                    )
                )
            ):
                # Keep the authorized reservation until absence is confirmed.
                closed = lease.transition(LeaseState.RELEASE_PENDING)
                leases = {**d.leases, lease.request_id: closed}
                scope = d.billing_scopes[self.billing_scope]
            self.store.commit_operation(
                replace(
                    d,
                    leases=leases,
                    tracks={**d.tracks, track.track_id: track},
                    attempts={
                        **d.attempts,
                        attempt.attempt_id: attempt.clear_pending_policy(),
                    },
                    billing_scopes={**d.billing_scopes, self.billing_scope: scope},
                )
            )
            return closed

    def _settle(
        self, scope: BillingScopeState, leases: dict[str, LeaseRecord]
    ) -> BillingScopeState:
        for key in sorted(leases):
            lease = leases[key]
            if not scope.unpaired_last_drop:
                break
            if (
                lease.billing_scope != self.billing_scope
                or scope.last_observed_at_s is None
                or lease.reserved_at_observation_s is None
                or scope.last_observed_at_s <= lease.reserved_at_observation_s
                or not lease.realized_unsettled
                or lease.state is LeaseState.RELEASED
            ):
                continue
            credit = min(scope.unpaired_last_drop, lease.realized_unsettled)
            leases[key] = replace(
                lease, realized_unsettled=max(0.0, lease.realized_unsettled - credit)
            ).with_cap(lease.active_segment_cap)
            scope = replace(
                scope,
                unpaired_last_drop=max(0.0, scope.unpaired_last_drop - credit),
                unattributed_cu=max(0.0, scope.unattributed_cu - credit),
            )
        return scope

    def record_billed_delta(
        self,
        request_id: str | None,
        delta: float,
        *,
        observation_id: str | None = None,
        snapshot: BillingSnapshot | None = None,
    ) -> None:
        """Pair explicit debits first, then settle closed segments in request order."""
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("invalid billed delta")
        with self.store.lock:
            d = self.store.data
            scope = d.billing_scopes.get(self.billing_scope)
            if not scope:
                if not snapshot:
                    raise ValueError("missing billing observation")
                scope = BillingScopeState(snapshot.billing_unit, self._buffer or 0)
            if snapshot:
                if snapshot.billing_unit != scope.billing_unit:
                    raise ValueError("billing unit mismatch")
                if (
                    scope.billing
                    and snapshot.observed_at_s <= scope.billing.observed_at_s
                ):
                    return
                previous = scope.account_balance
                drop = (
                    max(0.0, previous - snapshot.balance)
                    if previous is not None and snapshot.balance is not None
                    else 0.0
                )
                scope = replace(
                    scope,
                    billing=snapshot,
                    unpaired_last_drop=drop,
                    unattributed_cu=scope.unattributed_cu + drop,
                )
            leases = dict(d.leases)
            if request_id is not None:
                lease = leases[request_id]
                if lease.billing_scope != self.billing_scope or not observation_id:
                    raise ValueError("matching scope and observation ID required")
                if observation_id not in scope.observations:
                    # Never consume a debit from before reservation, or from
                    # a different account observation.
                    if (
                        delta > scope.unpaired_last_drop
                        or scope.last_observed_at_s is None
                        or lease.reserved_at_observation_s is None
                        or scope.last_observed_at_s <= lease.reserved_at_observation_s
                    ):
                        raise ValueError("unpaired spend")
                    charged = min(delta, lease.reserved_remaining)
                    # Retire earlier segment debt before crediting the active cap.
                    settled = min(charged, lease.realized_unsettled)
                    leases[request_id] = replace(
                        lease,
                        billed_since_reserve=lease.billed_since_reserve
                        + (charged - settled),
                        realized_unsettled=max(0.0, lease.realized_unsettled - settled),
                        initial_reservation=max(
                            0.0, lease.initial_reservation - settled
                        ),
                    )
                    scope = replace(
                        scope,
                        unattributed_cu=max(0.0, scope.unattributed_cu - charged),
                        unpaired_last_drop=max(0.0, scope.unpaired_last_drop - delta),
                        observations={**scope.observations, observation_id: request_id},
                    )
            elif delta:
                raise ValueError("lease evidence required")
            scope = self._settle(scope, leases)
            self.store.commit_operation(
                replace(
                    d,
                    leases=leases,
                    billing_scopes={**d.billing_scopes, self.billing_scope: scope},
                )
            )
