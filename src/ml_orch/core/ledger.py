"""OS-locked control journal. Each atomic image includes all outstanding intents."""

from __future__ import annotations

import hashlib
import math
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock, get_ident, local
from uuid import uuid4
from weakref import WeakValueDictionary

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from ml_orch.contracts import Amount, Message, Name, Positive
from ml_orch.contracts.compute import BillingSnapshot, LeaseDescriptor
from ml_orch.contracts.enums import AttemptState, BillingUnit, LeaseState, TargetState
from ml_orch.contracts.errors import BudgetExceededError, GenerationConflictError
from ml_orch.contracts.runtime_api import (
    GenerationFence,
    StopJobRequest,
    UpdatePolicyRequest,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec, TrackState
from ml_orch.contracts.storage import ManifestDocument, ObjectRef

from .state_machines import LeaseStateMachine
from .targets import TargetRecord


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

    @property
    def lease_id(self) -> str | None:
        return self.descriptor.lease_id if self.descriptor else None

    @property
    def reserved_remaining(self) -> float:
        if self.state is LeaseState.RELEASED:
            return 0.0
        return max(0.0, self.initial_reservation - self.billed_since_reserve)

    def transition(self, state: LeaseState) -> LeaseRecord:
        LeaseStateMachine.assert_transition(self.state, state)
        return replace(self, state=state)


@dataclass(frozen=True)
class AttemptRecord(Message):
    attempt_id: Name
    generation: Positive
    request_id: Name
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
        )


# Different service instances can point at the same WAL in this process.
_mutex_guard = RLock()
_operation_locks: WeakValueDictionary[tuple[Path, str, str], RLock] = (
    WeakValueDictionary()
)


class ControlStateStore:
    """Serialize writers across instances and processes. Publish in memory only after durable replace."""

    def __init__(self, state_dir: str | Path) -> None:
        self._mutex = RLock()
        self._operation = local()
        self._locked = False
        self.path = Path(state_dir).resolve() / "control.wal"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> Journal:
        if not self.path.exists():
            return Journal()
        raw = self.path.read_bytes()
        try:
            return Journal.from_json(raw)
        except ValueError:
            if b'"last_billing_observed_at_s"' not in raw:
                raise
            return _LegacyJournal.from_json(raw).migrate()

    @property
    @contextmanager
    def lock(self) -> Iterator[None]:
        """Nested operations share one snapshot and one OS lock."""
        with self._mutex:
            if self._locked:
                yield
                return
            with self.path.with_suffix(".lock").open("a+b") as handle:
                handle.seek(0)
                if sys.platform == "win32":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    self.data = self._load()
                    self._locked = True
                    yield
                finally:
                    self._locked = False
                    if sys.platform == "win32":
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle, fcntl.LOCK_UN)

    def commit(self, image: Journal) -> None:
        with self._mutex:
            if not self._locked:
                raise RuntimeError("commit requires a locked transaction")
            self._publish(image)

    def _publish(self, image: Journal) -> None:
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
                lock_dir
                / f"req_{hashlib.sha256(request_id.encode()).hexdigest()}.lock"
            )
            with lock_path.open("a+b") as handle:
                handle.seek(0)
                if sys.platform == "win32":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                next_held = held | {request_id}
                self._operation.req_locks = next_held
                try:
                    yield
                finally:
                    self._operation.req_locks = held
                    if sys.platform == "win32":
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle, fcntl.LOCK_UN)

    @contextmanager
    def track_lock(self, key: str) -> Iterator[None]:
        """Serialize local I/O and compare the complete track snapshot on each write."""
        with self.mutex("track", key):
            if getattr(self._operation, "key", None) == key:
                yield
                return
            with self.lock:
                expected = self.current(key) if key in self.data.tracks else None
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
            key = next(
                (
                    t.track_id
                    for t in self.data.tracks.values()
                    if self.data.attempts[t.attempt_id].request_id == request_id
                ),
                None,
            )
        return self.track_lock(key) if key is not None else nullcontext()

    def validate_operation(self) -> None:
        key = getattr(self._operation, "key", None)
        if key is None:
            return
        actual = self.current(key) if key in self.data.tracks else None
        if actual != self._operation.expected or (
            actual
            and self.data.targets[actual[0].target_id].state is TargetState.REMOVED
        ):
            raise GenerationConflictError("stale track operation")

    def commit_operation(self, image: Journal) -> None:
        self.validate_operation()
        self.commit(image)
        key = getattr(self._operation, "key", None)
        if key is not None:
            self._operation.expected = self.current(key)

    def save(
        self,
        *,
        track: TrackRecord | None = None,
        attempt: AttemptRecord | None = None,
        lease: LeaseRecord | None = None,
    ) -> None:
        with self.lock:
            d = self.data
            if track:
                d = replace(d, tracks={**d.tracks, track.track_id: track})
            if attempt:
                d = replace(d, attempts={**d.attempts, attempt.attempt_id: attempt})
            if lease:
                d = replace(d, leases={**d.leases, lease.request_id: lease})
            self.commit_operation(d)

    def current(self, track_id: str) -> tuple[TrackRecord, AttemptRecord, LeaseRecord]:
        with self.lock:
            d = self.data
        t = d.tracks[track_id]
        a = d.attempts[t.attempt_id]
        if (
            a.generation != d.generations[track_id]
            or a.target_id != t.target_id
            or d.leases[a.request_id].target_id != t.target_id
        ):
            raise GenerationConflictError()
        return t, a, d.leases[a.request_id]

    def state(self, track_id: str) -> TrackState:
        t, a, l = self.current(track_id)
        return TrackState(
            track_id,
            t.spec.compute_spec_sha256(),
            t.policy.policy_rev,
            a.state,
            a.attempt_id,
            a.generation,
            l.lease_id,
            l.state,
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
    ) -> None:
        self.store = store
        self.billing_scope = billing_scope
        self._buffer = safety_buffer

    def for_scope(self, billing_scope: str) -> BudgetLedger:
        return BudgetLedger(self.store, billing_scope=billing_scope)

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

    def reserve(
        self,
        request_id: str,
        amount: float,
        estimated_rate_per_hour: float = 0,
        *,
        track: TrackRecord | None = None,
        attempt: AttemptRecord | None = None,
        startup_margin_s: float = 0,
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
                reserved_at_observation_s=scope.last_observed_at_s if scope else None,
            )
            if request_id in d.leases:
                raise ValueError("duplicate reservation")
            if self.available < amount:
                raise BudgetExceededError()
            if track or attempt:
                if (
                    not track
                    or not attempt
                    or track.target_id != attempt.target_id
                    or d.targets[track.target_id].state is not TargetState.ACTIVE
                    or d.targets[track.target_id].billing_scope != self.billing_scope
                    or track.attempt_id != attempt.attempt_id
                    or attempt.request_id != request_id
                    or attempt.generation != d.generations.get(track.track_id, 0) + 1
                    or attempt.attempt_id in d.attempts
                ):
                    raise GenerationConflictError()
                d = replace(
                    d,
                    tracks={**d.tracks, track.track_id: track},
                    attempts={**d.attempts, attempt.attempt_id: attempt},
                    generations={**d.generations, track.track_id: attempt.generation},
                )
            self.store.commit_operation(
                replace(d, leases={**d.leases, request_id: lease})
            )
            return lease

    def record_billed_delta(
        self,
        request_id: str | None,
        delta: float,
        *,
        observation_id: str | None = None,
        snapshot: BillingSnapshot | None = None,
    ) -> None:
        """Credit only explicit lease evidence paired with an observed account debit."""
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
                    leases[request_id] = replace(
                        lease, billed_since_reserve=lease.billed_since_reserve + charged
                    )
                    scope = replace(
                        scope,
                        unattributed_cu=scope.unattributed_cu - charged,
                        unpaired_last_drop=scope.unpaired_last_drop - delta,
                        observations={**scope.observations, observation_id: request_id},
                    )
            elif delta:
                raise ValueError("lease evidence required")
            self.store.commit(
                replace(
                    d,
                    leases=leases,
                    billing_scopes={**d.billing_scopes, self.billing_scope: scope},
                )
            )
