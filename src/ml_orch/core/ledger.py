"""OS-locked control journal. Each atomic image includes all outstanding intents."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock, get_ident
from uuid import uuid4

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from ml_orch.contracts import Amount, Message, Name, Positive
from ml_orch.contracts.compute import BillingSnapshot, LeaseDescriptor
from ml_orch.contracts.enums import AttemptState, BillingUnit, LeaseState
from ml_orch.contracts.errors import BudgetExceededError, GenerationConflictError
from ml_orch.contracts.runtime_api import (
    GenerationFence,
    StopJobRequest,
    UpdatePolicyRequest,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec, TrackState
from ml_orch.contracts.storage import ManifestDocument, ObjectRef

from .state_machines import LeaseStateMachine


@dataclass(frozen=True)
class LeaseRecord(Message):
    request_id: Name
    initial_reservation: Amount
    estimated_rate_per_hour: Amount
    state: LeaseState = LeaseState.ALLOCATING
    descriptor: LeaseDescriptor | None = None
    billed_since_reserve: Amount = 0
    acquire_sent: bool = False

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

    def fence(self, lease: LeaseRecord) -> GenerationFence:
        if not lease.lease_id or lease.request_id != self.request_id:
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


@dataclass(frozen=True)
class Journal(Message):
    tracks: Mapping[str, TrackRecord] = field(default_factory=dict)
    attempts: Mapping[str, AttemptRecord] = field(default_factory=dict)
    leases: Mapping[str, LeaseRecord] = field(default_factory=dict)
    generations: Mapping[str, int] = field(default_factory=dict)
    billing: BillingSnapshot | None = None
    last_billing_observed_at_s: Amount | None = None
    last_account_balance: float | None = None
    safety_buffer: Amount = 0
    unattributed_cu: Amount = 0


class ControlStateStore:
    """Serialize writers across instances and processes. Publish in memory only after durable replace."""

    def __init__(self, state_dir: str | Path) -> None:
        self._mutex = RLock()
        self._locked = False
        self.path = Path(state_dir) / "control.wal"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> Journal:
        return (
            Journal.from_json(self.path.read_bytes())
            if self.path.exists()
            else Journal()
        )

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
            self.commit(d)

    def current(self, track_id: str) -> tuple[TrackRecord, AttemptRecord, LeaseRecord]:
        with self.lock:
            d = self.data
        t = d.tracks[track_id]
        a = d.attempts[t.attempt_id]
        if a.generation != d.generations[track_id]:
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
        )


class BudgetLedger:
    def __init__(
        self, store: ControlStateStore, *, safety_buffer: float | None = None
    ) -> None:
        self.store = store
        if safety_buffer is not None:
            with store.lock:
                store.commit(replace(store.data, safety_buffer=safety_buffer))

    @property
    def account_balance(self) -> float | None:
        with self.store.lock:
            snapshot = self.store.data.billing
        return snapshot.balance if snapshot else None

    @property
    def available(self) -> float:
        with self.store.lock:
            d = self.store.data
        if d.billing and d.billing.billing_unit is BillingUnit.NONE:
            return float("inf")
        balance = d.billing.balance if d.billing else None
        if balance is None:
            return float("-inf")
        return (
            balance
            - sum(l.reserved_remaining for l in d.leases.values())
            - d.safety_buffer
        )

    def update_account(self, snapshot: BillingSnapshot) -> None:
        with self.store.lock:
            d = self.store.data
            previous = (
                d.last_account_balance
                if d.last_billing_observed_at_s is not None
                else (d.billing.balance if d.billing else None)
            )
            drop = (
                max(0.0, previous - snapshot.balance)
                if previous is not None and snapshot.balance is not None
                else 0.0
            )
            self.record_billed_delta(None, drop, snapshot=snapshot, distribute=True)

    def reserve(
        self,
        request_id: str,
        amount: float,
        estimated_rate_per_hour: float = 0,
        *,
        track: TrackRecord | None = None,
        attempt: AttemptRecord | None = None,
    ) -> LeaseRecord:
        with self.store.lock:
            d = self.store.data
            if d.billing and d.billing.billing_unit is BillingUnit.NONE:
                amount = 0
            lease = LeaseRecord(request_id, amount, estimated_rate_per_hour)
            if request_id in d.leases:
                raise ValueError("duplicate reservation")
            if self.available < amount:
                raise BudgetExceededError()
            if track or attempt:
                if (
                    not track
                    or not attempt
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
            self.store.commit(replace(d, leases={**d.leases, request_id: lease}))
            return lease

    def record_billed_delta(
        self,
        request_id: str | None,
        amount: float,
        *,
        snapshot: BillingSnapshot | None = None,
        distribute: bool = False,
    ) -> None:
        """Apply attributed spend and optionally the matching account reading together."""
        with self.store.lock:
            d = self.store.data
            if amount < 0:
                raise ValueError("negative billed delta")
            if snapshot:
                if d.billing and snapshot.observed_at_s <= d.billing.observed_at_s:
                    return
                d = replace(
                    d,
                    billing=snapshot,
                    last_billing_observed_at_s=snapshot.observed_at_s,
                    last_account_balance=snapshot.balance,
                )
            leases = dict(d.leases)
            keys = list(leases) if distribute else ([request_id] if request_id else [])
            for key in keys:
                lease = leases[key]
                charged = min(amount, lease.reserved_remaining)
                if charged:
                    leases[key] = replace(
                        lease, billed_since_reserve=lease.billed_since_reserve + charged
                    )
                    amount -= charged
                if not amount:
                    break
            self.store.commit(
                replace(d, leases=leases, unattributed_cu=d.unattributed_cu + amount)
            )
