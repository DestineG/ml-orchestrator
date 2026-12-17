"""Reconcile provider inventory and immutable storage facts against the current fence."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import EventKind
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind as M
from ml_orch.contracts.enums import ProviderInstanceState as P
from ml_orch.contracts.errors import (
    GenerationConflictError,
    MlOrchError,
    StorageIncompleteListError,
    StorageIntegrityError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import ManifestDocument, ObjectRef, StorageBackend
from ml_orch.contracts.workload import WorkloadResult

from .broker import HttpBroker
from .ledger import ControlStateStore, LeaseRecord
from .state_machines import AttemptStateMachine
from .targets import TargetResolver


def verify(storage: StorageBackend, ref: ObjectRef, *, read: bool = False) -> bytes:
    """Trust server SHA-256 only for an exact object binding."""
    if not read and storage.capabilities().server_checksum_algo == "sha256":
        actual = storage.head(ref.object_id)
        if actual is None or replace(actual, version=ref.version) != ref:
            raise StorageIntegrityError(ref.object_id)
        return b""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "object"
        storage.get_file(ref, str(path))
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != ref.size or digest.hexdigest() != ref.sha256:
            raise StorageIntegrityError(ref.object_id)
        return path.read_bytes() if read else b""


def _verify_result(storage: StorageBackend, doc: ManifestDocument) -> None:
    attempt = f"tracks/{doc.track_id}/attempts/{doc.attempt_id}/"
    prefix = attempt + "artifacts/"
    outputs: dict[str, ObjectRef] = {}
    for ref in doc.artifacts:
        # Runtime publishes the report beside the manifest. Older producers
        # include it in artifacts. Both locations bind to one logical report.
        if ref.uri == attempt + "result.json":
            name = "result.json"
        elif ref.uri.startswith(prefix):
            name = ref.uri.removeprefix(prefix)
        else:
            raise StorageIntegrityError("foreign artifact URI")
        if (
            name in outputs
            or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise StorageIntegrityError("invalid or duplicate artifact URI")
        outputs[name] = ref
    result = outputs.pop("result.json", None)
    if not result:
        raise StorageIntegrityError("missing result.json")
    report = WorkloadResult.from_json(verify(storage, result, read=True))
    for declared in report.artifacts:
        while declared.startswith("./"):
            declared = declared[2:]
        if declared != "result.json" and declared not in outputs:
            raise StorageIntegrityError("missing declared output")
    for ref in outputs.values():
        verify(storage, ref)


class Reconciler:
    def __init__(
        self,
        resolver: TargetResolver,
        store: ControlStateStore,
        broker: HttpBroker | None = None,
    ) -> None:
        self.resolver = resolver
        self.store = store
        self.broker = broker

    def reconcile_allocation(self, request_id: str) -> LeaseRecord:
        with (
            self.store.request_lock(request_id),
            self.store.request_os_lock(request_id),
        ):
            with self.store.lock:
                lease = self.store.data.leases[request_id]
            provider = self.resolver.resolve(lease.target_id).provider
            if lease.state is not L.ALLOCATION_UNKNOWN:
                return lease
            try:
                desc = provider.reconcile(request_id)
            except (MlOrchError, OSError):
                return lease
            if desc:
                if desc.request_id != request_id:
                    return lease
                lease = replace(lease.transition(L.BOOTSTRAPPING), descriptor=desc)
            else:
                caps = provider.capabilities().allocation
                if not caps.supports_authoritative_absence:
                    return lease
                if caps.supports_idempotent_allocate:
                    lease = replace(lease.transition(L.ALLOCATING), acquire_sent=False)
                else:
                    lease = lease.transition(L.RELEASE_PENDING).transition(L.RELEASED)
            failed = None
            if lease.state is L.RELEASED:
                failed = next(
                    (
                        replace(a, state=A.FAILED, error_signature="allocation absent")
                        for a in self.store.data.attempts.values()
                        if a.request_id == request_id
                    ),
                    None,
                )
            self.store.save(lease=lease, attempt=failed)
            return lease

    def abandon_allocation(self, track_id: str) -> TrackState:
        """Operator accepts responsibility for any unidentified remote allocation."""
        with self.store.track_lock(track_id):
            self.resolver.resolve(self.store.current(track_id)[0].target_id)
            before = self.store.state(track_id)
            _, a, lease = self.store.current(track_id)
            if lease.state is not L.ALLOCATION_UNKNOWN or lease.lease_id:
                raise GenerationConflictError("allocation is not unattributed")
            self.store.save(
                lease=lease.transition(L.RELEASE_PENDING).transition(L.RELEASED),
                attempt=replace(
                    a, state=A.FAILED, error_signature="allocation abandoned"
                ),
            )
            if self.broker:
                self.broker.changes(before)
            return self.store.state(track_id)

    def release(self, request_id: str) -> LeaseRecord:
        with self.store.request_lock(request_id):
            with self.store.lock:
                lease = self.store.data.leases[request_id]
            provider = self.resolver.resolve(lease.target_id).provider
            key = lease.lease_id
            if lease.state is not L.RELEASE_PENDING or not key:
                return lease
            try:
                if self.broker:
                    self.broker.disconnect(key, target_id=lease.target_id)
            except (OSError, MlOrchError, RuntimeError):
                pass
            try:
                provider.release(key)
            except (OSError, MlOrchError, RuntimeError):
                pass  # The acknowledgement may have been lost.
            try:
                state = provider.inspect(key).state
            except (OSError, MlOrchError, RuntimeError):
                state = P.UNKNOWN
            if (
                state is P.UNKNOWN
                and provider.capabilities().allocation.supports_authoritative_absence
            ):
                try:
                    if all(d.lease_id != key for d in provider.list()):
                        state = P.ABSENT
                except (OSError, MlOrchError, RuntimeError):
                    pass
            if state is P.ABSENT:
                lease = lease.transition(L.RELEASED)
                with self.store.lock:
                    attempt = next(
                        (
                            a
                            for a in self.store.data.attempts.values()
                            if a.request_id == request_id
                        ),
                        None,
                    )
                    self.store.save(
                        lease=lease,
                        attempt=attempt.clear_pending_policy() if attempt else None,
                    )
            return lease

    def _manifests(self, track_id: str) -> list[tuple[ManifestDocument, ObjectRef]]:
        t, a, l = self.store.current(track_id)
        storage = self.resolver.resolve(t.target_id).storage
        fence = a.fence(l)
        prefix = f"tracks/{track_id}/attempts/{a.attempt_id}/"
        docs = []
        for item in storage.list(prefix).require_complete():
            if not item.uri.startswith(prefix):
                continue
            name = item.uri.removeprefix(prefix)
            if "/" in name or "\\" in name:
                continue
            if not name.startswith("manifest.") or not name.endswith(".json"):
                continue
            ref = storage.head(item.object_id)
            if (
                not ref
                or ref.object_id != item.object_id
                or ref.uri != item.uri
                or (item.sha256 and item.sha256 != ref.sha256)
            ):
                raise StorageIncompleteListError(item.object_id)
            doc = ManifestDocument.from_json(verify(storage, ref, read=True))
            if (
                doc.track_id,
                doc.attempt_id,
                doc.generation,
                doc.lease_id,
                doc.spec_sha256,
            ) == (
                track_id,
                fence.attempt_id,
                fence.generation,
                fence.lease_id,
                t.spec.compute_spec_sha256(),
            ):
                docs.append((doc, ref))
        return sorted(
            docs, key=lambda pair: (pair[0].seq, pair[1].object_id), reverse=True
        )

    def _freeze(self, key: str) -> None:
        t, a, lease = self.store.current(key)
        if lease.state not in (L.RELEASE_PENDING, L.RELEASED):
            lease = lease.transition(L.RELEASE_PENDING)
        self.store.save(
            track=replace(
                t, result=(), latest_manifest_ref=None, resume_anchor=a.resume_from
            ),
            attempt=replace(a, state=A.FROZEN_CONFLICT),
            lease=lease,
        )
        self.release(lease.request_id)

    def check_conflict(self, track_id: str) -> bool:
        with self.store.track_lock(track_id):
            return self._check_conflict(track_id)

    def _check_conflict(self, track_id: str) -> bool:
        """A later listing can reveal conflicting facts after initial promotion."""
        _, a, _ = self.store.current(track_id)
        if a.state is A.FROZEN_CONFLICT:
            return True
        if not a.terminal:
            return False
        before = self.store.state(track_id)
        for doc, _ref in self._manifests(track_id):
            if doc.manifest_kind is M.CHECKPOINT:
                continue
            if (
                replace(doc, seq=a.terminal.seq, created_at_s=a.terminal.created_at_s)
                != a.terminal
            ):
                self._freeze(track_id)
                if self.broker:
                    self.broker.changes(before)
                return True
        return False

    def reconcile_track(
        self, track_id: str, *, channel_reachable: bool = False
    ) -> TrackState:
        with self.store.track_lock(track_id):
            self.resolver.resolve(self.store.current(track_id)[0].target_id)
            before = self.store.state(track_id)
            _t, a, l = self.store.current(track_id)
            if a.state is A.FROZEN_CONFLICT and l.state in (L.OCCUPIED, L.UNKNOWN):
                # Recover conflicts persisted before lease cleanup was introduced.
                self._freeze(track_id)
            elif l.state is L.ALLOCATION_UNKNOWN:
                self.reconcile_allocation(l.request_id)
            elif l.state in (L.RELEASE_PENDING, L.RELEASED):
                try:
                    self.check_conflict(track_id)
                except (OSError, MlOrchError, ValueError, RuntimeError) as exc:
                    if self.broker:
                        self.broker.emit(track_id, EventKind.STORAGE_WARNING, str(exc))
                before = self.store.state(track_id)
                if l.state is L.RELEASE_PENDING:
                    self.release(l.request_id)
            elif l.state in (L.OCCUPIED, L.UNKNOWN):
                self._adjudicate(track_id, channel_reachable)
            if self.broker:
                self.broker.changes(before)
            return self.store.state(track_id)

    def recheck_lost(self, key: str) -> None:
        with self.store.track_lock(key):
            before = self.store.state(key)
            if before.attempt_state is A.LOST:
                self._adjudicate(key, False)
                if self.broker:
                    self.broker.changes(before)
                if self.store.state(key).attempt_state is not A.LOST:
                    raise GenerationConflictError(
                        "late terminal evidence, review before resume"
                    )

    def _adjudicate(self, key: str, reachable: bool) -> None:
        t, a, lease = self.store.current(key)
        target_binding = self.resolver.resolve(t.target_id)
        provider, storage = target_binding.provider, target_binding.storage
        fence = a.fence(lease)
        try:
            absent = provider.inspect(fence.lease_id).state is P.ABSENT
        except (OSError, MlOrchError, RuntimeError):
            absent = False
        if a.state is A.LOST and not absent:
            raise GenerationConflictError("absence unconfirmed")
        try:
            docs = self._manifests(key)
            terminals = [
                pair for pair in docs if pair[0].manifest_kind is not M.CHECKPOINT
            ]
            anchor = None
            if terminals:
                doc, ref = terminals[0]
                # Sequence and writing time may differ for equivalent re-publications.
                if any(
                    replace(other, seq=doc.seq, created_at_s=doc.created_at_s) != doc
                    for other, _ in terminals[1:]
                ):
                    self._freeze(key)
                    return
                if doc.manifest_kind is M.TERMINAL_SUCCEEDED:
                    _verify_result(storage, doc)
                else:
                    for artifact in doc.artifacts:
                        verify(storage, artifact)
                anchor = doc.resume_anchor
                if (
                    anchor
                    and anchor != a.resume_from
                    and not any(
                        checkpoint.manifest_kind is M.CHECKPOINT
                        and checkpoint.seq < doc.seq
                        and checkpoint.checkpoint_ref == anchor
                        for checkpoint, _ in docs
                    )
                ):
                    anchor = None
                if anchor:
                    verify(storage, anchor)
                state = {
                    M.TERMINAL_SUCCEEDED: A.SUCCEEDED,
                    M.TERMINAL_STOPPED: A.STOPPED,
                    M.TERMINAL_FAILED: A.FAILED,
                }[doc.manifest_kind]
                t = replace(
                    t,
                    latest_manifest_ref=ref,
                    result=doc.artifacts if state is A.SUCCEEDED else (),
                    resume_anchor=anchor
                    or (
                        t.resume_anchor
                        if a.checkpoint_seq < doc.seq
                        else a.resume_from
                    ),
                )
                a = replace(a, terminal=doc, error_signature=doc.error_signature)
            else:
                if not absent and reachable:
                    return
                state = A.LOST if absent else A.UNKNOWN
            if state in (A.LOST, A.FAILED, A.UNKNOWN) and not (terminals and anchor):
                for checkpoint, manifest in docs:
                    if (
                        checkpoint.manifest_kind is M.CHECKPOINT
                        and checkpoint.checkpoint_ref
                        and checkpoint.seq > a.checkpoint_seq
                        and (not terminals or checkpoint.seq < terminals[0][0].seq)
                    ):
                        try:
                            verify(storage, checkpoint.checkpoint_ref)
                        except (FileNotFoundError, StorageIntegrityError):
                            continue  # Retention may have removed a checkpoint.
                        a = replace(a, checkpoint_seq=checkpoint.seq)
                        t = replace(
                            t,
                            resume_anchor=checkpoint.checkpoint_ref,
                            latest_manifest_ref=t.latest_manifest_ref
                            if terminals
                            else manifest,
                        )
                        break
        except (OSError, MlOrchError, ValueError, RuntimeError) as exc:
            if self.broker:
                self.broker.emit(key, EventKind.STORAGE_WARNING, str(exc))
            if a.state is A.LOST:
                raise
            if reachable and not absent:
                return
            t, a, lease = self.store.current(key)
            state = A.UNKNOWN
        target = (
            L.RELEASE_PENDING if AttemptStateMachine.is_terminal(state) else L.UNKNOWN
        )
        if lease.state not in (target, L.RELEASED):
            lease = lease.transition(target)
        self.store.save(track=t, attempt=replace(a, state=state), lease=lease)
