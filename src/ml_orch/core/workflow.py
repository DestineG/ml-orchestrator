"""Durable DAG execution over the local control service."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import get_ident
from uuid import uuid4

from ml_orch.contracts import (
    Amount,
    Count,
    Digest,
    ErrorSignature,
    HeaderToken,
    Message,
    Name,
    Positive,
    RelayPlacement,
    canonical_json,
    truncate_error_signature,
)
from ml_orch.contracts.enums import AttemptState, BillingUnit, LeaseState
from ml_orch.contracts.errors import (
    GenerationConflictError,
    HardwareIncompatibleError,
    IdempotencyConflictError,
    MlOrchError,
    StorageConflictError,
    StorageIntegrityError,
    TargetUnavailableError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import ObjectRef, StorageBackend

from ._locks import exclusive_file_lock
from .advisor import RightSizingAdvisor
from .local_service import LocalControlService
from .targets import ExecutionTarget

WORKFLOW_WAL_SCHEMA_VERSION = 1


class NodeStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"
    SKIPPED = "SKIPPED"


class WorkflowStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"


class ArtifactSource(str, Enum):
    ARTIFACT = "artifact"
    RESUME_ANCHOR = "resume_anchor"


class InputSlot(str, Enum):
    DATASET = "dataset"
    INITIAL_WEIGHTS = "initial_weights"


@dataclass(frozen=True)
class ArtifactBinding(Message):
    from_node: Name
    as_input: InputSlot = InputSlot.DATASET
    source_kind: ArtifactSource = ArtifactSource.ARTIFACT
    artifact_name: Name | None = None
    artifact_index: Count | None = None
    dynamic_weights: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        name = self.artifact_name
        if name and (
            PureWindowsPath(name).anchor
            or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise ValueError("expected relative artifact path")
        if self.source_kind is ArtifactSource.RESUME_ANCHOR:
            if name or self.artifact_index is not None:
                raise ValueError("resume anchor takes no selector")
        elif name and self.artifact_index is not None:
            raise ValueError("ambiguous selector")


@dataclass(frozen=True)
class WorkflowNode(Message):
    node_id: Name
    spec: ExperimentSpec
    policy: ExperimentPolicy
    depends_on: tuple[Name, ...] = ()
    target_id: Name | None = None
    candidate_targets: tuple[Name, ...] = ()
    relay_after: Name | None = None
    allow_cold_fallback: bool = False
    bindings: tuple[ArtifactBinding, ...] = ()
    history_track_ids: tuple[Name, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,90}", self.node_id):
            raise ValueError("invalid node ID")


@dataclass(frozen=True)
class WorkflowSpec(Message):
    nodes: tuple[WorkflowNode, ...]
    name: Name | None = None
    grant_id: Name | None = None
    recipe_digest: Digest | None = None
    target_config_digest: Digest | None = None
    input_digests: Mapping[Name, tuple[Digest, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Submission(Message):
    track_id: Name
    attempt_id: Name
    target_id: Name
    spec: ExperimentSpec
    code_ref: ObjectRef
    dataset_refs: tuple[ObjectRef, ...] = ()
    initial_weights_ref: ObjectRef | None = None
    relay: RelayPlacement | None = None


@dataclass(frozen=True)
class ArtifactBridgeReceipt(Message):
    src_namespace: Name
    dst_namespace: Name
    source: ObjectRef
    uri: Name
    object_id: Name | None = None
    destination: ObjectRef | None = None


@dataclass(frozen=True)
class NodeState(Message):
    node_id: Name
    status: NodeStatus = NodeStatus.PENDING
    target_id: Name | None = None
    track_id: Name | None = None
    attempt_id: Name | None = None
    spec_sha256: Digest | None = None
    artifacts: tuple[ObjectRef, ...] = ()
    resume_anchor: ObjectRef | None = None
    submitting: Submission | None = None
    rejected_targets: tuple[Name, ...] = ()
    error_signature: ErrorSignature | None = None


@dataclass(frozen=True)
class WorkflowState(Message):
    workflow_id: Name
    spec: WorkflowSpec
    status: WorkflowStatus
    nodes: Mapping[Name, NodeState]
    created_at_s: Amount
    updated_at_s: Amount
    stop_requested: bool = False


@dataclass(frozen=True)
class WorkflowReceipt(Message):
    digest: Digest
    workflow_id: Name
    target_config_digest: Digest | None = None
    input_digests: Mapping[Name, tuple[Digest, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowJournal(Message):
    schema_version: Positive = WORKFLOW_WAL_SCHEMA_VERSION
    workflows: Mapping[Name, WorkflowState] = field(default_factory=dict)
    receipts: Mapping[HeaderToken, WorkflowReceipt] = field(default_factory=dict)
    bridges: Mapping[Digest, ArtifactBridgeReceipt] = field(default_factory=dict)


def _ordered(spec: WorkflowSpec) -> list[WorkflowNode]:
    nodes = {n.node_id: n for n in spec.nodes}
    if not nodes or len(nodes) != len(spec.nodes):
        raise ValueError("empty workflow or duplicate node ID")
    children: dict[str, list[str]] = {k: [] for k in nodes}
    degree = {k: len(n.depends_on) for k, n in nodes.items()}
    ready = deque(k for k in nodes if not degree[k])
    for key, n in nodes.items():
        deps = set(n.depends_on)
        if len(deps) != degree[key] or key in deps or not deps.issubset(nodes):
            raise ValueError("invalid dependencies")
        if n.relay_after and n.relay_after not in deps:
            raise ValueError("relay must follow a dependency")
        weights = False
        for binding in n.bindings:
            if binding.from_node not in deps:
                raise ValueError("binding must reference a dependency")
            if binding.as_input is InputSlot.INITIAL_WEIGHTS:
                if weights or binding.dynamic_weights != (
                    n.spec.initial_weights_sha256 is None
                ):
                    raise ValueError("invalid initial weights binding")
                weights = True
        for dep in deps:
            children[dep].append(key)
    result = []
    while ready:
        key = ready.popleft()
        result.append(nodes[key])
        for child in children[key]:
            degree[child] -= 1
            if not degree[child]:
                ready.append(child)
    if len(result) != len(nodes):
        raise ValueError("workflow cycle")
    return result


def _status(nodes: Mapping[str, NodeState], stopped: bool) -> WorkflowStatus:
    states = {n.status for n in nodes.values()}
    if states == {NodeStatus.SUCCEEDED}:
        return WorkflowStatus.SUCCEEDED
    if states == {NodeStatus.PENDING}:
        return WorkflowStatus.PENDING
    if states & {NodeStatus.RUNNING, NodeStatus.PENDING}:
        return WorkflowStatus.RUNNING
    if NodeStatus.FAILED in states:
        return WorkflowStatus.FAILED
    return (
        WorkflowStatus.STOPPED
        if stopped or NodeStatus.STOPPED in states
        else WorkflowStatus.FAILED
    )


def _select(parent: NodeState, binding: ArtifactBinding) -> ObjectRef:
    if binding.source_kind is ArtifactSource.RESUME_ANCHOR:
        if parent.resume_anchor:
            return parent.resume_anchor
    elif binding.artifact_name:
        name = binding.artifact_name
        prefix = f"tracks/{parent.track_id}/attempts/{parent.attempt_id}/"
        paths = {prefix + "artifacts/" + name}
        if name == "result.json":
            paths.add(prefix + name)
        matches = [r for r in parent.artifacts if r.uri in paths]
        if len(matches) == 1:
            return matches[0]
    else:
        index = binding.artifact_index or 0
        if index < len(parent.artifacts):
            return parent.artifacts[index]
    raise StorageIntegrityError("missing or ambiguous upstream artifact")


def _verify_head(storage: StorageBackend, ref: ObjectRef) -> None:
    if storage.head(ref.object_id) != ref:
        raise StorageIntegrityError(ref.object_id)


def _download(storage: StorageBackend, ref: ObjectRef, path: Path) -> None:
    _verify_head(storage, ref)
    storage.get_file(ref, str(path))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if path.stat().st_size != ref.size or digest.hexdigest() != ref.sha256:
        raise StorageIntegrityError("corrupt bridge source")


class WorkflowEngine:
    def __init__(
        self,
        service: LocalControlService,
        state_dir: str | Path | None = None,
        *,
        advisor: RightSizingAdvisor | None = None,
    ) -> None:
        self.service = service
        self.advisor = advisor
        root = (
            service.store.path.parent
            if state_dir is None
            else Path(state_dir).resolve()
        )
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workflow.wal"
        # Share the process RLock across service instances using this WAL.
        self._mutex = service.store.mutex("workflow", str(self.path))
        self._journal: WorkflowJournal
        with self._locked():
            pass

    @contextmanager
    def _locked(self) -> Iterator[None]:
        # Only load or commit the journal here. Provider and storage I/O run outside.
        with (
            self._mutex,
            self.path.with_suffix(".lock").open("a+b") as handle,
            exclusive_file_lock(handle),
        ):
            if self.path.exists():
                raw = self.path.read_bytes()
                journal = WorkflowJournal.from_json(raw)
                if journal.schema_version != WORKFLOW_WAL_SCHEMA_VERSION or set(
                    json.loads(raw)
                ) != {f.name for f in fields(journal)}:
                    raise ValueError("unsupported or incomplete workflow WAL")
                self._journal = journal
            else:
                self._journal = WorkflowJournal()
            yield

    def _commit(self, journal: WorkflowJournal) -> None:
        tmp = self.path.with_suffix(f".{os.getpid()}.{get_ident()}.{uuid4().hex}.tmp")
        try:
            with tmp.open("xb") as stream:
                stream.write(journal.to_json())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)
        if os.name == "posix":
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._journal = journal

    @contextmanager
    def _wf_lock(self, workflow_id: str) -> Iterator[None]:
        locks_dir = self.path.parent / "locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_file = locks_dir / (
            "wf_"
            + hashlib.sha256(workflow_id.encode("utf-8")).hexdigest()[:32]
            + ".lock"
        )
        with (
            self.service.store.mutex(str(self.path), workflow_id),
            lock_file.open("a+b") as handle,
            exclusive_file_lock(handle),
        ):
            yield

    def _save(
        self, wf: WorkflowState, nodes: Mapping[str, NodeState], *, stop: bool = False
    ) -> WorkflowState:
        stopped = wf.stop_requested or stop
        state = replace(
            wf,
            nodes=nodes,
            stop_requested=stopped,
            status=_status(nodes, stopped),
            updated_at_s=time.time(),
        )
        with self._locked():
            if self._journal.workflows[wf.workflow_id] != wf:
                raise GenerationConflictError("stale workflow tick")
            self._commit(
                replace(
                    self._journal,
                    workflows={**self._journal.workflows, wf.workflow_id: state},
                )
            )
        return state

    def _targets(self, node: WorkflowNode) -> tuple[str, ...]:
        ids = ((node.target_id,) if node.target_id else ()) + node.candidate_targets
        return ids or (self.service._active(None).target_id,)

    def _active(self, key: str) -> bool:
        try:
            self.service._active(key)
            return True
        except (ValueError, TargetUnavailableError):
            return False

    def submit_workflow(
        self, spec: WorkflowSpec, *, idempotency_key: str | None = None
    ) -> WorkflowState:
        with self._locked():
            receipts = dict(self._journal.receipts)
            key = uuid4().hex
            if idempotency_key is not None:
                payload = spec.to_dict()
                if not spec.input_digests:
                    payload.pop("input_digests")
                if spec.recipe_digest is None:
                    payload.pop("recipe_digest")
                if spec.target_config_digest is None:
                    payload.pop("target_config_digest")
                if spec.grant_id is None:
                    payload.pop("grant_id")
                digest = hashlib.sha256(canonical_json(payload)).hexdigest()
                prior = receipts.get(idempotency_key)
                if prior:
                    if prior.digest != digest:
                        raise IdempotencyConflictError()
                    return self._journal.workflows[prior.workflow_id]
                receipts[idempotency_key] = WorkflowReceipt(
                    digest, key, spec.target_config_digest, spec.input_digests
                )
            for node in _ordered(spec):
                if (
                    node.relay_after
                    and not node.policy.allow_warm_reuse
                    and not node.allow_cold_fallback
                ):
                    raise ValueError("strict relay requires allow_warm_reuse=True")
                ids = self._targets(node)
                if len(ids) != len(set(ids)) or not any(self._active(k) for k in ids):
                    raise ValueError("duplicate candidates or no active target")
            now = time.time()
            wf = WorkflowState(
                key,
                spec,
                WorkflowStatus.PENDING,
                {n.node_id: NodeState(n.node_id) for n in spec.nodes},
                now,
                now,
            )
            self._commit(
                replace(
                    self._journal,
                    workflows={**self._journal.workflows, key: wf},
                    receipts=receipts,
                )
            )
            return wf

    def get_workflow_state(self, workflow_id: str) -> WorkflowState:
        with self._locked():
            return self._journal.workflows[workflow_id]

    def list_workflows(self) -> list[WorkflowState]:
        with self._locked():
            return sorted(self._journal.workflows.values(), key=lambda w: w.workflow_id)

    def tick_all(self) -> list[WorkflowState]:
        return [
            self.tick_workflow(w.workflow_id)
            for w in self.list_workflows()
            if w.status in (WorkflowStatus.PENDING, WorkflowStatus.RUNNING)
            or self._pending_releases(w)
        ]

    def _receipt(self, key: str, receipt: ArtifactBridgeReceipt) -> None:
        try:
            with self._locked():
                prior = self._journal.bridges.get(key)
                if prior and prior not in (receipt, replace(receipt, destination=None)):
                    raise GenerationConflictError("bridge receipt changed")
                self._commit(
                    replace(
                        self._journal, bridges={**self._journal.bridges, key: receipt}
                    )
                )
        except OSError as exc:
            # A failed fsync can leave the new image on disk. Abort this tick
            # instead of treating it as a retryable storage adapter failure.
            raise RuntimeError("could not persist bridge receipt") from exc

    def _bridge(
        self, src: ExecutionTarget, dst: ExecutionTarget, ref: ObjectRef
    ) -> ObjectRef:
        a, b = src.record().storage_namespace_id, dst.record().storage_namespace_id
        storage = dst.storage
        if a == b:
            _verify_head(storage, ref)
            return ref
        key = hashlib.sha256(canonical_json([a, b, ref.to_dict()])).hexdigest()
        with self.service.store.mutex("workflow-bridge", key):
            return self._copy_bridge(src.storage, storage, ref, a, b, key)

    def _copy_bridge(
        self,
        source: StorageBackend,
        storage: StorageBackend,
        ref: ObjectRef,
        a: str,
        b: str,
        key: str,
    ) -> ObjectRef:
        uri = f"inputs/workflow/bridges/{key}"
        with self._locked():
            receipt = self._journal.bridges.get(key)
        result = None
        if receipt:
            if (
                receipt.src_namespace,
                receipt.dst_namespace,
                receipt.source,
                receipt.uri,
            ) != (a, b, ref, uri):
                raise StorageIntegrityError("bridge receipt mismatch")
            if receipt.destination:
                result = receipt.destination
            elif receipt.object_id:
                result = storage.head(receipt.object_id)
            else:
                # Backends without preallocation may have published by URI.
                matches = [
                    i for i in storage.list(uri).require_complete() if i.uri == uri
                ]
                if len(matches) > 1:
                    raise StorageIntegrityError("ambiguous bridge destination")
                if matches:
                    result = storage.head(matches[0].object_id)
                    if not result:
                        raise StorageIntegrityError("missing bridge destination")
        if result is None:
            with TemporaryDirectory() as directory:
                tmp = Path(directory) / "object"
                _download(source, ref, tmp)
                if receipt is None:
                    oid = (
                        storage.pregenerate_id()
                        if storage.capabilities().supports_pregenerated_id
                        else None
                    )
                    receipt = ArtifactBridgeReceipt(a, b, ref, uri, oid)
                    self._receipt(key, receipt)
                try:
                    result = storage.put_file(
                        str(tmp),
                        uri,
                        object_id=receipt.object_id,
                        packaging=ref.packaging,
                    )
                except StorageConflictError:
                    if (
                        not receipt.object_id
                        or (existing := storage.head(receipt.object_id)) is None
                    ):
                        raise
                    result = existing
        assert receipt
        if (
            result.uri != uri
            or receipt.object_id not in (None, result.object_id)
            or (result.size, result.sha256, result.packaging)
            != (ref.size, ref.sha256, ref.packaging)
        ):
            raise StorageIntegrityError("bridge destination mismatch")
        _verify_head(storage, result)
        if not receipt.destination:
            self._receipt(key, replace(receipt, destination=result))
        return result

    def _prepare(
        self,
        wf: WorkflowState,
        nodes: Mapping[str, NodeState],
        node: WorkflowNode,
        key: str,
    ) -> Submission:
        target = self.service.resolve(key)
        spec = node.spec
        inputs = self.service._resolve_inputs(target, spec)
        code, datasets, weights = inputs
        for binding in node.bindings:
            parent = nodes[binding.from_node]
            assert parent.target_id
            ref = _select(parent, binding)
            if binding.as_input is InputSlot.INITIAL_WEIGHTS:
                if binding.dynamic_weights:
                    spec = replace(spec, initial_weights_sha256=ref.sha256)
                elif spec.initial_weights_sha256 != ref.sha256:
                    raise StorageIntegrityError("initial weights digest mismatch")
            bound = self._bridge(self.service.resolve(parent.target_id), target, ref)
            if binding.as_input is InputSlot.DATASET:
                datasets += (bound,)
            else:
                weights = bound
        relay = None
        if node.relay_after and node.policy.allow_warm_reuse:
            parent = nodes[node.relay_after]
            if parent.target_id == key:
                assert parent.track_id and parent.attempt_id
                relay = RelayPlacement(
                    parent.track_id,
                    parent.attempt_id,
                    f"wf-{wf.workflow_id}-{node.node_id}",
                    node.allow_cold_fallback,
                )
        return Submission(
            uuid4().hex, uuid4().hex, key, spec, code, datasets, weights, relay
        )

    def _enrolled(self, intent: Submission) -> bool:
        with self.service.store.lock:
            return intent.track_id in self.service.store.data.tracks

    @staticmethod
    def _failed(state: NodeState, reason: str) -> NodeState:
        return replace(
            state,
            submitting=None,
            status=NodeStatus.FAILED,
            error_signature=truncate_error_signature(reason) or "submission_failed",
        )

    def _enroll(
        self, wf: WorkflowState, node: WorkflowNode, state: NodeState
    ) -> NodeState:
        intent = state.submitting
        assert intent
        if not self._enrolled(intent):
            if wf.stop_requested:
                return replace(
                    state,
                    submitting=None,
                    status=NodeStatus.SKIPPED
                    if node.depends_on
                    else NodeStatus.STOPPED,
                )
            try:
                self.service._submit_workflow_track(
                    track_id=intent.track_id,
                    attempt_id=intent.attempt_id,
                    target_id=intent.target_id,
                    spec=intent.spec,
                    policy=node.policy,
                    inputs=(
                        intent.code_ref,
                        intent.dataset_refs,
                        intent.initial_weights_ref,
                    ),
                    relay=intent.relay,
                    grant_id=wf.spec.grant_id,
                    workflow_id=wf.workflow_id,
                )
            except (MlOrchError, OSError, ValueError, KeyError) as exc:
                enrolled = self._enrolled(intent)
                if isinstance(exc, (HardwareIncompatibleError, TargetUnavailableError)):
                    with self.service.store.lock:
                        data = self.service.store.data
                        attempt = data.attempts.get(intent.attempt_id)
                        lease = (
                            data.leases.get(attempt.request_id or "")
                            if attempt
                            else None
                        )
                    if not enrolled or (
                        lease is not None
                        and lease.descriptor is None
                        and lease.state is LeaseState.RELEASED
                    ):
                        reject_target = isinstance(exc, HardwareIncompatibleError) or (
                            enrolled and intent.relay is not None
                        )
                        return replace(
                            state,
                            status=NodeStatus.PENDING,
                            submitting=None,
                            track_id=None,
                            attempt_id=None,
                            target_id=None,
                            rejected_targets=(
                                (*state.rejected_targets, intent.target_id)
                                if reject_target
                                else state.rejected_targets
                            ),
                        )
                if not enrolled:
                    if isinstance(exc, TargetUnavailableError):
                        return replace(state, submitting=None)
                    if isinstance(exc, OSError) or (
                        isinstance(exc, MlOrchError)
                        and exc.retryable
                        and not isinstance(exc, StorageIntegrityError)
                    ):
                        return state
                    return self._failed(state, str(exc))
        return replace(
            state,
            submitting=None,
            status=NodeStatus.RUNNING,
            target_id=intent.target_id,
            track_id=intent.track_id,
            attempt_id=intent.attempt_id,
            spec_sha256=intent.spec.compute_spec_sha256(),
        )

    def _admit(
        self,
        wf: WorkflowState,
        nodes: dict[str, NodeState],
        node: WorkflowNode,
        attempted: str | None,
    ) -> WorkflowState:
        key = node.node_id
        state = nodes[key]
        unavailable: set[str] = set()
        try:
            candidates = [
                k for k in self._targets(node) if k not in state.rejected_targets
            ]
            parent = nodes[node.relay_after].target_id if node.relay_after else None
            if node.relay_after and not node.allow_cold_fallback:
                candidates = [
                    k
                    for k in candidates
                    if k == parent and node.policy.allow_warm_reuse
                ]
            if (
                self.service.ledger.require_grant
                and not wf.spec.grant_id
                and candidates
            ):
                paid = {
                    r.target_id
                    for r in self.service.list_targets()
                    if r.billing_unit is not BillingUnit.NONE
                }
                candidates = [k for k in candidates if k not in paid]
                if not candidates:
                    nodes[key] = self._failed(
                        state, "grant: paid target requires an active grant"
                    )
                    return wf
            if self.advisor and not node.target_id:
                candidates = self.advisor.rank_targets(
                    node.spec,
                    node.policy,
                    candidates,
                    history_track_ids=node.history_track_ids,
                    unavailable=unavailable,
                    grant_id=wf.spec.grant_id,
                    workflow_id=wf.workflow_id,
                )
            if parent and parent in candidates:
                candidates.remove(parent)
                candidates.insert(0, parent)
        except TargetUnavailableError:
            return wf
        except ValueError as exc:
            nodes[key] = self._failed(state, str(exc))
            return wf
        deferred = bool(unavailable)
        registered = {t.target_id for t in self.service.list_targets()}
        for target in candidates:
            if target not in registered:
                continue
            if target == attempted:
                deferred = True
                continue
            try:
                self.service._active(target)
            except ValueError:
                continue
            except TargetUnavailableError:
                deferred = True
                continue
            try:
                intent = self._prepare(wf, nodes, node, target)
            except HardwareIncompatibleError:
                state = nodes[key] = replace(
                    state, rejected_targets=(*state.rejected_targets, target)
                )
                wf = self._save(wf, nodes)
                continue
            except TargetUnavailableError:
                deferred = True
                continue
            except OSError:
                return wf
            except GenerationConflictError:
                raise
            except (ValueError, KeyError, MlOrchError) as exc:
                if (
                    isinstance(exc, MlOrchError)
                    and exc.retryable
                    and not isinstance(exc, StorageIntegrityError)
                ):
                    return wf
                nodes[key] = self._failed(state, str(exc))
                return wf
            nodes[key] = replace(state, submitting=intent)
            wf = self._save(wf, nodes)
            state = nodes[key] = self._enroll(wf, node, nodes[key])
            wf = self._save(wf, nodes)
            if state.status is not NodeStatus.PENDING or state.submitting:
                return wf
            deferred |= target not in state.rejected_targets
        if not deferred:
            nodes[key] = self._failed(state, "no eligible targets")
        return wf

    def _stop_node(self, state: NodeState) -> None:
        assert state.track_id
        store = self.service.store
        try:
            with store.track_lock(state.track_id):
                track, _, _ = store.snapshot(state.track_id)
                if track.attempt_id == state.attempt_id:
                    self.service.stop_experiment(state.track_id)
        except (OSError, MlOrchError):
            pass

    def _reconcile_stop(self, state: NodeState) -> None:
        assert state.track_id
        store = self.service.store
        _, attempt, lease = store.snapshot(state.track_id)
        if not lease or attempt.attempt_id != state.attempt_id:
            return
        # Never enter the launch path after an authoritative absence.
        if lease.state is LeaseState.ALLOCATING and lease.acquire_sent:
            with store.request_os_lock(lease.request_id):
                store.save(lease=lease.transition(LeaseState.ALLOCATION_UNKNOWN))
            _, _, lease = store.current(state.track_id)
        if lease.state is LeaseState.ALLOCATION_UNKNOWN:
            lease = self.service.reconciler.reconcile_allocation(lease.request_id)
        if lease.state is LeaseState.ALLOCATING:
            self._stop_node(state)
        elif lease.state is LeaseState.BOOTSTRAPPING or (
            lease.state is LeaseState.OCCUPIED
            and not attempt.start_accepted
            and attempt.start_intent is None
        ):
            attempt.require_active_on(lease)
            store.save(
                attempt=replace(attempt, state=AttemptState.STOPPED),
                lease=lease.transition(LeaseState.RELEASE_PENDING),
            )
            self.service.reconciler.reconcile_lease(lease.request_id)
        elif lease.state is not LeaseState.ALLOCATION_UNKNOWN:
            self.service._reconcile_track(state.track_id)
            if not attempt.start_accepted:
                self._stop_node(state)

    def _pending_releases(self, wf: WorkflowState) -> set[str]:
        with self.service.store.lock:
            data = self.service.store.data
            return {
                lease.request_id
                for node in wf.nodes.values()
                if node.status not in (NodeStatus.PENDING, NodeStatus.RUNNING)
                and node.attempt_id
                and (attempt := data.attempts.get(node.attempt_id))
                and (lease := data.leases.get(attempt.request_id or ""))
                and lease.state is LeaseState.RELEASE_PENDING
                and node.attempt_id == (lease.owner_attempt_id or lease.last_attempt_id)
            }

    def _poll(self, state: NodeState, stopping: bool) -> NodeState:
        assert state.track_id and state.attempt_id
        store = self.service.store
        try:
            with store.track_lock(state.track_id):
                if store.snapshot(state.track_id)[0].attempt_id == state.attempt_id:
                    if stopping:
                        self._reconcile_stop(state)
                    else:
                        observed = self.service.poll_track(
                            state.track_id, log_offset=None
                        )
                        if observed.lease_state is LeaseState.RELEASE_PENDING:
                            self.service.reconcile_track(state.track_id)
        except (OSError, MlOrchError):
            pass
        with store.lock:
            track = store.data.tracks[state.track_id]
            attempt = store.data.attempts[state.attempt_id]
        if attempt.state is AttemptState.SUCCEEDED:
            current = track.attempt_id == state.attempt_id
            terminal = attempt.terminal
            return replace(
                state,
                status=NodeStatus.SUCCEEDED,
                artifacts=track.result
                if current
                else (terminal.artifacts if terminal else ()),
                resume_anchor=track.resume_anchor
                if current
                else (terminal.resume_anchor if terminal else None),
            )
        if attempt.state is AttemptState.STOPPED:
            return replace(state, status=NodeStatus.STOPPED)
        if attempt.state in (
            AttemptState.FAILED,
            AttemptState.LOST,
            AttemptState.FROZEN_CONFLICT,
        ):
            terminal = attempt.terminal
            return self._failed(
                state,
                attempt.error_signature
                or (terminal and terminal.error_signature)
                or attempt.state.value,
            )
        return state

    def _tick(self, wf: WorkflowState) -> WorkflowState:
        nodes = dict(wf.nodes)
        order = _ordered(wf.spec)
        attempted: dict[str, str] = {}
        for node in order:
            state = nodes[node.node_id]
            if state.submitting:
                attempted[node.node_id] = state.submitting.target_id
                nodes[node.node_id] = self._enroll(wf, node, state)
                wf = self._save(wf, nodes)
        if wf.stop_requested:
            # Cancel all queued jobs before polling can dispatch a successor.
            for state in nodes.values():
                if state.status is NodeStatus.RUNNING and state.track_id:
                    self._stop_node(state)
        for key, state in nodes.items():
            if state.status is NodeStatus.RUNNING:
                nodes[key] = self._poll(state, wf.stop_requested)
        for node in order:
            key = node.node_id
            state = nodes[key]
            if state.status is not NodeStatus.PENDING or state.submitting:
                continue
            parents = {nodes[p].status for p in node.depends_on}
            if wf.stop_requested or parents & {
                NodeStatus.FAILED,
                NodeStatus.STOPPED,
                NodeStatus.SKIPPED,
            }:
                nodes[key] = replace(
                    state, status=NodeStatus.SKIPPED if parents else NodeStatus.STOPPED
                )
            elif parents.issubset({NodeStatus.SUCCEEDED}):
                wf = self._admit(wf, nodes, node, attempted.get(key))
        return self._save(wf, nodes)

    def tick_workflow(self, workflow_id: str) -> WorkflowState:
        with self._wf_lock(workflow_id):
            wf = self.get_workflow_state(workflow_id)
            for request_id in self._pending_releases(wf):
                try:
                    self.service.reconciler.reconcile_lease(request_id)
                except (OSError, MlOrchError):
                    pass
            if wf.status not in (WorkflowStatus.PENDING, WorkflowStatus.RUNNING):
                return wf
            return self._tick(wf)

    def stop_workflow(self, workflow_id: str) -> WorkflowState:
        with self._wf_lock(workflow_id):
            wf = self.get_workflow_state(workflow_id)
            if wf.status not in (WorkflowStatus.PENDING, WorkflowStatus.RUNNING):
                return wf
            stopped = self._save(wf, wf.nodes, stop=True)
            return self._tick(stopped)
