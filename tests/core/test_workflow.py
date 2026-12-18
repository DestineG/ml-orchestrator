from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414
from test_relay import warm as warm  # noqa: PLC0414

from ml_orch.contracts.compute import AllocationCapabilities, NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState, LeaseState, ManifestKind
from ml_orch.contracts.errors import (
    HardwareIncompatibleError,
    IdempotencyConflictError,
    PolicyFrozenError,
    StorageConflictError,
    StorageIntegrityError,
    TargetUnavailableError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import (
    DownloadRequest,
    ManifestDocument,
    ObjectRef,
    StorageBackend,
    StorageProxyPolicy,
)
from ml_orch.contracts.workload import WorkloadResult
from ml_orch.core import (
    ArtifactBinding,
    ArtifactSource,
    ExecutionTarget,
    InputSlot,
    LocalControlService,
    NodeState,
    NodeStatus,
    RightSizingAdvisor,
    TargetProfile,
    WorkflowEngine,
    WorkflowJournal,
    WorkflowNode,
    WorkflowSpec,
    WorkflowStatus,
)
from ml_orch.core.workflow import _select
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.compute import MockComputeProvider
from ml_orch.providers.storage.local_dir import (
    FaultInjectingStorageBackend,
    LocalDirBackend,
)


def root(r: Rig) -> WorkflowNode:
    return WorkflowNode("root", r.spec, r.policy)


def test_validation(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service)
    a = root(rig)
    b = replace(a, node_id="child", depends_on=("root",))
    weights = ArtifactBinding("root", InputSlot.INITIAL_WEIGHTS, dynamic_weights=True)
    with pytest.raises(ValueError):
        replace(a, node_id="bad/id")
    for name in ("../file", "/file", "x/../file", "C:/file"):
        with pytest.raises(ValueError):
            ArtifactBinding("root", artifact_name=name)
    with pytest.raises(ValueError):
        ArtifactBinding("root", artifact_name="x", artifact_index=0)
    with pytest.raises(ValueError):
        ArtifactBinding(
            "root", source_kind=ArtifactSource.RESUME_ANCHOR, artifact_index=0
        )
    invalid: list[tuple[WorkflowNode, ...]] = [
        (),
        (a, a),
        (b,),
        (replace(a, depends_on=("root",)),),
        (replace(a, depends_on=("child",)), b),
        (a, replace(b, depends_on=("root", "root"))),
        (a, replace(b, relay_after="other")),
        (a, replace(b, bindings=(ArtifactBinding("other"),))),
        (a, replace(b, bindings=(weights, weights))),
        (a, replace(b, bindings=(replace(weights, dynamic_weights=False),))),
        (
            a,
            replace(
                b,
                spec=replace(b.spec, initial_weights_sha256="0" * 64),
                bindings=(weights,),
            ),
        ),
        (replace(a, target_id="missing"),),
        (replace(a, target_id="default", candidate_targets=("default",)),),
    ]
    for nodes in invalid:
        with pytest.raises(ValueError):
            engine.submit_workflow(WorkflowSpec(nodes))
    assert not engine.path.exists()


def test_replay_and_wal(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service)
    spec = WorkflowSpec((root(rig),))
    a = engine.submit_workflow(spec, idempotency_key="abc")
    b = engine.submit_workflow(spec)
    stopped = engine.stop_workflow(a.workflow_id)
    assert stopped.status is WorkflowStatus.STOPPED
    assert engine.list_workflows() == sorted([stopped, b], key=lambda w: w.workflow_id)
    assert engine.tick_all()[0].workflow_id == b.workflow_id
    rig.service.drain_target("default")
    assert engine.submit_workflow(spec, idempotency_key="abc") == stopped
    with pytest.raises(IdempotencyConflictError):
        engine.submit_workflow(replace(spec, name="different"), idempotency_key="abc")
    with pytest.raises(KeyError):
        engine.get_workflow_state("unknown")
    for raw in (b"bad", b"{}", WorkflowJournal(schema_version=2).to_json()):
        engine.path.write_bytes(raw)
        with pytest.raises(ValueError):
            WorkflowEngine(rig.service)
        assert engine.path.read_bytes() == raw


@pytest.mark.parametrize("enrolled", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_enrollment_crash(rig: Rig, enrolled: bool, stop: bool) -> None:
    engine = WorkflowEngine(rig.service)
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    hook = "_dispatch_relay_queue" if enrolled else "_submit_workflow_track"
    with (
        patch.object(rig.service, hook, side_effect=RuntimeError("crash")),
        pytest.raises(RuntimeError, match="crash"),
    ):
        engine.tick_workflow(key)
    intent = engine.get_workflow_state(key).nodes["root"].submitting
    assert intent and len(rig.service.store.data.tracks) == int(enrolled)
    service = rig.reload()
    engine = WorkflowEngine(service)
    wf = engine.stop_workflow(key) if stop else engine.tick_workflow(key)
    state = wf.nodes["root"]
    assert state.submitting is None
    if stop and not enrolled:
        assert state.status is NodeStatus.STOPPED and not service.store.data.tracks
        return
    assert state.track_id == intent.track_id and state.attempt_id == intent.attempt_id
    assert (
        len(service.store.data.tracks)
        == len(service.list_leases())
        == len(rig.provider.acquire_calls)
        == 1
    )
    assert bool(rig.stops) == stop


def test_failover_and_budget(rig: Rig) -> None:
    other = MockComputeProvider(connect_url_factory=rig.provider.connect_url_factory)
    rig.service.add_target(ExecutionTarget("other", other, rig.storage))
    engine = WorkflowEngine(rig.service)
    node = replace(root(rig), target_id="default", candidate_targets=("other",))
    spec = WorkflowSpec((node,))
    with patch.object(
        rig.provider, "estimate_rate_per_hour", side_effect=HardwareIncompatibleError()
    ):
        state = engine.tick_workflow(engine.submit_workflow(spec).workflow_id).nodes[
            "root"
        ]
    assert state.target_id == "other" and state.rejected_targets == ("default",)
    rig.provider.rate_per_hour = 9999
    failed = engine.tick_workflow(engine.submit_workflow(spec).workflow_id)
    assert (
        failed.status is WorkflowStatus.FAILED and failed.nodes["root"].error_signature
    )
    assert len(other.acquire_calls) == 1 and not rig.provider.acquire_calls


def test_saturation_stop_and_pending(rig: Rig) -> None:
    rig.service.add_target(
        ExecutionTarget("limited", rig.provider, rig.storage, max_active_leases=1)
    )
    engine = WorkflowEngine(rig.service)
    a = replace(root(rig), target_id="limited", policy=replace(rig.policy, max_cu=2))
    b = replace(a, node_id="waiting")
    c = replace(a, node_id="child", depends_on=("root",))
    key = engine.submit_workflow(WorkflowSpec((a, b, c))).workflow_id
    wf = engine.tick_workflow(key)
    assert (
        wf.nodes["waiting"].status is NodeStatus.PENDING
        and not wf.nodes["waiting"].rejected_targets
    )
    stopping = engine.stop_workflow(key)
    assert stopping.stop_requested and rig.stops
    assert stopping.nodes["waiting"].status is NodeStatus.STOPPED
    assert stopping.nodes["child"].status is NodeStatus.SKIPPED
    track = rig.service.store.state(wf.nodes["root"].track_id or "")
    rig.storage.publish(track, rig.doc(ManifestKind.TERMINAL_STOPPED))
    rig.service.reconcile_track(track.track_id)
    assert engine.tick_workflow(key).status is WorkflowStatus.STOPPED


def test_failure_isolation(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service)
    a = replace(root(rig), policy=replace(rig.policy, max_cu=2))
    b = replace(a, node_id="b", depends_on=("root",))
    c = replace(a, node_id="c", depends_on=("b",))
    d = replace(a, node_id="d")
    key = engine.submit_workflow(WorkflowSpec((c, b, a, d))).workflow_id
    wf = engine.tick_workflow(key)
    store = rig.service.store
    _, attempt, _ = store.current(wf.nodes["root"].track_id or "")
    store.save(
        attempt=replace(attempt, state=AttemptState.FAILED, error_signature="boom")
    )
    other = store.state(wf.nodes["d"].track_id or "")
    rig.storage.publish(other, rig.doc())
    rig.service.reconcile_track(other.track_id)
    poll = rig.service.poll_track

    def flaky(track_id: str, *, log_offset: int | None = None) -> TrackState:
        if track_id != other.track_id:
            raise OSError("offline")
        return poll(track_id, log_offset=log_offset)

    with patch.object(rig.service, "poll_track", side_effect=flaky):
        wf = engine.tick_workflow(key)
    assert (
        wf.status is WorkflowStatus.FAILED
        and wf.nodes["root"].error_signature == "boom"
    )
    assert wf.nodes["b"].status is wf.nodes["c"].status is NodeStatus.SKIPPED
    assert wf.nodes["d"].status is NodeStatus.SUCCEEDED


def put(storage: StorageBackend, path: Path, uri: str, data: bytes) -> ObjectRef:
    path.write_bytes(data)
    return storage.put_file(str(path), uri)


def setup_targets(
    r: Rig, *, preallocate: bool = False
) -> tuple[LocalControlService, LocalDirBackend, FaultInjectingStorageBackend]:
    left = LocalDirBackend(r.path / "left")
    right = FaultInjectingStorageBackend(
        LocalDirBackend(r.path / "right"), simulate_pregenerated_id=preallocate
    )
    r.code = put(left, r.path / "file", "code", b"code")
    assert put(right, r.path / "file", "code", b"code") == r.code
    other = MockComputeProvider(connect_url_factory=r.provider.connect_url_factory)
    service = LocalControlService(
        state_dir=r.path / "multi",
        targets=[
            ExecutionTarget("a", r.provider, left),
            ExecutionTarget("b", other, right),
        ],
        require_grant_for_paid=False,
    )
    for key in ("a", "b"):
        service.register_inputs(r.spec.compute_spec_sha256(), r.code, target_id=key)
    return service, left, right


def finish(service: LocalControlService, state: NodeState) -> ObjectRef:
    assert state.track_id
    track, a, lease = service.store.current(state.track_id)
    storage = service.resolve(track.target_id).storage
    path = service.store.path.parent / "file"
    prefix = f"tracks/{track.track_id}/attempts/{a.attempt_id}/"
    report = put(
        storage,
        path,
        prefix + "artifacts/result.json",
        WorkloadResult({}, ("model",)).to_json(),
    )
    model = put(storage, path, prefix + "artifacts/model", state.node_id.encode())
    assert lease.lease_id
    doc = ManifestDocument(
        track.track_id,
        a.attempt_id,
        a.generation,
        lease.lease_id,
        1,
        ManifestKind.CHECKPOINT,
        track.spec.compute_spec_sha256(),
        0,
        checkpoint_ref=model,
    )
    storage.commit_manifest(prefix, doc)
    storage.commit_manifest(
        prefix,
        replace(
            doc,
            manifest_kind=ManifestKind.TERMINAL_SUCCEEDED,
            seq=2,
            checkpoint_ref=None,
            resume_anchor=model,
            artifacts=(report, model),
            exit_code=0,
        ),
    )
    assert (
        service.reconcile_track(track.track_id).attempt_state is AttemptState.SUCCEEDED
    )
    return model


def test_diamond_relay_and_zero_copy(warm: Rig) -> None:
    service, left, right = setup_targets(warm)
    engine = WorkflowEngine(service)
    a = replace(root(warm), target_id="a")
    b = replace(
        a,
        node_id="left",
        depends_on=("root",),
        bindings=(ArtifactBinding("root", source_kind=ArtifactSource.RESUME_ANCHOR),),
    )
    c = replace(
        b,
        node_id="right",
        target_id="b",
        bindings=(ArtifactBinding("root", artifact_name="model"),),
    )
    d = replace(
        a,
        node_id="join",
        depends_on=("left", "right"),
        relay_after="left",
        bindings=(
            ArtifactBinding("right", artifact_index=1),
            ArtifactBinding(
                "left",
                InputSlot.INITIAL_WEIGHTS,
                artifact_name="model",
                dynamic_weights=True,
            ),
        ),
    )
    key = engine.submit_workflow(WorkflowSpec((d, a, b, c))).workflow_id
    wf = engine.tick_workflow(key)
    source = finish(service, wf.nodes["root"])
    reader = WorkflowEngine(service)
    download = left.get_file
    with ThreadPoolExecutor(max_workers=1) as pool:

        def read_during_bridge(ref: ObjectRef, path: str) -> None:
            assert (
                pool.submit(reader.get_workflow_state, key)
                .result(timeout=3)
                .workflow_id
                == key
            )
            download(ref, path)

        with patch.object(left, "get_file", side_effect=read_during_bridge) as reads:
            wf = engine.tick_workflow(key)
            assert reads.called
    assert wf.nodes["left"].status is wf.nodes["right"].status is NodeStatus.RUNNING
    t, _, parent = service.store.current(wf.nodes["left"].track_id or "")
    assert t.dataset_refs == (source,)
    copied = service.store.snapshot(wf.nodes["right"].track_id or "")[0].dataset_refs[0]
    assert (
        copied.sha256 == source.sha256
        and copied != source
        and right.head(copied.object_id) == copied
    )
    work = warm.path / "proxy"
    work.mkdir()
    proxy = StorageProxyCore(
        right,
        StorageProxyPolicy(
            right.capabilities().backend_name,
            "child",
            (str(work),),
            "tracks",
            ("inputs", "tracks"),
        ),
    )
    assert copied.uri.startswith("inputs/workflow/bridges/")
    proxy.download(DownloadRequest(copied, str(work / "model")))
    assert (work / "model").read_bytes() == b"root"
    weights = finish(service, wf.nodes["left"])
    data = finish(service, wf.nodes["right"])
    engine = WorkflowEngine(service)
    wf = engine.tick_workflow(key)
    joined, attempt, lease = service.store.current(wf.nodes["join"].track_id or "")
    assert (
        lease.lease_id == parent.lease_id
        and attempt.lease_epoch == parent.lease_epoch + 1
    )
    assert (
        joined.initial_weights_ref == weights
        and joined.spec.initial_weights_sha256 == weights.sha256
    )
    assert d.spec.initial_weights_sha256 is None
    assert joined.dataset_refs[0].sha256 == data.sha256
    assert left.head(joined.dataset_refs[0].object_id) == joined.dataset_refs[0]
    assert len(WorkflowJournal.from_json(engine.path.read_bytes()).bridges) == 2
    finish(service, wf.nodes["join"])
    assert engine.tick_workflow(key).status is WorkflowStatus.SUCCEEDED


@pytest.mark.parametrize("preallocate", [True, False])
def test_bridge_crash_and_receipt(rig: Rig, preallocate: bool) -> None:
    service, _, right = setup_targets(rig, preallocate=preallocate)
    engine = WorkflowEngine(service)
    a = replace(root(rig), target_id="a", policy=replace(rig.policy, max_cu=1))
    b = replace(
        a,
        node_id="b",
        target_id="b",
        depends_on=("root",),
        bindings=(ArtifactBinding("root", artifact_index=1),),
    )
    c = replace(b, node_id="c", depends_on=("root", "b"))
    key = engine.submit_workflow(WorkflowSpec((a, b, c))).workflow_id
    source = finish(service, engine.tick_workflow(key).nodes["root"])
    right.timeout_after_commit = True
    with patch.object(right, "put_file", wraps=right.put_file) as upload:
        assert engine.tick_workflow(key).nodes["b"].status is NodeStatus.PENDING
        assert upload.call_count == 1
    pending = next(
        iter(WorkflowJournal.from_json(engine.path.read_bytes()).bridges.values())
    )
    assert pending.destination is None and bool(pending.object_id) == preallocate
    right.timeout_after_commit = False
    with patch.object(
        right, "put_file", side_effect=AssertionError("duplicate upload")
    ):
        wf = WorkflowEngine(service).tick_workflow(key)
    assert wf.nodes["b"].status is NodeStatus.RUNNING
    done = next(
        iter(WorkflowJournal.from_json(engine.path.read_bytes()).bridges.values())
    )
    assert done.destination and done.destination.sha256 == source.sha256
    finish(service, wf.nodes["b"])
    with patch.object(
        right, "put_file", side_effect=AssertionError("duplicate upload")
    ):
        assert (
            WorkflowEngine(service).tick_workflow(key).nodes["c"].status
            is NodeStatus.RUNNING
        )


def test_corrupt_source_never_uploaded(rig: Rig) -> None:
    service, left, right = setup_targets(rig)
    engine = WorkflowEngine(service)
    a = replace(root(rig), target_id="a")
    b = replace(
        a,
        node_id="b",
        target_id="b",
        depends_on=("root",),
        bindings=(ArtifactBinding("root", artifact_index=1),),
    )
    key = engine.submit_workflow(WorkflowSpec((a, b))).workflow_id
    model = finish(service, engine.tick_workflow(key).nodes["root"])
    download = left.get_file

    def corrupt(ref: ObjectRef, path: str) -> None:
        download(ref, path)
        if ref == model:
            Path(path).write_bytes(b"xxxx")

    with (
        patch.object(left, "get_file", side_effect=corrupt),
        patch.object(right, "put_file") as upload,
    ):
        assert engine.tick_workflow(key).nodes["b"].status is NodeStatus.FAILED
        upload.assert_not_called()


def test_stop_queued_relay(warm: Rig) -> None:
    engine = WorkflowEngine(warm.service)
    a = root(warm)
    b = replace(a, node_id="b", depends_on=("root",), relay_after="root")
    key = engine.submit_workflow(WorkflowSpec((a, b))).workflow_id
    state = engine.tick_workflow(key).nodes["root"]
    track = warm.service.store.state(state.track_id or "")
    warm.storage.publish(track, warm.doc())
    warm.service.reconcile_track(track.track_id)
    with patch.object(warm.service, "_dispatch_relay_queue"):
        wf = engine.tick_workflow(key)
        assert (
            wf.nodes["b"].status is NodeStatus.RUNNING
            and warm.service.store.data.relay_queue
        )
    assert engine.stop_workflow(key).status is WorkflowStatus.STOPPED
    assert not warm.service.store.data.relay_queue and len(warm.starts) == 1


def test_concurrent_engines_and_advisor(rig: Rig) -> None:
    provider = MockComputeProvider(connect_url_factory=rig.provider.connect_url_factory)
    service = rig.service
    service.add_target(ExecutionTarget("cheap", provider, rig.storage))
    advisor = RightSizingAdvisor(
        service, {"cheap": TargetProfile("cheap", gpu_count=1, rate_per_hour=0.25)}
    )
    spec = WorkflowSpec((replace(root(rig), candidate_targets=("default", "cheap")),))

    def submit(engine: WorkflowEngine) -> NodeState:
        key = engine.submit_workflow(spec, idempotency_key="shared").workflow_id
        return engine.tick_workflow(key).nodes["root"]

    engines = [WorkflowEngine(service, advisor=advisor) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(submit, engines)
    assert first == second and first.target_id == "cheap"
    assert len(service.list_leases()) == len(provider.acquire_calls) == 1
    assert not rig.provider.acquire_calls


@pytest.mark.parametrize(
    "binding",
    [
        ArtifactBinding("root", artifact_name="missing"),
        ArtifactBinding("root", artifact_index=200),
        ArtifactBinding("root", InputSlot.INITIAL_WEIGHTS, artifact_index=1),
    ],
)
def test_missing_or_mismatched_binding(rig: Rig, binding: ArtifactBinding) -> None:
    engine = WorkflowEngine(rig.service)
    a = root(rig)
    spec = (
        replace(rig.spec, initial_weights_sha256="0" * 64)
        if binding.as_input is InputSlot.INITIAL_WEIGHTS
        else rig.spec
    )
    child = replace(
        a, node_id="child", depends_on=("root",), bindings=(binding,), spec=spec
    )
    key = engine.submit_workflow(WorkflowSpec((a, child))).workflow_id
    state = engine.tick_workflow(key).nodes["root"]
    track = rig.service.store.state(state.track_id or "")
    rig.storage.publish(track, rig.doc())
    rig.service.reconcile_track(track.track_id)
    assert engine.tick_workflow(key).nodes["child"].status is NodeStatus.FAILED
    assert len(rig.provider.acquire_calls) == 1


@pytest.mark.parametrize(
    "fallback,include_parent", [(False, False), (True, True), (False, True)]
)
def test_relay_candidate_order(warm: Rig, fallback: bool, include_parent: bool) -> None:
    service, _, _ = setup_targets(warm)
    engine = WorkflowEngine(service)
    a = replace(root(warm), target_id="a")
    b = replace(
        a,
        node_id="b",
        depends_on=("root",),
        relay_after="root",
        allow_cold_fallback=fallback,
        target_id="b",
        candidate_targets=("a",) if include_parent else (),
    )
    with pytest.raises(ValueError, match="strict relay requires"):
        engine.submit_workflow(
            WorkflowSpec(
                (
                    a,
                    replace(
                        b,
                        allow_cold_fallback=False,
                        policy=replace(b.policy, allow_warm_reuse=False),
                    ),
                )
            )
        )
    key = engine.submit_workflow(WorkflowSpec((a, b))).workflow_id
    finish(service, engine.tick_workflow(key).nodes["root"])
    child = engine.tick_workflow(key).nodes["b"]
    if include_parent:
        assert child.target_id == "a" and child.status is NodeStatus.RUNNING
    else:
        assert child.status is NodeStatus.FAILED
    assert len(service.list_leases()) == 1


def test_acquire_rejection_fails_over(rig: Rig) -> None:
    service, _, _ = setup_targets(rig)
    engine = WorkflowEngine(service)
    node = replace(root(rig), candidate_targets=("a", "b"))
    key = engine.submit_workflow(WorkflowSpec((node,))).workflow_id
    with patch.object(rig.provider, "acquire", side_effect=HardwareIncompatibleError()):
        state = engine.tick_workflow(key).nodes["root"]
    assert state.target_id == "b" and state.rejected_targets == ("a",)
    (lease,) = service.list_leases("a")
    assert lease.state is LeaseState.RELEASED and lease.descriptor is None


@pytest.mark.parametrize("corrupt", [False, True])
def test_conflict_after_bridge_commit(rig: Rig, corrupt: bool) -> None:
    service, left, right = setup_targets(rig, preallocate=True)
    engine = WorkflowEngine(service)
    source = put(left, rig.path / "source", "tracks/source", b"source")
    src, dst = service.resolve("a"), service.resolve("b")
    right.timeout_after_commit = True
    with pytest.raises(TimeoutError):
        engine._bridge(src, dst, source)
    right.timeout_after_commit = False
    receipt = next(
        iter(WorkflowJournal.from_json(engine.path.read_bytes()).bridges.values())
    )
    assert receipt.object_id
    ref = right.head(receipt.object_id)
    assert ref
    if corrupt:
        ref = replace(ref, sha256="0" * 64)
    with (
        patch.object(right, "head", side_effect=[None, ref, ref]),
        patch.object(right, "put_file", side_effect=StorageConflictError()),
    ):
        if corrupt:
            with pytest.raises(StorageIntegrityError):
                engine._bridge(src, dst, source)
        else:
            assert engine._bridge(src, dst, source) == ref


def test_exact_artifact_name(rig: Rig) -> None:
    prefix = "tracks/t/attempts/a/"
    top, nested, report = (
        rig.storage.add(prefix + name, b"x")
        for name in ("artifacts/model", "artifacts/sub/model", "result.json")
    )
    state = NodeState(
        "p", track_id="t", attempt_id="a", artifacts=(nested, top, report)
    )
    for name, ref in (("model", top), ("sub/model", nested), ("result.json", report)):
        assert _select(state, ArtifactBinding("p", artifact_name=name)) == ref
    with pytest.raises(StorageIntegrityError):
        _select(
            replace(state, artifacts=(nested,)),
            ArtifactBinding("p", artifact_name="model"),
        )


def test_stop_unsent_and_terminal_replay(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service)
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    with (
        patch.object(rig.service, "_launch", side_effect=RuntimeError("crash")),
        pytest.raises(RuntimeError),
    ):
        engine.tick_workflow(key)
    stopped = engine.stop_workflow(key)
    assert stopped.status is WorkflowStatus.STOPPED
    _, a, lease = rig.service.store.current(stopped.nodes["root"].track_id or "")
    assert lease.state is LeaseState.RELEASED and not lease.acquire_sent
    assert (
        a.state is AttemptState.STOPPED
        and a.detached
        and not rig.provider.acquire_calls
    )
    assert engine.stop_workflow(key) == stopped


@pytest.mark.parametrize("absent", [False, True])
def test_stop_uncertain_allocation(rig: Rig, absent: bool) -> None:
    caps = replace(
        rig.provider.capabilities(),
        allocation=AllocationCapabilities(True, True, True, True),
    )
    rig.provider = MockComputeProvider(
        caps,
        drop_next_acquire_response=True,
        connect_url_factory=rig.provider.connect_url_factory,
    )
    rig.service = rig.reload()
    engine = WorkflowEngine(rig.service)
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    engine.tick_workflow(key)
    if absent:
        rig.provider.preempt_lease(rig.provider.list()[0].lease_id)
    assert engine.stop_workflow(key).status is WorkflowStatus.STOPPED
    assert len(rig.provider.acquire_calls) == 1 and not rig.starts
    assert rig.service.list_leases()[0].state is LeaseState.RELEASED


def test_stop_retries_start_and_isolates_siblings(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service)
    a = replace(root(rig), policy=replace(rig.policy, max_cu=2))
    key = engine.submit_workflow(WorkflowSpec((a, replace(a, node_id="b")))).workflow_id
    wf = engine.tick_workflow(key)
    store = rig.service.store
    _, attempt, lease = store.current(wf.nodes["b"].track_id or "")
    store.save(
        attempt=replace(attempt, start_accepted=False, state=AttemptState.UNKNOWN),
        lease=lease.transition(LeaseState.UNKNOWN),
    )
    stop = rig.service.stop_experiment

    def flaky(track_id: str) -> TrackState:
        if track_id == wf.nodes["root"].track_id:
            raise PolicyFrozenError()
        return stop(track_id)

    with patch.object(rig.service, "stop_experiment", side_effect=flaky):
        engine.stop_workflow(key)
    assert (
        store.state(wf.nodes["b"].track_id or "").attempt_state is AttemptState.DRAINING
    )
    assert rig.stops


@pytest.mark.parametrize("stop", [True, False])
def test_resumed_track_is_fenced(rig: Rig, stop: bool) -> None:
    service = rig.service
    engine = WorkflowEngine(service)
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    node = engine.tick_workflow(key).nodes["root"]
    assert node.track_id
    track = service.store.state(node.track_id)
    doc = rig.doc()
    rig.storage.publish(track, doc)
    service.reconcile_track(node.track_id)
    resumed = service.resume_experiment(node.track_id, allow_restart_from_scratch=True)
    assert resumed.attempt_id != node.attempt_id
    with (
        patch.object(service, "poll_track") as poll,
        patch.object(service, "stop_experiment") as cancel,
    ):
        wf = engine.stop_workflow(key) if stop else engine.tick_workflow(key)
        poll.assert_not_called()
        cancel.assert_not_called()
    assert wf.status is WorkflowStatus.SUCCEEDED
    assert wf.nodes["root"].artifacts == doc.artifacts
    assert engine.stop_workflow(key) == wf


@pytest.mark.parametrize("child", [True, False])
def test_terminal_release_retry(rig: Rig, child: bool) -> None:
    service = rig.service
    service.add_target(
        ExecutionTarget("limited", rig.provider, rig.storage, max_active_leases=1)
    )
    engine = WorkflowEngine(service, advisor=RightSizingAdvisor(service))
    a = replace(
        root(rig), candidate_targets=("limited",), policy=replace(rig.policy, max_cu=2)
    )
    nodes = (a, replace(a, node_id="b", depends_on=("root",))) if child else (a,)
    key = engine.submit_workflow(WorkflowSpec(nodes)).workflow_id
    first = engine.tick_workflow(key).nodes["root"]
    track = service.store.state(first.track_id or "")
    rig.storage.publish(track, rig.doc())
    with patch.object(rig.provider, "release", side_effect=OSError()):
        service.reconcile_track(track.track_id)
        wf = engine.tick_workflow(key)
        assert wf.nodes["root"].status is NodeStatus.SUCCEEDED
        if child:
            assert wf.nodes["b"].status is NodeStatus.PENDING
        assert service.list_leases()[0].state is LeaseState.RELEASE_PENDING
    (wf,) = engine.tick_all()
    assert service.store.current(track.track_id)[2].state is LeaseState.RELEASED
    if child:
        assert wf.nodes["b"].status is NodeStatus.RUNNING
    else:
        assert not engine.tick_all()


def test_transient_advisor_and_unlocked_bootstrap(rig: Rig) -> None:
    engine = WorkflowEngine(rig.service, advisor=RightSizingAdvisor(rig.service))
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    with patch.object(
        rig.provider, "estimate_rate_per_hour", side_effect=TargetUnavailableError()
    ):
        assert engine.tick_workflow(key).status is WorkflowStatus.PENDING
    reader = WorkflowEngine(rig.service)
    with ThreadPoolExecutor(max_workers=1) as pool:

        def probe(lease_id: str, config: NodeBootstrapConfig) -> None:
            assert (
                pool.submit(reader.get_workflow_state, key)
                .result(timeout=3)
                .nodes["root"]
                .submitting
            )

        rig.provider.bootstrap_hook = probe
        assert engine.tick_workflow(key).status is WorkflowStatus.RUNNING
        assert rig.starts


def test_advisor_waits_for_reattachment(rig: Rig) -> None:
    service, _, _ = setup_targets(rig)
    node = replace(root(rig), candidate_targets=("b",))
    key = WorkflowEngine(service).submit_workflow(WorkflowSpec((node,))).workflow_id
    restarted = LocalControlService(
        state_dir=rig.path / "multi",
        targets=[service.resolve("a")],
        require_grant_for_paid=False,
    )
    engine = WorkflowEngine(restarted, advisor=RightSizingAdvisor(restarted))
    assert engine.tick_workflow(key).status is WorkflowStatus.PENDING
    restarted.add_target(service.resolve("b"))
    restarted.register_inputs(rig.spec.compute_spec_sha256(), rig.code, target_id="b")
    assert engine.tick_workflow(key).status is WorkflowStatus.RUNNING


def test_stop_cancels_occupied_before_start_intent_without_launch(rig: Rig) -> None:
    service = rig.service
    engine = WorkflowEngine(service)
    key = engine.submit_workflow(WorkflowSpec((root(rig),))).workflow_id
    with patch.object(service, "_launch", side_effect=OSError("crash before start")):
        engine.tick_workflow(key)
    node = engine.get_workflow_state(key).nodes["root"]
    assert node.track_id and node.attempt_id
    with service.store.lock:
        d = service.store.data
        attempt = d.attempts[node.attempt_id]
        lease = d.leases[attempt.request_id or ""]
        desc = rig.provider.acquire(lease.request_id, rig.spec.hardware)
        occupied = replace(
            lease,
            descriptor=desc,
            state=LeaseState.OCCUPIED,
        )
        service.store.commit(
            replace(
                d,
                leases={**d.leases, lease.request_id: occupied},
                attempts={
                    **d.attempts,
                    attempt.attempt_id: replace(
                        attempt, start_accepted=False, start_intent=None
                    ),
                },
            )
        )
    assert not rig.starts
    stopped = engine.stop_workflow(key)
    assert stopped.status is WorkflowStatus.STOPPED
    assert stopped.nodes["root"].status is NodeStatus.STOPPED
    assert not rig.starts
    assert service.store.current(node.track_id)[2].state is LeaseState.RELEASED


def test_bridge_conflict_raises_instead_of_failing_node(rig: Rig) -> None:
    from ml_orch.contracts.errors import GenerationConflictError

    service, _, _ = setup_targets(rig)
    engine = WorkflowEngine(service)
    key = engine.submit_workflow(
        WorkflowSpec((replace(root(rig), target_id="a"),))
    ).workflow_id
    with (
        patch.object(
            engine,
            "_prepare",
            side_effect=GenerationConflictError("bridge receipt changed"),
        ),
        pytest.raises(GenerationConflictError),
    ):
        engine.tick_workflow(key)
    assert engine.get_workflow_state(key).nodes["root"].status is NodeStatus.PENDING


def test_workflow_failover_and_retry_on_acquire_target_unavailable(rig: Rig) -> None:
    service, _, _ = setup_targets(rig)
    pa = service.resolve("a").provider
    engine = WorkflowEngine(service)
    # 1) Failover from unavailable "a" to healthy "b" within the same tick.
    small_pol = replace(rig.policy, max_cu=2)
    node_multi = replace(
        root(rig), target_id=None, candidate_targets=("a", "b"), policy=small_pol
    )
    wf_multi = engine.submit_workflow(WorkflowSpec((node_multi,))).workflow_id
    with patch.object(
        pa,
        "acquire",
        side_effect=TargetUnavailableError("Allocation refused (precondition failed)"),
    ):
        state = engine.tick_workflow(wf_multi)
    assert state.nodes["root"].status is NodeStatus.RUNNING
    assert state.nodes["root"].target_id == "b"
    assert "a" not in state.nodes["root"].rejected_targets
    leases_a = [l for l in service.list_leases("a")]
    assert len(leases_a) == 1 and leases_a[0].state is LeaseState.RELEASED

    # 2) Single target temporarily unavailable -> stays PENDING and succeeds on retry.
    node_single = replace(root(rig), node_id="solo", target_id="a", policy=small_pol)
    wf_single = engine.submit_workflow(WorkflowSpec((node_single,))).workflow_id
    with patch.object(
        pa,
        "acquire",
        side_effect=TargetUnavailableError("Allocation refused (precondition failed)"),
    ):
        pending = engine.tick_workflow(wf_single)
    assert pending.nodes["solo"].status is NodeStatus.PENDING
    assert pending.nodes["solo"].submitting is None
    retried = engine.tick_workflow(wf_single)
    assert retried.nodes["solo"].status is NodeStatus.RUNNING
    assert retried.nodes["solo"].target_id == "a"
