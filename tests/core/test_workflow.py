from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414
from test_relay import warm as warm  # noqa: PLC0414

from ml_orch.contracts.enums import AttemptState, ManifestKind
from ml_orch.contracts.errors import HardwareIncompatibleError, IdempotencyConflictError
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import ManifestDocument, ObjectRef, StorageBackend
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
    wf = engine.tick_workflow(key)
    assert wf.nodes["left"].status is wf.nodes["right"].status is NodeStatus.RUNNING
    t, _, parent = service.store.current(wf.nodes["left"].track_id or "")
    assert t.dataset_refs == (source,)
    copied = service.store.snapshot(wf.nodes["right"].track_id or "")[0].dataset_refs[0]
    assert (
        copied.sha256 == source.sha256
        and copied != source
        and right.head(copied.object_id) == copied
    )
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
