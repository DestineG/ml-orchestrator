from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from ml_orch.contracts import Message
from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import (
    AllocationCapabilities,
    GPUInfo,
    HardwareRequirement,
    LeaseDescriptor,
    LeaseInspection,
    NodeBootstrapConfig,
)
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import (
    BillingUnit,
    IsolationMode,
    ObjectPackaging,
    StorageVisibility,
    TargetState,
    TrustLevel,
)
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind as M
from ml_orch.contracts.errors import (
    BudgetExceededError,
    ErrorResponse,
    GenerationConflictError,
    HardwareIncompatibleError,
    IdempotencyConflictError,
    MlOrchError,
    PolicyFrozenError,
    PolicyRevConflictError,
    ProtocolVersionMismatchError,
    StorageIntegrityError,
    StorageRateLimitError,
    TargetUnavailableError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec, TrackState
from ml_orch.contracts.storage import (
    ListedObject,
    ListResult,
    ManifestDocument,
    ObjectRef,
    StorageBackend,
    StorageCapabilities,
)
from ml_orch.contracts.workload import WorkloadResult
from ml_orch.core import ExecutionTarget, LocalControlService
from ml_orch.core.broker import InvalidRequestError
from ml_orch.core.ledger import ControlStateStore
from ml_orch.core.reconciler import verify
from ml_orch.providers.compute import MockComputeProvider


class MemoryStorage(StorageBackend):
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.refs: dict[str, ObjectRef] = {}
        self.incomplete = False
        self.offline = False

    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(
            "memory",
            StorageVisibility.REMOTE_DURABLE,
            False,
            False,
            True,
            False,
            False,
            None,
            None,
        )

    def head(self, object_id: str) -> ObjectRef | None:
        return self.refs.get(object_id)

    def add(self, uri: str, raw: bytes) -> ObjectRef:
        key = str(len(self.refs))
        ref = ObjectRef(
            "memory", key, uri, None, len(raw), hashlib.sha256(raw).hexdigest()
        )
        self.refs[key] = ref
        self.files[key] = raw
        return ref

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        Path(local_path).write_bytes(self.files[ref.object_id])

    def list(self, prefix: str) -> ListResult:
        if self.offline:
            raise OSError("offline")
        return ListResult(
            tuple(
                ListedObject.from_dict(r.to_dict())
                for r in self.refs.values()
                if r.uri.startswith(prefix)
            ),
            self.incomplete,
        )

    def publish(self, state: TrackState, doc: ManifestDocument) -> ObjectRef:
        return self.add(
            f"tracks/{state.track_id}/attempts/{state.attempt_id}/manifest.{doc.seq}.json",
            doc.to_json(),
        )

    def pregenerate_id(self) -> str:
        raise NotImplementedError

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        raise NotImplementedError

    def delete(self, ref: ObjectRef) -> None:
        raise NotImplementedError

    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef:
        raise NotImplementedError


class Rig:
    def __init__(self, path: Path, require_grant: bool = False) -> None:
        self.require_grant = require_grant
        self.path = path
        self.provider = MockComputeProvider(balance=10)
        self.storage = MemoryStorage()
        self.code = self.storage.add("code", b"code")
        self.artifact = self.storage.add("result", b"result")
        self.spec = ExperimentSpec(
            self.code.sha256,
            "v1",
            "train",
            {"batch": 4},
            1,
            "0" * 64,
            "fp32",
            None,
            ("run",),
        )
        self.policy = ExperimentPolicy(5, 60, 100, max_cu=6)
        self.health = api.HealthzResponse(
            (GPUInfo("0", "test", 1024, True),),
            IsolationMode.PGID,
            TrustLevel.L0,
            True,
            20,
            30,
            40,
            0,
            False,
            api.PROTOCOL_VERSION,
        )
        self.starts: list[api.StartJobBody] = []
        self.stops: list[str] = []
        self.frozen = False
        self.plain_status = 0
        self.log_queries: list[dict[str, str]] = []
        self.now = 0.0
        self.outputs: dict[str, tuple[ObjectRef, ...]] = {}
        self.service = self.reload()

    def enable_lookup(self) -> None:
        caps = self.provider.capabilities()
        self.provider = MockComputeProvider(
            replace(
                caps,
                allocation=replace(caps.allocation, supports_lookup_by_request_id=True),
            ),
            balance=10,
            connect_url_factory=self.provider.connect_url_factory,
        )
        self.service = self.reload()

    def reload(self) -> LocalControlService:
        service = LocalControlService(
            self.provider,
            self.storage,
            self.path,
            require_grant_for_paid=self.require_grant,
            input_resolver=lambda spec: (self.code, (), None),
        )
        service.broker.clock = lambda: self.now
        return service

    def start(self) -> TrackState:
        return self.service.submit_experiment(self.spec, self.policy)

    def doc(self, kind: M = M.TERMINAL_SUCCEEDED) -> ManifestDocument:
        job = self.starts[-1]
        fence = job.fence
        prefix = f"tracks/{job.track_id}/attempts/{fence.attempt_id}/artifacts/"
        if kind is M.TERMINAL_SUCCEEDED and prefix not in self.outputs:
            self.outputs[prefix] = (
                self.storage.add(
                    prefix + "result.json", WorkloadResult({}, ("model",)).to_json()
                ),
                self.storage.add(prefix + "model", b"result"),
            )
        return ManifestDocument(
            job.track_id,
            fence.attempt_id,
            fence.generation,
            fence.lease_id,
            10,
            kind,
            self.spec.compute_spec_sha256(),
            0,
            checkpoint_ref=self.artifact if kind is M.CHECKPOINT else None,
            artifacts=self.outputs[prefix] if kind is M.TERMINAL_SUCCEEDED else (),
            exit_code={
                M.TERMINAL_SUCCEEDED: 0,
                M.TERMINAL_STOPPED: 75,
                M.TERMINAL_FAILED: 1,
            }.get(kind),
            error_signature="boom" if kind is M.TERMINAL_FAILED else None,
        )


@pytest.fixture
def rig(tmp_path: Path, require_grant: bool) -> Iterator[Rig]:
    r = Rig(tmp_path, require_grant)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, msg: Message, status: int = 200) -> None:
            self.send_response(status)
            self.end_headers()
            self.wfile.write(msg.to_json())

        def do_GET(self) -> None:
            assert "Content-Length" not in self.headers
            if self.path == "/healthz":
                self.respond(r.health)
                return
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            fence = r.starts[-1].fence
            if r.plain_status:
                self.send_error(r.plain_status)
                return
            if url.path == "/state":
                assert (
                    query
                    == api.StateQuery(
                        fence.lease_id, fence.attempt_id, fence.generation
                    ).to_query_params()
                )
                self.respond(
                    api.RuntimeStateResponse(
                        fence, A.RUNNING, 5, 4, 20, 0, latest_object_ref=r.artifact
                    )
                )
            else:
                assert url.path == "/logs" and query["offset"] == "7"
                r.log_queries.append(query)
                self.respond(api.LogsResponse("s", 0, 9, False, "ok"))

        def do_POST(self) -> None:
            key = self.headers["Idempotency-Key"]
            assert key
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/jobs":
                if r.plain_status:
                    self.send_error(r.plain_status)
                    return
                job = api.StartJobBody.from_json(raw)
                assert raw == job.to_json() and job.code_ref == r.code
                r.starts.append(job)
                self.respond(api.StartJobResponse(job.fence), 202)
            elif self.path == "/stop":
                stop = api.StopJobBody.from_json(raw)
                r.stops.append(key)
                self.respond(api.StopJobResponse(stop.fence))
            else:
                assert self.path == "/policy" and self.command == "PATCH"
                patch = api.UpdatePolicyBody.from_json(raw)
                if r.frozen:
                    self.respond(ErrorResponse.from_error(PolicyFrozenError()), 409)
                else:
                    self.respond(
                        api.UpdatePolicyResponse(patch.fence, patch.policy.policy_rev)
                    )

        do_PATCH = do_POST

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        r.provider.connect_url_factory = lambda lease, port: (
            f"http://127.0.0.1:{server.server_port}"
        )
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield r
        finally:
            server.shutdown()
            thread.join()


def test_five_primitives_and_replay(rig: Rig) -> None:
    s = rig.service
    state = rig.start()
    key = state.track_id
    assert s.get_experiment_state(key) == state
    assert state.attempt_state is A.PREPARING
    assert s.poll_track(key, log_offset=7).attempt_state is A.RUNNING
    assert s.broker.logs["default", state.lease_id or ""].data == "ok"
    assert s.update_policy(key, rig.policy).policy_rev == 1
    with pytest.raises(PolicyRevConflictError):
        s.update_policy(key, replace(rig.policy, policy_rev=3))
    rig.frozen = True
    with pytest.raises(PolicyFrozenError):
        s.update_policy(key, replace(rig.policy, policy_rev=2, max_cu=7))
    assert s.ledger.available == 4
    assert s.stop_experiment(key).attempt_state is A.DRAINING
    s = rig.reload()
    s.stop_experiment(key)
    assert len(rig.stops) == 2 and rig.stops[0] == rig.stops[1]
    rig.storage.publish(
        state,
        replace(
            rig.doc(M.TERMINAL_STOPPED), exit_code=None, stopped_before_launch=True
        ),
    )
    stopped = s.reconcile_track(key)
    assert stopped.attempt_state is A.STOPPED and stopped.resume_anchor is None
    assert s.stop_experiment(key) == stopped
    with pytest.raises(ValueError, match="anchor"):
        s.resume_experiment(key)
    new = s.resume_experiment(key, allow_restart_from_scratch=True)
    assert new.generation == 2 and new.attempt_id != state.attempt_id
    assert len(ControlStateStore(rig.path).data.attempts) == 2
    assert rig.starts[-1].resume_from is None


def test_verified_success_replay_and_settlement(rig: Rig) -> None:
    state = rig.start()
    s = rig.service
    key = state.track_id
    outputs = rig.doc().artifacts
    for _ in range(2):
        rig.storage.publish(state, rig.doc())
    rig.storage.files[outputs[1].object_id] = b"broken"
    assert s.reconciler.reconcile_track(key).attempt_state is A.UNKNOWN
    rig.storage.files[outputs[1].object_id] = b"result"
    done = s.reconcile_track(key)
    assert done.attempt_state is A.SUCCEEDED and done.lease_state is L.RELEASE_PENDING
    assert s.store.data.tracks[key].result == outputs
    assert s.ledger.available == 4
    assert s.reconcile_track(key).lease_state is L.RELEASED
    assert s.ledger.available == 10
    assert E.TERMINAL_COMMITTED in {e.kind for e in s.broker.events}


@pytest.mark.parametrize("different_kind", [True, False])
def test_freeze_conflicting_facts(rig: Rig, different_kind: bool) -> None:
    state = rig.start()
    rig.storage.publish(state, rig.doc())
    rig.storage.publish(
        state,
        rig.doc(M.TERMINAL_FAILED)
        if different_kind
        else replace(rig.doc(), artifacts=(rig.code,)),
    )
    s = rig.service
    assert s.reconcile_track(state.track_id).attempt_state is A.FROZEN_CONFLICT
    assert not s.store.data.tracks[state.track_id].result
    assert rig.provider.active_assignments == 0
    assert s.ledger.available == 10
    assert s.reconcile_track(state.track_id).lease_state is L.RELEASED
    assert len(rig.starts) == 1
    with pytest.raises(GenerationConflictError):
        rig.reload().resume_experiment(state.track_id, allow_restart_from_scratch=True)
    assert s.broker.events[-1].kind is E.FROZEN_CONFLICT


def test_failure_anchor_stop_preserves_older_anchor_and_fence(rig: Rig) -> None:
    state = rig.start()
    key = state.track_id
    s = rig.service
    rig.storage.publish(
        state, replace(rig.doc(M.CHECKPOINT), seq=1, checkpoint_ref=rig.code)
    )
    rig.storage.publish(state, replace(rig.doc(M.CHECKPOINT), seq=2))
    rig.storage.publish(state, rig.doc(M.TERMINAL_FAILED))
    assert s.reconcile_track(key).resume_anchor == rig.artifact
    assert s.store.current(key)[1].error_signature == "boom"
    rig.storage.files[rig.artifact.object_id] = b"changed"
    with pytest.raises(StorageIntegrityError):
        s.resume_experiment(key)
    rig.storage.files[rig.artifact.object_id] = b"result"
    new = s.resume_experiment(key)
    assert rig.starts[-1].resume_from == rig.artifact
    for doc in (
        replace(rig.doc(), generation=1),
        replace(rig.doc(), lease_id="wrong"),
        replace(rig.doc(), attempt_id="wrong"),
    ):
        rig.storage.publish(new, doc)
    assert s.reconcile_track(key) == new
    rig.storage.publish(new, rig.doc(M.TERMINAL_STOPPED))
    stopped = s.reconcile_track(key)
    assert stopped.attempt_state is A.STOPPED and stopped.resume_anchor == rig.artifact


def test_timeout_preemption_incomplete_storage_lost(rig: Rig) -> None:
    s = rig.service
    state = rig.start()
    key = state.track_id
    assert state.lease_id
    rig.storage.publish(state, rig.doc(M.CHECKPOINT))
    rig.provider.fail_connect = True
    s.broker.disconnect(state.lease_id)
    rig.now = 4
    assert s.poll_track(key) == state
    rig.now = 6
    assert s.poll_track(key).attempt_state is A.UNKNOWN
    assert rig.provider.connect_calls[-1][-1]
    assert E.HEARTBEAT_TIMEOUT in {e.kind for e in s.broker.events}
    assert s.ledger.available == 4 and rig.provider.active_assignments == 1
    with pytest.raises(GenerationConflictError):
        s.resume_experiment(key, allow_restart_from_scratch=True)
    rig.provider.fail_connect = False
    assert s.poll_track(key, log_offset=7).attempt_state is A.RUNNING
    rig.provider.mark_unhealthy(state.lease_id, "fault")
    assert s.reconciler.reconcile_track(key).attempt_state is A.UNKNOWN
    rig.provider.preempt_lease(state.lease_id)
    rig.storage.offline = True
    assert s.reconcile_track(key).attempt_state is A.UNKNOWN
    rig.storage.offline = False
    rig.storage.incomplete = True
    assert s.reconcile_track(key).attempt_state is A.UNKNOWN
    rig.storage.incomplete = False
    lost = s.reconcile_track(key)
    assert lost.attempt_state is A.LOST and lost.resume_anchor == rig.artifact
    assert len(rig.provider.acquire_calls) == 1


def test_allocation_ambiguity_restart(rig: Rig) -> None:
    rig.enable_lookup()
    p = rig.provider
    p.drop_next_acquire_response = True
    p.delayed_list_visibility = 2
    p.unattributed_leases.append(
        LeaseDescriptor("foreign", None, "test", p.capabilities().resource_ownership)
    )
    state = rig.start()
    assert state.lease_state is L.ALLOCATION_UNKNOWN
    s = rig.reload()
    assert s.ledger.available == 4 and p.list() == p.unattributed_leases
    assert s.reconcile_track(state.track_id) == state
    assert s.reconcile_track(state.track_id).lease_state is L.OCCUPIED
    assert len(p.acquire_calls) == 1 and p.active_assignments == 2


@pytest.mark.parametrize("version", [True, False])
def test_bootstrap_failure_settles(rig: Rig, version: bool) -> None:
    if version:
        rig.health = replace(rig.health, protocol_version="old")
    else:
        rig.spec = replace(
            rig.spec, hardware=replace(rig.spec.hardware, min_ram_bytes=41)
        )
    with pytest.raises(
        ProtocolVersionMismatchError if version else HardwareIncompatibleError
    ):
        rig.start()
    assert not rig.starts and rig.provider.active_assignments == 0
    assert rig.service.ledger.available == 10


def test_late_conflict_blocks_resume_after_release(rig: Rig) -> None:
    state = rig.start()
    key = state.track_id
    rig.storage.publish(state, rig.doc())
    assert rig.service.reconcile_track(key).attempt_state is A.SUCCEEDED
    assert rig.service.reconcile_track(key).lease_state is L.RELEASED
    rig.storage.publish(state, rig.doc(M.TERMINAL_FAILED))
    with pytest.raises(GenerationConflictError):
        rig.service.resume_experiment(key, allow_restart_from_scratch=True)
    assert rig.reload().get_experiment_state(key).attempt_state is A.FROZEN_CONFLICT
    assert not rig.service.store.data.tracks[key].result


def test_release_needs_absence(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    state = rig.start()
    key = state.track_id
    rig.storage.publish(state, rig.doc())
    rig.service.reconcile_track(key)
    monkeypatch.setattr(rig.provider, "release", lambda lease_id: True)
    assert rig.service.reconcile_track(key).lease_state is L.RELEASE_PENDING
    assert rig.reload().ledger.available == 4
    assert state.lease_id
    rig.provider.preempt_lease(state.lease_id)
    assert rig.service.reconcile_track(key).lease_state is L.RELEASED
    assert rig.reload().ledger.available == 10


def test_crash_between_allocation_and_receipt(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.enable_lookup()
    real = rig.provider.acquire

    def crash(request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        image = ControlStateStore(rig.path).data
        assert image.leases[request_id].initial_reservation == 6
        assert image.leases[request_id].state is L.ALLOCATING
        real(request_id, hw_req)
        raise SystemExit

    monkeypatch.setattr(rig.provider, "acquire", crash)
    with pytest.raises(SystemExit):
        rig.start()
    recovered = rig.reload()
    key = next(iter(recovered.store.data.tracks))
    assert recovered.reconcile_track(key).attempt_state is A.PREPARING
    assert recovered.ledger.available == 4
    assert rig.provider.active_assignments == 1 and len(rig.provider.acquire_calls) == 1


@pytest.mark.parametrize("idempotent", [True, False])
def test_authoritative_absence_retry_gate(rig: Rig, idempotent: bool) -> None:
    p = rig.provider
    caps = replace(
        p.capabilities(),
        allocation=AllocationCapabilities(idempotent, True, True, True),
    )
    rig.provider = MockComputeProvider(
        caps, drop_next_acquire_response=True, connect_url_factory=p.connect_url_factory
    )
    rig.service = rig.reload()
    state = rig.start()
    rig.provider.preempt_lease(rig.provider.list()[0].lease_id)
    after = rig.service.reconcile_track(state.track_id)
    if idempotent:
        assert after.lease_state is L.OCCUPIED
        assert (
            len(rig.provider.acquire_calls) == 2
            and len(set(rig.provider.acquire_calls)) == 1
        )
    else:
        assert after.lease_state is L.RELEASED and after.attempt_state is A.FAILED
        assert len(rig.provider.acquire_calls) == 1


def test_recover_pending_patch_and_stop(rig: Rig) -> None:
    state = rig.start()
    key = state.track_id
    assert state.lease_id
    rig.service.broker.disconnect(state.lease_id)
    rig.provider.fail_connect = True
    with pytest.raises(ConnectionError):
        rig.service.update_policy(key, replace(rig.policy, max_cu=8))
    recovered = rig.reload()
    assert recovered.ledger.available == 2
    rig.provider.fail_connect = False
    assert recovered.reconcile_track(key).policy_rev == 1
    recovered.broker.disconnect(state.lease_id)
    rig.provider.fail_connect = True
    with pytest.raises(ConnectionError):
        recovered.stop_experiment(key)
    rig.provider.fail_connect = False
    assert rig.reload().reconcile_track(key).attempt_state is A.DRAINING
    assert len(rig.stops) == 1


def test_scan_after_absence_and_ignore_nested_manifest(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = rig.start()
    assert state.lease_id
    rig.provider.preempt_lease(state.lease_id)
    inspect = rig.provider.inspect
    prefix = f"tracks/{state.track_id}/attempts/{state.attempt_id}/"
    rig.storage.add(
        prefix + "artifacts/manifest.metrics.json", rig.doc(M.TERMINAL_FAILED).to_json()
    )

    def publish_at_absence(key: str) -> LeaseInspection:
        rig.storage.publish(state, rig.doc())
        return inspect(key)

    monkeypatch.setattr(rig.provider, "inspect", publish_at_absence)
    assert rig.service.reconcile_track(state.track_id).attempt_state is A.SUCCEEDED


def test_recheck_lost_before_restart(rig: Rig) -> None:
    state = rig.start()
    assert state.lease_id
    rig.provider.preempt_lease(state.lease_id)
    assert rig.service.reconcile_track(state.track_id).attempt_state is A.LOST
    rig.storage.publish(state, rig.doc())
    with pytest.raises(GenerationConflictError):
        rig.service.resume_experiment(state.track_id, allow_restart_from_scratch=True)
    assert (
        rig.reload().get_experiment_state(state.track_id).attempt_state is A.SUCCEEDED
    )
    assert len(rig.starts) == 1


@pytest.mark.parametrize(
    "invalid",
    ["missing", "invalid", "declared_output_missing", "foreign", "duplicate"],
)
def test_success_requires_bound_result(rig: Rig, invalid: str) -> None:
    state = rig.start()
    doc = rig.doc()
    result, model = doc.artifacts
    artifacts: tuple[ObjectRef, ...] = {
        "missing": (model,),
        "invalid": (rig.storage.add(result.uri, b"{}"), model),
        "declared_output_missing": (result,),
        "foreign": (result, rig.storage.add("other/artifacts/model", b"result")),
        "duplicate": (result, result, model),
    }[invalid]
    rig.storage.publish(state, replace(doc, artifacts=artifacts))
    assert (
        rig.service.reconciler.reconcile_track(state.track_id).attempt_state
        is A.UNKNOWN
    )
    assert not rig.service.store.data.tracks[state.track_id].result


def test_foreign_terminal_anchor_ignored(rig: Rig) -> None:
    state = rig.start()
    rig.storage.publish(state, replace(rig.doc(M.CHECKPOINT), seq=1))
    rig.storage.publish(
        state,
        replace(
            rig.doc(M.TERMINAL_FAILED),
            resume_anchor=rig.storage.add("inputs/train.py", b"code"),
        ),
    )
    assert rig.service.reconcile_track(state.track_id).resume_anchor == rig.artifact


def test_head_verification(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    caps = replace(rig.storage.capabilities(), server_checksum_algo="sha256")
    monkeypatch.setattr(rig.storage, "capabilities", lambda: caps)
    rig.storage.files.clear()
    assert verify(rig.storage, rig.artifact) == b""
    for ref in (
        replace(rig.artifact, uri="other"),
        replace(rig.artifact, sha256="0" * 64),
        replace(rig.artifact, object_id="missing"),
    ):
        with pytest.raises(StorageIntegrityError):
            verify(rig.storage, ref)


@pytest.mark.parametrize(
    "error",
    [HardwareIncompatibleError, UnsupportedCapabilityError, BudgetExceededError],
)
def test_definite_acquire_failure(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, error: type[MlOrchError]
) -> None:
    def fail(request_id: str, hardware: HardwareRequirement) -> LeaseDescriptor:
        raise error()

    monkeypatch.setattr(rig.provider, "acquire", fail)
    with pytest.raises(error):
        rig.start()
    assert rig.reload().ledger.available == 10
    key = next(iter(rig.service.store.data.tracks))
    assert rig.service.get_experiment_state(key).attempt_state is A.FAILED
    assert rig.service.get_experiment_state(key).lease_state is L.RELEASED


@pytest.mark.parametrize("isolation", [True, False])
def test_static_preflight(rig: Rig, isolation: bool) -> None:
    if isolation:
        rig.spec = replace(
            rig.spec, hardware=HardwareRequirement(requires_cgroup_v2_isolation=True)
        )
    else:
        rig.provider = MockComputeProvider(
            replace(
                rig.provider.capabilities(),
                supports_port_forward=False,
                max_concurrent_tunnels_per_lease=0,
            )
        )
        rig.service = rig.reload()
    with pytest.raises(UnsupportedCapabilityError):
        rig.start()
    assert not rig.provider.acquire_calls and not rig.service.store.data.leases


def test_abandon_unattributed(rig: Rig) -> None:
    rig.provider.drop_next_acquire_response = True
    state = rig.start()
    assert (
        state.lease_id is None and rig.reload().reconcile_track(state.track_id) == state
    )
    failed = rig.service.abandon_allocation(state.track_id)
    assert failed.attempt_state is A.FAILED and failed.lease_state is L.RELEASED
    assert rig.reload().ledger.available == 10
    assert rig.provider.active_assignments == 1
    with pytest.raises(GenerationConflictError):
        rig.service.abandon_allocation(state.track_id)


@pytest.mark.parametrize("unit", [BillingUnit.CU, BillingUnit.USD])
def test_caps_and_deadline(rig: Rig, unit: BillingUnit) -> None:
    rig.path = rig.path / unit.value
    rig.provider = MockComputeProvider(
        replace(rig.provider.capabilities(), billing_unit=unit),
        balance=10,
        connect_url_factory=rig.provider.connect_url_factory,
    )
    rig.service = rig.reload()
    for cap in (0, 0.01):
        with pytest.raises(BudgetExceededError):
            rig.service.submit_experiment(
                rig.spec, replace(rig.policy, max_cu=cap, max_usd=cap)
            )
    assert not rig.provider.acquire_calls
    state = rig.service.submit_experiment(rig.spec, replace(rig.policy, max_usd=6))
    for cap in (6, 11):
        with pytest.raises(BudgetExceededError):
            rig.service.update_policy(
                state.track_id,
                replace(rig.policy, hard_deadline_s=7 * 3600, max_cu=cap, max_usd=cap),
            )
    assert rig.reload().ledger.available == 4


@pytest.mark.parametrize(
    "error",
    [
        PolicyRevConflictError,
        IdempotencyConflictError,
        GenerationConflictError,
        PolicyFrozenError,
    ],
)
def test_policy_rejection_rolls_back(
    rig: Rig, error: type[MlOrchError], monkeypatch: pytest.MonkeyPatch
) -> None:
    state = rig.start()
    assert state.lease_id

    def fail(request: api.UpdatePolicyRequest) -> api.UpdatePolicyResponse:
        raise error()

    monkeypatch.setattr(
        rig.service.broker.clients[state.lease_id], "update_policy", fail
    )
    rig.provider.deduct_billing(1)
    with pytest.raises(error):
        rig.service.update_policy(state.track_id, replace(rig.policy, max_cu=8))
    _, a, lease = rig.reload().store.current(state.track_id)
    assert not a.pending_policy and lease.initial_reservation == 6
    assert lease.billed_since_reserve == 0 and rig.service.ledger.available == 3


def test_refresh_replay(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    key = rig.start().track_id
    rig.provider.deduct_billing(2)
    observation = rig.provider.get_billing()
    monkeypatch.setattr(rig.provider, "get_billing", lambda: observation)
    rig.service._refresh()
    service = rig.reload()
    service._refresh()
    assert service.ledger.account_balance == 8
    assert service.ledger.available == 2
    assert service.store.current(key)[2].reserved_remaining == 6


def test_bootstrap_proxy_and_stream(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    configs: list[NodeBootstrapConfig] = []
    rig.provider.bootstrap_hook = lambda key, cfg: configs.append(cfg)
    state = rig.start()
    (config,) = configs
    assert config.command == ("python3", "-m", "ml_orch.node.runtime_service")
    assert config.env["ML_ORCH_TRACK_ID"] == state.track_id
    assert config.env["ML_ORCH_LEASE_ID"] == state.lease_id
    assert config.env["ML_ORCH_ATTEMPT_ID"] == state.attempt_id
    assert config.env["ML_ORCH_GENERATION"] == str(state.generation)
    assert config.env["ML_ORCH_GPU_IDS"] == config.env["CUDA_VISIBLE_DEVICES"] == "0"
    assert config.env["ML_ORCH_LEASE_EXPIRES_AT_S"] == str(
        rig.provider.list()[0].expires_at_s
    )
    for _ in range(2):
        rig.service.poll_track(state.track_id, log_offset=7)
    assert "stream_id" not in rig.log_queries[0]
    assert rig.log_queries[1]["stream_id"] == "s"
    assert L.OCCUPIED.value in [e.message for e in rig.service.broker.events]


@pytest.mark.parametrize("status", [400, 503])
def test_plain_http_errors(rig: Rig, status: int) -> None:
    state = rig.start()
    rig.plain_status = status
    rig.now = 6
    assert rig.service.poll_track(state.track_id).attempt_state is A.UNKNOWN
    assert len(rig.provider.connect_calls) == (1 if status == 400 else 2)
    if status == 503:
        assert not rig.provider.tunnels


@pytest.mark.parametrize(
    "error", [StorageRateLimitError, ValueError, GenerationConflictError]
)
def test_observation_errors(
    rig: Rig, error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    state = rig.start()
    assert state.lease_id

    def fail(query: api.StateQuery) -> api.RuntimeStateResponse:
        raise error()

    monkeypatch.setattr(rig.service.broker.clients[state.lease_id], "get_state", fail)
    rig.now = 6
    if error is GenerationConflictError:
        with pytest.raises(GenerationConflictError):
            rig.service.poll_track(state.track_id)
        assert (
            rig.service.get_experiment_state(state.track_id).attempt_state is A.UNKNOWN
        )
    else:
        assert rig.service.poll_track(state.track_id).attempt_state is A.UNKNOWN


def test_independent_services_cannot_over_admit(rig: Rig) -> None:
    rig.provider.balance = 5
    services = (rig.service, rig.reload())
    barrier = Barrier(2)

    def submit(service: LocalControlService) -> bool:
        barrier.wait(timeout=10)
        try:
            service.submit_experiment(rig.spec, replace(rig.policy, max_cu=5))
        except BudgetExceededError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(submit, services)) == 1
    assert len(rig.provider.acquire_calls) == 1
    assert all(service.ledger.available == 0 for service in services)
    assert len(rig.reload().store.data.tracks) == 1


def test_policy_reduction_waits_for_acceptance(rig: Rig) -> None:
    state = rig.start()
    assert state.lease_id
    rig.service.broker.disconnect(state.lease_id)
    rig.provider.fail_connect = True
    with pytest.raises(ConnectionError):
        rig.service.update_policy(state.track_id, replace(rig.policy, max_cu=3))
    service = rig.reload()
    assert service.ledger.available == 4
    rig.provider.fail_connect = False
    assert service.reconcile_track(state.track_id).policy_rev == 1
    assert service.ledger.available == 7


def test_conflict_release_retries_without_launch(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = rig.start()
    key = state.track_id
    rig.storage.publish(state, rig.doc())
    rig.storage.publish(state, rig.doc(M.TERMINAL_FAILED))
    with monkeypatch.context() as patch:
        patch.setattr(rig.provider, "release", lambda key: False)
        frozen = rig.service.reconcile_track(key)
        assert frozen.attempt_state is A.FROZEN_CONFLICT
        assert frozen.lease_state is L.RELEASE_PENDING
        assert rig.service.ledger.available == 4
        with pytest.raises(GenerationConflictError):
            rig.service._launch(key)
    recovered = rig.reload().reconcile_track(key)
    assert recovered.lease_state is L.RELEASED
    assert recovered.attempt_state is A.FROZEN_CONFLICT
    assert len(rig.starts) == 1


def extra_target(rig: Rig, key: str, *, free: bool = False) -> ExecutionTarget:
    caps = rig.provider.capabilities()
    if free:
        caps = replace(caps, billing_unit=BillingUnit.NONE)
    provider = MockComputeProvider(
        caps, balance=10, connect_url_factory=rig.provider.connect_url_factory
    )
    return ExecutionTarget(key, provider, rig.storage)


def test_shared_scope_free_and_colliding_ids(rig: Rig) -> None:
    a, b, c = (
        extra_target(rig, "a"),
        extra_target(rig, "b"),
        extra_target(rig, "c", free=True),
    )
    s = LocalControlService(
        require_grant_for_paid=False, state_dir=rig.path / "multi", targets=[a, b, c]
    )
    digest = rig.spec.compute_spec_sha256()
    for target in (a, b, c):
        s.register_inputs(digest, rig.code, target_id=target.target_id)
    with pytest.raises(ValueError):
        s.submit_experiment(rig.spec, rig.policy)
    policy = replace(rig.policy, max_cu=5)
    states = [
        s.submit_experiment(rig.spec, policy, target_id=k) for k in ("a", "b", "c")
    ]
    assert {state.lease_id for state in states} == {"lease-1"}
    assert set(s.broker.clients) == {(k, "lease-1") for k in ("a", "b", "c")}
    assert len(s.broker.last_seen) == 3
    with pytest.raises(BudgetExceededError):
        s.submit_experiment(rig.spec, policy, target_id="b")
    assert s.ledger.for_scope(a.billing_scope).available == 0
    assert s.ledger.for_scope(c.billing_scope).available == float("inf")
    assert len(s.reconcile_all()) == 3
    for state in states:
        t, attempt, lease = s.store.current(state.track_id)
        assert state.target_id == t.target_id == attempt.target_id == lease.target_id
    with pytest.raises(ValueError):
        s.add_target(replace(c, target_id="wrong", billing_scope=a.billing_scope))


def test_drain_release_remove(rig: Rig) -> None:
    s = rig.service
    state = rig.start()
    key = state.track_id
    target = s.resolve("default")
    assert s.drain_target("default").state is TargetState.DRAINING
    with pytest.raises(ValueError):
        rig.start()
    with pytest.raises(GenerationConflictError):
        s.remove_target("default")
    assert s.poll_track(key, log_offset=None).attempt_state is A.RUNNING
    assert s.stop_experiment(key).attempt_state is A.DRAINING
    rig.storage.publish(state, rig.doc(M.TERMINAL_STOPPED))
    assert s.reconcile_track(key).lease_state is L.RELEASE_PENDING
    with pytest.raises(ValueError):
        s.resume_experiment(key, allow_restart_from_scratch=True)
    with pytest.raises(GenerationConflictError):
        s.remove_target("default")
    assert s.reconcile_track(key).lease_state is L.RELEASED
    assert s.remove_target("default").state is TargetState.REMOVED
    restarted = LocalControlService(
        require_grant_for_paid=False, state_dir=rig.path, targets=[]
    )
    assert restarted.list_targets()[0].state is TargetState.REMOVED
    with pytest.raises(ValueError):
        restarted.add_target(target)


def test_missing_target_restart(rig: Rig) -> None:
    key = rig.start().track_id
    old = rig.service.store.current(key)
    b = extra_target(rig, "free", free=True)
    s = LocalControlService(
        require_grant_for_paid=False, state_dir=rig.path, targets=[b]
    )
    for op in (
        s.get_experiment_state,
        s.poll_track,
        s.stop_experiment,
        s.reconcile_track,
        s.resume_experiment,
    ):
        with pytest.raises(TargetUnavailableError):
            op(key)
    s.register_inputs(rig.spec.compute_spec_sha256(), rig.code)
    other = s.submit_experiment(rig.spec, rig.policy)
    assert s.reconcile_all() == [other]
    assert s.store.current(key) == old
    assert s.ledger.for_scope(old[2].billing_scope).available == 4
    with pytest.raises(ValueError):
        s.add_target(
            replace(rig.service.resolve("default"), storage_namespace_id="foreign")
        )
    s.add_target(rig.service.resolve("default"))
    assert s.get_experiment_state(key).target_id == "default"


def test_move_after_release(rig: Rig) -> None:
    state = rig.start()
    key = state.track_id
    s = rig.service
    destination = extra_target(rig, "next", free=True)
    s.add_target(destination)
    s.add_target(
        replace(destination, target_id="foreign", storage_namespace_id="other")
    )
    s.add_target(replace(destination, target_id="missing", storage=MemoryStorage()))
    rig.storage.publish(state, replace(rig.doc(M.CHECKPOINT), seq=1))
    rig.storage.publish(
        state, replace(rig.doc(M.TERMINAL_FAILED), resume_anchor=rig.artifact)
    )
    assert s.reconcile_track(key).resume_anchor == rig.artifact
    with pytest.raises(GenerationConflictError):
        s.resume_experiment(key, target_id="next")
    assert s.reconcile_track(key).lease_state is L.RELEASED
    before = s.store.data
    with pytest.raises(ValueError):
        s.resume_experiment(key, target_id="foreign")
    with pytest.raises(StorageIntegrityError):
        s.resume_experiment(key, target_id="missing")
    assert s.store.data == before
    moved = s.resume_experiment(key, target_id="next")
    assert moved.target_id == "next" and moved.generation == 2
    assert rig.starts[-1].resume_from == rig.artifact
    assert s.store.current(key)[2].billing_scope == destination.billing_scope


def test_unrelated_debit_does_not_unlock_unknown(rig: Rig) -> None:
    rig.provider.drop_next_acquire_response = True
    rig.policy = replace(rig.policy, max_cu=5)
    state = rig.start()
    assert state.lease_state is L.ALLOCATION_UNKNOWN
    rig.provider.deduct_billing(5)
    with pytest.raises(BudgetExceededError):
        rig.start()
    s = rig.reload()
    scope = s.store.data.billing_scopes[s.ledger.billing_scope]
    assert scope.unattributed_cu == 5 and scope.account_balance == 5
    assert s.ledger.available == 0
    assert s.store.current(state.track_id)[2].reserved_remaining == 5
    assert len(rig.provider.acquire_calls) == 1


def test_patch_lost_then_frozen(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    state = rig.start()
    assert state.lease_id
    s = rig.service

    def lost(request: api.UpdatePolicyRequest) -> api.UpdatePolicyResponse:
        rig.frozen = True
        raise TimeoutError()

    monkeypatch.setattr(s.broker.clients[state.lease_id], "update_policy", lost)
    with pytest.raises(PolicyFrozenError):
        s.update_policy(state.track_id, replace(rig.policy, max_cu=10))
    s = rig.reload()
    s.reconcile_track(state.track_id)
    _, a, l = s.store.current(state.track_id)
    assert a.pending_policy_ambiguous and a.pending_policy
    assert l.reserved_remaining == 10 and s.ledger.available == 0
    rig.storage.publish(state, rig.doc(M.TERMINAL_STOPPED))
    assert s.reconcile_track(state.track_id).lease_state is L.RELEASE_PENDING
    assert s.ledger.available == 0
    assert s.reconcile_track(state.track_id).lease_state is L.RELEASED
    assert s.ledger.available == 10


def test_startup_margin(rig: Rig) -> None:
    rig.service.add_target(replace(extra_target(rig, "paid"), startup_margin_s=3600))
    with pytest.raises(BudgetExceededError):
        rig.service.submit_experiment(
            rig.spec, replace(rig.policy, max_cu=1), target_id="paid"
        )
    assert not rig.service.store.data.leases


@pytest.mark.parametrize("status", [400, 422])
def test_deterministic_start_failure(rig: Rig, status: int) -> None:
    rig.plain_status = status
    with pytest.raises(InvalidRequestError):
        rig.start()
    assert len(rig.provider.connect_calls) == 1
    key = next(iter(rig.service.store.data.tracks))
    assert rig.service.get_experiment_state(key).attempt_state is A.FAILED
    assert rig.service.ledger.available == 10


def test_blocked_acquire_does_not_block_other_target(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = rig.service
    s.add_target(extra_target(rig, "other"))
    entered, proceed = Event(), Event()
    original = rig.provider.acquire

    def slow(request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        entered.set()
        assert proceed.wait(15)
        return original(request_id, hw_req)

    monkeypatch.setattr(rig.provider, "acquire", slow)

    def other() -> None:
        state = s.submit_experiment(
            rig.spec, replace(rig.policy, max_cu=4), target_id="other"
        )
        assert s.get_experiment_state(state.track_id) == state
        assert s.stop_experiment(state.track_id).attempt_state is A.DRAINING

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(rig.start)
        try:
            assert entered.wait(5)
            pool.submit(other).result(timeout=5)
        finally:
            proceed.set()
        assert first.result().lease_state is L.OCCUPIED


def test_legacy_default_wal_restores_unconfirmed_reservations(rig: Rig) -> None:
    state = rig.start()
    store = rig.service.store
    image = json.loads(store.path.read_bytes())
    for field in ("targets", "schema_version", "relay_queue", "relay_receipts"):
        del image[field]
    scope = next(iter(image.pop("billing_scopes").values()))
    image.update(
        billing=scope["billing"],
        last_billing_observed_at_s=scope["billing"]["observed_at_s"],
        last_account_balance=10,
        safety_buffer=1,
        unattributed_cu=0,
    )
    for records in ("tracks", "attempts", "leases"):
        for record in image[records].values():
            del record["target_id"]
    lease = next(iter(image["leases"].values()))
    del lease["billing_scope"]
    lease["billed_since_reserve"] = 2
    store.path.write_text(json.dumps(image))
    s = rig.reload()
    assert s.get_experiment_state(state.track_id) == state
    assert s.ledger.available == 3
    assert s.store.data.schema_version == 2
    assert s.store.current(state.track_id)[2].reserved_remaining == 6
    assert s.store.data.billing_scopes[s.ledger.billing_scope].unattributed_cu == 2


def test_late_poll_cannot_overwrite_other_controller_policy(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = rig.start()
    s = rig.service
    assert state.lease_id

    def race(query: api.StateQuery) -> api.RuntimeStateResponse:
        rig.reload().update_policy(state.track_id, replace(rig.policy, max_cu=8))
        return api.RuntimeStateResponse(rig.starts[-1].fence, A.RUNNING, 5, 4, 20, 0)

    monkeypatch.setattr(s.broker.clients[state.lease_id], "get_state", race)
    with pytest.raises(GenerationConflictError, match="stale"):
        s.poll_track(state.track_id, log_offset=None)
    assert s.get_experiment_state(state.track_id).policy_rev == 1
    assert s.ledger.available == 2


@pytest.mark.parametrize("revision", [0, 1])
def test_fenced_frozen_policy_confirmation(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, revision: int
) -> None:
    state = rig.start()
    s = rig.service
    assert state.lease_id
    client = s.broker.clients[state.lease_id]

    def lost(request: api.UpdatePolicyRequest) -> api.UpdatePolicyResponse:
        raise ValueError("malformed reply")

    def observe(query: api.StateQuery) -> api.RuntimeStateResponse:
        return api.RuntimeStateResponse(
            rig.starts[-1].fence, A.DRAINING, 5, 4, 20, revision
        )

    monkeypatch.setattr(client, "update_policy", lost)
    monkeypatch.setattr(client, "get_state", observe)
    with pytest.raises(ValueError, match="malformed"):
        s.update_policy(state.track_id, replace(rig.policy, max_cu=8))
    assert s.ledger.available == 2
    assert s.poll_track(state.track_id, log_offset=None).policy_rev == revision
    assert not s.store.current(state.track_id)[1].pending_policy
    assert s.ledger.available == (2 if revision else 4)


def test_normalized_result_paths(rig: Rig) -> None:
    state = rig.start()
    doc = rig.doc()
    report, model = doc.artifacts
    normalized = rig.storage.add(report.uri, WorkloadResult({}, ("./model",)).to_json())
    rig.storage.publish(state, replace(doc, artifacts=(normalized, model)))
    assert rig.service.reconcile_track(state.track_id).attempt_state is A.SUCCEEDED


def test_reject_live_target_replacement_and_identity_mismatch(tmp_path: Path) -> None:
    class AccountProvider(MockComputeProvider):
        def __init__(self, account_id: str) -> None:
            super().__init__(balance=10)
            self.account_id = account_id

    p1 = AccountProvider("acct-a")
    p2 = AccountProvider("acct-b")
    s1 = MemoryStorage()
    ctl = LocalControlService(
        state_dir=tmp_path / "ctl",
        targets=[ExecutionTarget("t1", p1, s1, billing_scope="shared:CU")],
    )
    with pytest.raises(ValueError, match="already registered"):
        ctl.add_target(ExecutionTarget("t1", p1, s1, billing_scope="shared:CU"))
    # Restart with a different account under the SAME explicit billing_scope must be rejected.
    ctl2 = LocalControlService(
        require_grant_for_paid=False, state_dir=tmp_path / "ctl", targets=[]
    )
    with pytest.raises(ValueError, match="mismatch"):
        ctl2.add_target(ExecutionTarget("t1", p2, s1, billing_scope="shared:CU"))


def test_late_acquire_superseded_releases_lease(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_acquire = rig.provider.acquire
    released: list[str] = []
    orig_release = rig.provider.release

    def track_release(lease_id: str) -> bool:
        released.append(lease_id)
        return orig_release(lease_id)

    def superseded_acquire(request_id: str, hw: HardwareRequirement) -> LeaseDescriptor:
        desc = orig_acquire(request_id, hw)
        # Simulate another writer superseding the WAL before save commits.
        with rig.service.store.lock:
            d = rig.service.store.data
            l = d.leases[request_id]
            settled = l.transition(L.RELEASE_PENDING).transition(L.RELEASED)
            rig.service.store.commit(
                replace(d, leases={**d.leases, request_id: settled})
            )
        return desc

    monkeypatch.setattr(rig.provider, "acquire", superseded_acquire)
    monkeypatch.setattr(rig.provider, "release", track_release)
    with pytest.raises(GenerationConflictError, match="stale track"):
        rig.service.submit_experiment(rig.spec, rig.policy)
    assert len(released) == 1
    assert rig.provider.active_assignments == 0


@pytest.mark.parametrize(
    ("required", "actual", "expected"),
    [
        ("T4", "Tesla T4", True),
        ("L4", "NVIDIA L4", True),
        ("A100", "NVIDIA A100-SXM4-40GB", True),
        ("a100", "NVIDIA A100-SXM4-40GB", True),
        ("RTX 4090", "NVIDIA GeForce RTX 4090", True),
        ("A10", "NVIDIA A100-SXM4-40GB", False),
        ("T4", "NVIDIA L4", False),
        (None, "Tesla T4", True),
    ],
)
def test_gpu_model_word_boundary_matching(
    required: str | None, actual: str, expected: bool
) -> None:
    assert LocalControlService._gpu_matches(required, actual) is expected


def test_acquire_target_unavailable_releases_budget_and_fails_cleanly(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.service.ledger.update_account(rig.provider.get_billing())
    before_available = rig.service.ledger.available
    monkeypatch.setattr(
        rig.provider,
        "acquire",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            TargetUnavailableError("Allocation refused (precondition failed)")
        ),
    )
    with pytest.raises(TargetUnavailableError, match="Allocation refused"):
        rig.service.submit_experiment(rig.spec, rig.policy)
    leases = rig.service.list_leases()
    assert len(leases) == 1
    assert leases[0].state is L.RELEASED and leases[0].descriptor is None
    assert rig.service.ledger.available == before_available
    attempt = next(iter(rig.service.store.data.attempts.values()))
    assert attempt.state is A.FAILED and attempt.detached


def test_reconnect_requires_bundle_header(rig):
    from ml_orch.core.broker import HttpRuntimeClient

    state = rig.start()
    url = rig.provider.connect_url_factory(state.lease_id, 0)
    client = HttpRuntimeClient(url, expected_bundle_sha256="a" * 64)
    with pytest.raises(ConnectionError, match="runtime bundle SHA-256 mismatch"):
        client.get_state(
            api.StateQuery(state.lease_id, state.attempt_id, state.generation)
        )


def test_options_error_precedes_tunnel(rig, monkeypatch):
    def unavailable(key):
        raise ValueError("missing bundle")

    monkeypatch.setattr(
        rig.provider, "runtime_client_options", unavailable, raising=False
    )
    monkeypatch.setattr(
        rig.provider, "connect", lambda *a, **kw: pytest.fail("tunnel opened")
    )
    with pytest.raises(ValueError, match="missing bundle"):
        rig.service.broker.call("lease", lambda client: client.healthz())


@pytest.mark.parametrize("legacy", [True, False])
def test_broker_forwards_lease_options(rig, monkeypatch, legacy):
    from ml_orch.core.broker import HttpRuntimeClient

    options = {"auth_token": "fixture-token", "expected_bundle_sha256": "a" * 64}
    monkeypatch.setattr(
        rig.provider, "runtime_client_options", lambda key: options, raising=False
    )
    broker = rig.service.broker
    if legacy:
        broker.client_factory = lambda url: HttpRuntimeClient(url)
    key = rig.provider.acquire("req", rig.spec.hardware).lease_id
    client = broker.call(key, lambda c: c)
    assert client.auth_token == (None if legacy else options["auth_token"])
    assert client.expected_bundle_sha256 == (
        None if legacy else options["expected_bundle_sha256"]
    )
