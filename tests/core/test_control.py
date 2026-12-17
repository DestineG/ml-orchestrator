from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from ml_orch.contracts import Message
from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import (
    AllocationCapabilities,
    GPUInfo,
    HardwareRequirement,
    LeaseDescriptor,
)
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.enums import (
    IsolationMode,
    ObjectPackaging,
    StorageVisibility,
    TrustLevel,
)
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ManifestKind as M
from ml_orch.contracts.errors import (
    ErrorResponse,
    GenerationConflictError,
    HardwareIncompatibleError,
    PolicyFrozenError,
    PolicyRevConflictError,
    ProtocolVersionMismatchError,
    StorageIntegrityError,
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
from ml_orch.core import LocalControlService
from ml_orch.core.ledger import ControlStateStore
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
    def __init__(self, path: Path) -> None:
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
        self.now = 0.0
        self.service = self.reload()

    def reload(self) -> LocalControlService:
        service = LocalControlService(
            self.provider,
            self.storage,
            self.path,
            input_resolver=lambda spec: (self.code, (), None),
        )
        service.broker.clock = lambda: self.now
        return service

    def start(self) -> TrackState:
        return self.service.submit_experiment(self.spec, self.policy)

    def doc(self, kind: M = M.TERMINAL_SUCCEEDED) -> ManifestDocument:
        job = self.starts[-1]
        fence = job.fence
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
            artifacts=(self.artifact,) if kind is M.TERMINAL_SUCCEEDED else (),
            exit_code={
                M.TERMINAL_SUCCEEDED: 0,
                M.TERMINAL_STOPPED: 75,
                M.TERMINAL_FAILED: 1,
            }.get(kind),
            error_signature="boom" if kind is M.TERMINAL_FAILED else None,
        )


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Rig]:
    r = Rig(tmp_path)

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
                self.respond(api.LogsResponse("s", 0, 9, False, "ok"))

        def do_POST(self) -> None:
            key = self.headers["Idempotency-Key"]
            assert key
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/jobs":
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
    assert s.broker.logs[state.lease_id or ""].data == "ok"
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
    for _ in range(2):
        rig.storage.publish(state, rig.doc())
    rig.storage.files[rig.artifact.object_id] = b"broken"
    assert s.reconciler.reconcile_track(key).attempt_state is A.UNKNOWN
    rig.storage.files[rig.artifact.object_id] = b"result"
    done = s.reconcile_track(key)
    assert done.attempt_state is A.SUCCEEDED and done.lease_state is L.RELEASE_PENDING
    assert s.store.data.tracks[key].result == (rig.artifact,)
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
