from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode

import pytest

from ml_orch.contracts import Message
from ml_orch.contracts.enums import AttemptState as State
from ml_orch.contracts.enums import ManifestKind
from ml_orch.contracts.runtime_api import (
    GenerationFence,
    HealthzResponse,
    LogsResponse,
    RuntimeStateResponse,
    StartJobBody,
    StartJobRequest,
    StateQuery,
    StopJobBody,
    StopJobRequest,
    SupervisorStateSnapshot,
    UpdatePolicyBody,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import (
    DownloadRequest,
    DownloadResponse,
    ManifestDocument,
    StorageProxyPolicy,
)
from ml_orch.node.runtime_service import RingLogBuffer, RuntimeService
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.storage.local_dir import (
    FaultInjectingStorageBackend,
    LocalDirBackend,
)

F = GenerationFence("lease", "a", 1)
Q = StateQuery.from_dict(F.to_dict())
PREFIX = "tracks/t/attempts/a"
SCRIPT = """
import os,sys,time,json
from pathlib import Path
env=os.environ
print('started')
print('stderr',file=sys.stderr)
Path(env["JOB_PROGRESS_FILE"]).write_text(json.dumps(dict(global_step=7,epoch=2,metrics={})))
ckpt=Path(env["JOB_CKPT"])
(ckpt/"ckpt.1.pt").write_bytes(b"abc")
while not Path(env["JOB_STOP_FILE"]).exists():
    time.sleep(.01)
sys.exit(75)
"""
SUCCESS = """
import os,time,json
from pathlib import Path
print("completed")
time.sleep(.4)
Path(os.environ['JOB_RESULT_FILE']).write_text(json.dumps(dict(metrics={},artifacts=[])))
"""


def setup_job(
    tmp: Path, script: str = SCRIPT
) -> tuple[StorageProxyCore, FaultInjectingStorageBackend, StartJobRequest]:
    backend = FaultInjectingStorageBackend(LocalDirBackend(tmp / "store"))
    src = tmp / "train.py"
    src.write_text(script)
    code = backend.put_file(str(src), "inputs/train.py")
    spec = ExperimentSpec(
        code.sha256,
        "v",
        "s",
        {},
        1,
        "0" * 64,
        "fp32",
        None,
        (sys.executable, "train.py"),
    )
    request = StartJobRequest(
        "start", StartJobBody(F, "t", spec, ExperimentPolicy(2, 15, 20), code)
    )
    proxy = StorageProxyCore(
        backend, StorageProxyPolicy("local_dir", "a", (str(tmp),), PREFIX, ("inputs",))
    )
    return proxy, backend, request


def wait(fn: Callable[[], object], timeout: float = 8) -> None:
    deadline = time.monotonic() + timeout
    while not fn():
        assert time.monotonic() < deadline
        time.sleep(0.025)


def manifests(
    backend: FaultInjectingStorageBackend, tmp: Path
) -> list[ManifestDocument]:
    docs = []
    for item in backend.list(PREFIX + "/manifest.").items:
        ref = backend.head(item.object_id)
        assert ref
        backend.get_file(ref, str(tmp / "doc"))
        docs.append(ManifestDocument.from_json((tmp / "doc").read_bytes()))
    return sorted(docs, key=lambda doc: doc.seq)


def test_http(tmp_path: Path) -> None:
    proxy, b, request = setup_job(tmp_path)
    svc = RuntimeService(tmp_path / "node", proxy, lease_expires_at_s=time.time() + 12)
    server = svc.http_server()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def http(
        method: str, path: str, status: int, body: Message | None = None, key: str = ""
    ) -> bytes:
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request(
            method,
            path,
            body.to_json() if body else None,
            {"Idempotency-Key": key} if key else {},
        )
        result = conn.getresponse()
        data = result.read()
        conn.close()
        assert result.status == status, data
        return data

    try:
        health = HealthzResponse.from_json(http("GET", "/healthz", 200))
        health.require_compatible()
        assert health.disk_free_bytes and health.ram_free_bytes
        query = urlencode(Q.to_query_params())
        http("GET", "/state?" + query, 404)
        http("POST", "/jobs", 400, request.body)
        http("POST", "/jobs", 400, request.body, "invalid token")
        receipt = http("POST", "/jobs", 202, request.body, "start")
        hard = svc.wal["hard_deadline_mono_s"]
        assert receipt == http("POST", "/jobs", 202, request.body, "start")
        http("POST", "/jobs", 409, request.body, "other")
        http("POST", "/jobs", 409, replace(request.body, track_id="x"), "start")
        http("GET", "/state?" + query.replace("generation=1", "generation=2"), 409)
        patch = UpdatePolicyBody(F, 0, ExperimentPolicy(3, 16, 21, 1))
        response = http("PATCH", "/policy", 200, patch, "p")
        assert http("PATCH", "/policy", 200, patch, "p") == response
        assert hard == svc.wal["hard_deadline_mono_s"]
        http("PATCH", "/policy", 409, patch, "p2")
        wait(lambda: svc.get_state(Q).latest_object_ref)
        raw = http("GET", "/state?" + query, 200)
        state = RuntimeStateResponse.from_json(raw)
        assert (
            len(raw) < 2048
            and state.policy_rev == 1
            and state.telemetry.global_step == 7
        )
        log = LogsResponse.from_json(
            http("GET", "/logs?" + query + "&offset=0&limit=65536", 200)
        )
        assert "started" in log.data and "stderr" in log.data
        http("POST", "/stop", 409, StopJobBody(replace(F, generation=2), 1), "s")
        stop = StopJobBody(F, 3)
        http("POST", "/stop", 200, stop, "s")
        kill = svc.wal["kill_deadline_mono_s"]
        http("POST", "/stop", 409, replace(stop, drain_timeout_s=8), "s")
        http("POST", "/stop", 200, replace(stop, drain_timeout_s=9), "s2")
        assert svc.wal["kill_deadline_mono_s"] == kill
        http("PATCH", "/policy", 409, patch, "p")
        wait(lambda: svc.state == State.STOPPED)
        assert json.loads(http("POST", "/stop", 200, stop, "s"))["state"] == "STOPPED"
        assert svc.get_state(Q).exit_code == 75
        docs = manifests(b, tmp_path)
        assert [d.manifest_kind for d in docs] == [
            ManifestKind.CHECKPOINT,
            ManifestKind.TERMINAL_STOPPED,
        ]
        assert docs[0].checkpoint_ref == docs[1].resume_anchor
    finally:
        server.shutdown()
        server.server_close()
        svc.close()


@pytest.mark.parametrize("wait_exit", [True, False])
def test_recover(tmp_path: Path, wait_exit: bool) -> None:
    proxy, b, req = setup_job(tmp_path, SUCCESS)
    root = tmp_path / "node"
    svc = RuntimeService(root, proxy, poll_interval_s=0.02)
    receipt = svc.start_job(req)
    wait(lambda: svc.state == State.RUNNING)
    pid = svc.wal["pid"]
    svc.close()
    if wait_exit:
        wait(
            lambda: (
                SupervisorStateSnapshot.from_json(svc.snapshot.read_bytes()).state
                == State.SUCCEEDED
            )
        )
    recovered = RuntimeService(root, proxy)
    try:
        assert recovered.start_job(req) == receipt
        wait(lambda: recovered.state == State.SUCCEEDED)
        assert recovered.wal["pid"] == pid
        assert "completed" in recovered.logs.read(0, 100).data
        (doc,) = manifests(b, tmp_path)
        assert doc.manifest_kind == ManifestKind.TERMINAL_SUCCEEDED and doc.artifacts
    finally:
        recovered.close()


def test_missing_evidence(tmp_path: Path) -> None:
    proxy, b, req = setup_job(tmp_path, SUCCESS)
    svc = RuntimeService(tmp_path / "node", proxy, poll_interval_s=0.02)
    svc.start_job(req)
    wait(lambda: svc.state == State.RUNNING)
    assert svc._proc
    svc._proc.kill()
    wait(lambda: svc.state == State.UNKNOWN)
    svc.close()
    assert not manifests(b, tmp_path)


@pytest.mark.parametrize("expired", [True, False])
def test_storage_drain(tmp_path: Path, expired: bool) -> None:
    proxy, b, req = setup_job(tmp_path)
    svc = RuntimeService(
        tmp_path / "node", proxy, storage_failure_tolerance_s=0.12, poll_interval_s=0.03
    )
    svc.start_job(req)
    wait(lambda: svc.get_state(Q).latest_object_ref)
    b.auth_expired = expired
    b.fail_next_uploads_rate_limit = 0 if expired else 100
    (svc.work / "ckpt" / "ckpt.2.pt").write_bytes(b"more")
    wait(lambda: svc.state == State.DRAINING)
    assert svc.wal["stop_reason"] == "storage_drain"
    b.auth_expired = False
    b.fail_next_uploads_rate_limit = 0
    wait(lambda: svc.state == State.STOPPED)
    svc.close()
    assert manifests(b, tmp_path)[-1].stop_reason == "storage_drain"


def test_early_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proxy, b, req = setup_job(tmp_path)
    begin = threading.Event()
    resume = threading.Event()
    original = proxy.download

    def paused(request: DownloadRequest) -> DownloadResponse:
        begin.set()
        assert resume.wait(5)
        return original(request)

    monkeypatch.setattr(proxy, "download", paused)
    svc = RuntimeService(tmp_path / "node", proxy)
    svc.start_job(req)
    assert begin.wait(5)
    svc.stop_job(StopJobRequest("s", StopJobBody(F, 0)))
    resume.set()
    wait(lambda: svc.state == State.STOPPED)
    assert svc.get_state(Q).stopped_before_launch and "pid" not in svc.wal
    assert manifests(b, tmp_path)[0].stopped_before_launch
    svc.close()


def test_ring() -> None:
    ring = RingLogBuffer(70000)
    ring.append(b"a" * 20000 + b"\x00" * 65000)
    page = ring.read(0, 65536)
    assert page.truncated and page.earliest_offset == 15000
    assert page.next_offset == 15000 + len(page.data)
    assert len(page.to_json()) <= 65536
    ring.append(b"\xff" * 10)
    assert ring.read(85000, 7).next_offset == 85007
    assert ring.read(85000, 7, "old").truncated


def test_inputs_and_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_FROM_PARENT", "sensitive")
    proxy, backend, request = setup_job(
        tmp_path,
        """
from pathlib import Path
import os,json
assert 'SECRET_FROM_PARENT' not in os.environ
assert (Path(os.environ['JOB_DATASETS'])/'0').read_bytes()==b'input'
assert Path(os.environ['JOB_INITIAL_WEIGHTS']).read_bytes()==b'input'
assert Path(os.environ['JOB_RESUME_FROM']).read_bytes()==b'input'
(Path(os.environ['JOB_OUT'])/'model').write_bytes(b'model')
Path(os.environ['JOB_RESULT_FILE']).write_text(json.dumps(dict(metrics={},artifacts=['model'])))
""",
    )
    path = tmp_path / "input"
    path.write_bytes(b"input")
    ref = backend.put_file(str(path), "inputs/data")
    body = replace(
        request.body,
        spec=replace(request.body.spec, initial_weights_sha256=ref.sha256),
        initial_weights_ref=ref,
        resume_from=ref,
        dataset_refs=(ref,),
    )
    svc = RuntimeService(tmp_path / "node", proxy)
    svc.start_job(replace(request, body=body))
    wait(lambda: svc.state == State.SUCCEEDED)
    svc.close()
    (doc,) = manifests(backend, tmp_path)
    assert doc.resume_anchor == ref and len(doc.artifacts) == 2


@pytest.mark.parametrize(
    "script,exit_code", [("pass", 0), ("raise SystemExit(78)", 78)]
)
def test_failure(tmp_path: Path, script: str, exit_code: int) -> None:
    proxy, b, req = setup_job(tmp_path, script)
    svc = RuntimeService(tmp_path / "node", proxy)
    svc.start_job(req)
    wait(lambda: svc.state == State.FAILED)
    assert svc.get_state(Q).exit_code == exit_code
    (doc,) = manifests(b, tmp_path)
    assert doc.error_signature and doc.manifest_kind == ManifestKind.TERMINAL_FAILED
    svc.close()


@pytest.mark.parametrize("phase", ["PREPARING", "STARTING", "RUNNING"])
def test_hard_crash(tmp_path: Path, phase: str) -> None:
    proxy, backend, request = setup_job(tmp_path)
    (tmp_path / "request").write_bytes(request.to_json())
    root = tmp_path / "node"
    program = """
import sys, time
from pathlib import Path
from ml_orch.contracts.runtime_api import StartJobRequest
from ml_orch.contracts.storage import StorageProxyPolicy
from ml_orch.node.runtime_service import RuntimeService
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.storage.local_dir import LocalDirBackend
tmp, phase = Path(sys.argv[1]), sys.argv[2]
policy = StorageProxyPolicy("local_dir", "a", (str(tmp),), "tracks/t/attempts/a", ("inputs",))
proxy = StorageProxyCore(LocalDirBackend(tmp/"store"), policy)
svc = RuntimeService(tmp/"node", proxy)
if phase == "PREPARING":
    proxy.download = lambda request: time.sleep(30)
if phase == "STARTING":
    svc._alive = lambda: time.sleep(30)
svc.start_job(StartJobRequest.from_json((tmp/"request").read_bytes()))
while svc.state.value != phase:
    time.sleep(.01)
(tmp/"ready").touch()
time.sleep(30)
"""
    with subprocess.Popen(
        [sys.executable, "-c", program, str(tmp_path), phase]
    ) as process:
        try:
            wait((tmp_path / "ready").exists)
        finally:
            process.kill()
    wal = json.loads((root / "runtime_wal.json").read_bytes())
    assert wal["state"] == phase
    recovered = RuntimeService(root, proxy)
    try:
        wait(lambda: recovered.get_state(Q).latest_object_ref)
        if phase != "PREPARING":
            assert recovered.wal["pid"] == wal["pid"]
        assert recovered.start_job(request).state == State.PREPARING
        recovered.stop_job(StopJobRequest("stop", StopJobBody(F, 3)))
        wait(lambda: recovered.state == State.STOPPED)
        assert recovered.get_state(Q).exit_code == 75
        assert recovered.logs.read(0, 4096).data.count("started") == 1
        assert (
            manifests(backend, tmp_path)[-1].manifest_kind
            == ManifestKind.TERMINAL_STOPPED
        )
    finally:
        recovered.close()
