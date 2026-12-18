from __future__ import annotations

import errno
import hashlib
import http.client as http
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from ml_orch.contracts.compute import HardwareRequirement, NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState, IsolationMode
from ml_orch.contracts.errors import (
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    StorageRateLimitError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec
from ml_orch.contracts.storage import ObjectRef, StorageProxyPolicy
from ml_orch.core import LocalControlService
from ml_orch.core.reconciler import verify
from ml_orch.misc import read_token
from ml_orch.misc.batched_sweep import run_batched_sweep
from ml_orch.misc.lan_storage_server import LanStorageServer, _Handler
from ml_orch.node.runtime_service import RuntimeService
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.compute import MockComputeProvider
from ml_orch.providers.storage.lan_http import (
    LanHttpStorageBackend,
    lan_node_bootstrap_config,
    run_lan_node,
)

TOKEN = "test-secret-0123"


@pytest.fixture
def server(tmp_path: Path) -> Iterator[LanStorageServer]:
    store = LanStorageServer(tmp_path / "data", TOKEN)
    store.start()
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def client(server: LanStorageServer) -> LanHttpStorageBackend:
    return LanHttpStorageBackend.connect(
        server.url, TOKEN, base_backoff_s=0, max_retries=1
    )


@pytest.fixture
def source(tmp_path: Path) -> str:
    path = tmp_path / "source"
    path.write_bytes(b"payload")
    return str(path)


def test_contract(
    server: LanStorageServer,
    client: LanHttpStorageBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from contract.storage_contract import run_storage_backend_contract

    def corrupt(ref: ObjectRef) -> None:
        server.paths(ref.object_id)[0].write_bytes(b"corrupt")

    run_storage_backend_contract(lambda: client, corrupt=corrupt)


def test_stream(
    server: LanStorageServer, client: LanHttpStorageBackend, tmp_path: Path, source: str
) -> None:
    raw = os.urandom(5 * 1024**2 + 37)
    Path(source).write_bytes(raw)
    dest = tmp_path / "sub" / "dest"
    with (
        patch("os.fsync", wraps=os.fsync) as sync,
        patch("os.replace", wraps=os.replace) as replace,
    ):
        ref = client.put_file(source, "unicode/\u03bb?a=1&b=2")
        assert ref.sha256 == hashlib.sha256(raw).hexdigest()
        assert sync.call_count >= 2
        sync.reset_mock()
        client.get_file(ref, str(dest))
        assert sync.call_count == (2 if os.name == "posix" else 1)
        assert replace.call_args.args[1] == dest
    assert dest.read_bytes() == raw
    server.paths(ref.object_id)[0].write_bytes(b"x" * len(raw))
    with pytest.raises(StorageIntegrityError):
        client.get_file(ref, str(dest))
    assert dest.read_bytes() == raw and list(dest.parent.iterdir()) == [dest]
    client.delete(ref)
    client.delete(ref)


def test_dropped_ack(
    client: LanHttpStorageBackend, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = _Handler._send

    def drop(handler: _Handler, code: int, data: object = None) -> None:
        if code != 201:
            send(handler, code, data)

    monkeypatch.setattr(_Handler, "_send", drop)
    ref = client.put_file(source, "lost")
    assert client.head(ref.object_id) == ref
    with pytest.raises(StorageConflictError):
        client.put_file(source, "lost", object_id=ref.object_id)
    with pytest.raises(StorageConflictError):
        client.put_file(source, "lost", object_id=client.pregenerate_id())
    monkeypatch.setattr(client, "pregenerate_id", lambda: ref.object_id)
    with pytest.raises(StorageConflictError):
        client.put_file(source, "lost")


def test_race(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    key = client.pregenerate_id()
    gate = threading.Barrier(6)

    def race(i: int) -> bool:
        gate.wait(timeout=5)
        try:
            client.put_file(source, "race", object_id=key)
            return True
        except StorageConflictError:
            return False

    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(race, range(6))) == 1
    assert client.head(key)
    assert not list((server.root / "tmp").iterdir())


def test_pagination(
    server: LanStorageServer,
    client: LanHttpStorageBackend,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = sorted(client.put_file(source, "same").object_id for _ in range(3))
    original = client._data
    monkeypatch.setattr(
        client, "_data", lambda path: original(path.replace("limit=1000", "limit=1"))
    )
    assert [r.object_id for r in client.list("same").require_complete()] == ids
    monkeypatch.setattr(
        client,
        "_data",
        lambda path: {"items": [], "next_cursor": "loop", "incomplete": False},
    )
    with pytest.raises(StorageIntegrityError):
        client.list("same")
    with pytest.raises(OSError):
        LanStorageServer(server.root, TOKEN)
    server.close()
    server.paths(ids[0])[1].write_text("{")
    server.paths(ids[1])[0].unlink()
    with pytest.raises(ValueError):
        LanStorageServer(server.root, TOKEN, namespace_id="1" * 32)
    other = LanStorageServer(server.root, TOKEN)
    other.start()
    try:
        assert other.namespace_id == client.namespace_id
        result = LanHttpStorageBackend(other.url, TOKEN).list("same")
        assert (
            result.incomplete_search and [r.object_id for r in result.items] == ids[2:]
        )
    finally:
        other.close()


def test_auth(server: LanStorageServer, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    client = LanHttpStorageBackend.connect(server.url, TOKEN)
    assert TOKEN not in repr(client)
    assert client.namespace_id == server.namespace_id
    with pytest.raises(StorageAuthExpiredError):
        LanHttpStorageBackend.connect(server.url, "wrong")
    conn = http.HTTPConnection("127.0.0.1", server.port, timeout=2)
    conn.request("PUT", "/v1/objects/x", headers={"Content-Length": "10000"})
    with conn.getresponse() as response:
        assert response.status == 401
    conn.close()
    for invalid in ("", "   ", "a b", "bad\n", "\u00f1"):
        with pytest.raises(ValueError):
            LanHttpStorageBackend(server.url, invalid)
    with pytest.raises(ValueError):
        LanHttpStorageBackend("ftp://localhost", TOKEN)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (302, OSError),
        (403, StorageAuthExpiredError),
        (429, StorageRateLimitError),
        (408, OSError),
        (507, OSError),
    ],
)
def test_status(
    server: LanStorageServer,
    client: LanHttpStorageBackend,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    error: type[Exception],
) -> None:
    hits = []

    def reject(handler: _Handler) -> None:
        hits.append(handler.path)
        handler.send_response(status)
        handler.send_header("Location", server.url + "/redirect")
        handler.end_headers()

    monkeypatch.setattr(_Handler, "do_GET", reject)
    with pytest.raises(error):
        client.info()
    assert hits == ["/v1/info"] * (2 if status in (408, 507) else 1)


def test_validation(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    with patch.object(client, "pregenerate_id", side_effect=AssertionError):
        for uri in ("", "x/../x", "./a", "a\\b", "bad\x00", "bad\x7f", "\u03bb" * 513):
            with pytest.raises(ValueError):
                client.put_file(source, uri)
    with pytest.raises(ValueError):
        client.head("../x")
    key = "a" * 32

    def request(path: str, headers: str = "Content-Length: 0\r\n") -> int:
        with socket.create_connection(("127.0.0.1", server.port), timeout=3) as conn:
            conn.sendall(
                (
                    f"PUT /v1/objects/{path} HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\n{headers}\r\n"
                ).encode()
            )
            conn.shutdown(socket.SHUT_WR)
            with http.HTTPResponse(conn) as response:
                response.begin()
                return response.status

    assert request("X" * 32 + "?uri=x&packaging=file") == 400
    assert request(key + "?uri=%2E%2E%2Fx&packaging=file") == 400
    assert request(key + "?uri=x&packaging=exe") == 400
    path = key + "?uri=x&packaging=file"
    assert request(path, "") == 411
    assert request(path, "Transfer-Encoding: chunked\r\n") == 400
    assert request(path, "Content-Length: 99999999999\r\n") == 413
    assert request(path, "Content-Length: 5\r\n") == 400
    assert request(path, "Content-Length: -1\r\n") == 400
    assert request(path, "A: " + "x" * 33000 + "\r\nB: " + "x" * 33000 + "\r\n") == 431
    assert not list((server.root / "tmp").iterdir())


def test_short_read(
    client: LanHttpStorageBackend, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = client.put_file(source, "short")

    def truncated(handler: _Handler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", str(ref.size))
        handler.end_headers()
        handler.wfile.write(b"half")

    monkeypatch.setattr(_Handler, "do_GET", truncated)
    with pytest.raises(OSError) as caught:
        client.get_file(ref, source)
    assert isinstance(caught.value.__cause__, http.IncompleteRead)
    assert Path(source).read_bytes() == b"payload"


def test_disk_failure(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    key = client.pregenerate_id()
    with (
        patch("os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")),
        pytest.raises(OSError, match="507"),
    ):
        client.put_file(source, "disk", object_id=key)
    assert client.head(key) is None
    assert not list((server.root / "tmp").iterdir())
    blob, meta = server.paths(key)
    replace = os.replace

    def interrupt(src: Path, dst: Path) -> None:
        replace(src, dst)
        if dst == blob:
            raise OSError("interrupted after blob replacement")

    with (
        patch("os.replace", side_effect=interrupt),
        pytest.raises(OSError, match="500"),
    ):
        client.put_file(source, "disk", object_id=key)
    assert not blob.exists() and not meta.exists() and client.head(key) is None
    blob.touch()  # Simulate a hard crash that skipped exception cleanup.
    server.close()
    for suffix in ("part", "meta"):
        (server.root / "tmp" / f"{key}.crash.{suffix}").touch()
    restarted = LanStorageServer(server.root, TOKEN)
    try:
        assert not blob.exists() and not meta.exists()
        assert not list((server.root / "tmp").iterdir())
    finally:
        restarted.close()


def test_bootstrap(
    server: LanStorageServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "token"
    path.write_text(TOKEN + "\n")
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(PermissionError):
            read_token(path)
        link = tmp_path / "link"
        link.symlink_to(path)
        path.chmod(0o600)
        with pytest.raises(OSError):
            read_token(link)
    cfg = lan_node_bootstrap_config(
        base_url=server.url, token_file=path, unlink_token_file=True
    )
    assert not {"ML_ORCH_STATE_DIR", "ML_ORCH_PORT"}.intersection(cfg.env)
    assert cfg.env["ML_ORCH_STORAGE_TOKEN_FILE"] == path.as_posix()
    for key, value in cfg.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("ML_ORCH_STORAGE_TOKEN", raising=False)
    assert cfg.env["ML_ORCH_STORAGE_TOKEN_UNLINK"] == "1"
    monkeypatch.setenv("ML_ORCH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ML_ORCH_TRACK_ID", "t")
    monkeypatch.setenv("ML_ORCH_ATTEMPT_ID", "a")
    with patch.object(RuntimeService, "http_server") as serve:
        run_lan_node()
        serve.assert_called_once_with("127.0.0.1", 8080)
        assert not path.exists()
        monkeypatch.setenv("ML_ORCH_STORAGE_TOKEN", TOKEN)
        run_lan_node()
        assert "ML_ORCH_STORAGE_TOKEN" not in os.environ


def test_sweep_stop_resume(
    tmp_path: Path, server: LanStorageServer, client: LanHttpStorageBackend
) -> None:
    src_root = Path(__file__).resolve().parents[2] / "src"
    script = tmp_path / "train.py"
    script.write_text(f"""
import os,sys,time
from pathlib import Path
sys.path.insert(0, {str(src_root)!r})
from ml_orch.misc.batched_sweep import run_batched_sweep

def work(i):
    if i==1:
        assert not os.environ["JOB_RESUME_FROM"], "replayed item"
        Path(os.environ["JOB_OUT"],"started").touch()
        deadline=time.monotonic()+15
        while not Path(os.environ["JOB_STOP_FILE"]).exists():
            assert time.monotonic()<deadline
            time.sleep(.02)
    else:
        assert os.environ["JOB_RESUME_FROM"]
    return i*i

run_batched_sweep([1,2,3],work,checkpoint_interval=2)
""")
    code = client.put_file(str(script), "inputs/train.py")
    spec = ExperimentSpec(
        code.sha256,
        "ds",
        "split",
        {},
        42,
        "a" * 64,
        "fp32",
        None,
        (sys.executable, "train.py"),
        HardwareRequirement(gpu_count=0),
    )
    nodes: dict[str, RuntimeService] = {}
    urls: dict[str, str] = {}
    with ExitStack() as stack:

        def bootstrap(lease: str, config: NodeBootstrapConfig) -> None:
            env = config.env
            root = tmp_path / lease
            attempt = env["ML_ORCH_ATTEMPT_ID"]
            prefix = f"tracks/{env['ML_ORCH_TRACK_ID']}/attempts/{attempt}"
            backend = LanHttpStorageBackend.connect(
                server.url, TOKEN, namespace_id=client.namespace_id
            )
            proxy = StorageProxyCore(
                backend,
                StorageProxyPolicy(
                    "lan_http", attempt, (str(root),), prefix, ("inputs", "tracks")
                ),
            )
            node = RuntimeService(
                root,
                proxy,
                lease_id=lease,
                poll_interval_s=0.03,
                gpu_probe=lambda: (),
                isolation_mode=IsolationMode.SUBREAPER_PGID,
            )
            nodes[lease] = node
            stack.callback(node.close)
            httpd = stack.enter_context(node.http_server("127.0.0.1", 0))
            urls[lease] = f"http://127.0.0.1:{httpd.server_port}"
            thread = threading.Thread(
                target=httpd.serve_forever, args=(0.02,), daemon=True
            )
            thread.start()
            stack.callback(thread.join)
            stack.callback(httpd.shutdown)

        provider = MockComputeProvider(
            bootstrap_hook=bootstrap,
            connect_url_factory=lambda lease, port: urls[lease],
        )
        control = LocalControlService(
            provider, client, tmp_path / "control", require_grant_for_paid=False
        )
        control.register_inputs(spec.compute_spec_sha256(), code)
        first = control.submit_experiment(spec, ExperimentPolicy(10, 60, 90))
        assert first.lease_id
        node = nodes[first.lease_id]
        deadline = time.monotonic() + 15
        while not (node.work / "out" / "started").exists():
            assert time.monotonic() < deadline and node.state != AttemptState.FAILED, (
                node.wal
            )
            time.sleep(0.03)
        control.stop_experiment(first.track_id)

        def wait_terminal(runtime: RuntimeService, expected: AttemptState) -> None:
            until = time.monotonic() + 15
            while runtime.state != expected:
                assert (
                    time.monotonic() < until and runtime.state != AttemptState.FAILED
                ), runtime.wal
                time.sleep(0.03)
            assert control.reconcile_track(first.track_id).attempt_state == expected

        wait_terminal(node, AttemptState.STOPPED)
        anchor = control.get_experiment_state(first.track_id).resume_anchor
        assert anchor and anchor.uri.endswith("/sweep_step_1.json")
        resumed = control.resume_experiment(first.track_id)
        assert resumed.lease_id and resumed.lease_id != first.lease_id
        wait_terminal(nodes[resumed.lease_id], AttemptState.SUCCEEDED)
        (result,) = [
            item
            for item in client.list(f"tracks/{first.track_id}/").require_complete()
            if item.uri.endswith("/sweep_results.json")
        ]
        ref = client.head(result.object_id)
        assert ref
        dest = tmp_path / "results"
        client.get_file(ref, str(dest))
        assert json.loads(dest.read_bytes()) == {"1": 1, "2": 4, "3": 9}


def test_response_integrity(
    client: LanHttpStorageBackend, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = _Handler._send

    def tamper(handler: _Handler, code: int, data: object = None) -> None:
        if code == 201 and isinstance(data, dict):
            data["sha256"] = "0" * 64
        send(handler, code, data)

    monkeypatch.setattr(_Handler, "_send", tamper)
    with pytest.raises(StorageIntegrityError):
        client.put_file(source, "tampered")

    def malformed(handler: _Handler) -> None:
        handler.wfile.write(b"invalid status line\r\n")

    monkeypatch.setattr(_Handler, "do_GET", malformed)
    with pytest.raises(OSError) as caught:
        client.info()
    assert isinstance(caught.value.__cause__, http.BadStatusLine)


def test_ack_mismatch(
    client: LanHttpStorageBackend, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = _Handler._send

    def change_source(handler: _Handler, code: int, data: object = None) -> None:
        if code == 201:
            Path(source).write_bytes(b"changed")
        else:
            send(handler, code, data)

    monkeypatch.setattr(_Handler, "_send", change_source)
    with pytest.raises(StorageConflictError):
        client.put_file(source, "changed")


def test_missing_blob(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    ref = client.put_file(source, "missing")
    server.paths(ref.object_id)[0].unlink()
    with pytest.raises(OSError, match="500"):
        client.head(ref.object_id)
    client.delete(ref)
    assert client.head(ref.object_id) is None


@pytest.mark.parametrize("corrupt", [b"pay", b"qayload"])
def test_live_head(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str, corrupt: bytes
) -> None:
    ref = client.put_file(source, "check")
    server.paths(ref.object_id)[0].write_bytes(corrupt)
    observed = client.head(ref.object_id)
    assert observed and observed.size == len(corrupt)
    assert observed.sha256 == hashlib.sha256(corrupt).hexdigest()
    with pytest.raises(StorageIntegrityError):
        verify(client, ref, read=False)


def test_early_upload_rejection(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    Path(source).write_bytes(b"x" * (8 << 20))
    oid = "b" * 32
    bad = LanHttpStorageBackend(server.url, "wrong", base_backoff_s=0)
    with pytest.raises(StorageAuthExpiredError):
        bad.put_file(source, "large", object_id=oid)
    server.max_object_bytes = 1024
    with patch.object(client, "_request", wraps=client._request) as request:
        with pytest.raises(OSError, match="413"):
            client.put_file(source, "large", object_id=oid)
        request.assert_called_once()


def test_missing_download(client: LanHttpStorageBackend, source: str) -> None:
    ref = client.put_file(source, "gone")
    client.delete(ref)
    with patch.object(client, "_request", wraps=client._request) as request:
        with pytest.raises(FileNotFoundError):
            client.get_file(ref, source)
        request.assert_called_once()
    assert Path(source).read_bytes() == b"payload"


def test_http09(server: LanStorageServer) -> None:
    with socket.create_connection(("127.0.0.1", server.port), timeout=3) as conn:
        conn.sendall(b"GET /v1/info\r\n")
        with http.HTTPResponse(conn) as response:
            response.begin()
            assert response.status == 400


@pytest.mark.skipif(os.name != "nt", reason="Windows exclusive bind")
def test_exclusive_bind(server: LanStorageServer) -> None:
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with pytest.raises(OSError):
            other.bind(("127.0.0.1", server.port))


def test_invalid_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CKPT", "PROGRESS_FILE", "STOP_FILE", "OUT", "RESULT_FILE"):
        monkeypatch.setenv("JOB_" + name, str(tmp_path / name))
    monkeypatch.delenv("JOB_RESUME_FROM", raising=False)
    with pytest.raises(ValueError, match="item ID"):
        run_batched_sweep([True], str)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        run_batched_sweep([1], str, checkpoint_interval=True)
    for bad in (float("nan"), object()):
        with pytest.raises((ValueError, TypeError)):
            run_batched_sweep([1, 2], Mock(return_value=bad), checkpoint_interval=2)
        assert not (tmp_path / "PROGRESS_FILE").exists()
        assert not (tmp_path / "CKPT").exists()
    with pytest.raises(ValueError, match="duplicate sweep item ID: 1"):
        run_batched_sweep([1, "1"], str)
    resume = tmp_path / "resume"
    monkeypatch.setenv("JOB_RESUME_FROM", str(resume))
    resume.write_text('{"1": 2}')
    with pytest.raises(ValueError, match="duplicate sweep item ID: 1"):
        run_batched_sweep([1, "1"], str)
    for invalid in ('{"x": NaN}', '{"x": 1, "x": 2}'):
        resume.write_text(invalid)
        with pytest.raises(ValueError):
            run_batched_sweep([1], str)


def test_restore_namespace_before_cleanup(server: LanStorageServer) -> None:
    server.close()
    part = server.root / "tmp" / "pending.part"
    part.touch()
    (server.root / "meta" / ".DS_Store").touch()
    with pytest.raises(ValueError, match="namespace mismatch"):
        LanStorageServer(server.root, TOKEN, namespace_id="0" * 32)
    assert part.exists()
    restarted = LanStorageServer(server.root, TOKEN)
    try:
        assert not part.exists() and not restarted._incomplete
    finally:
        restarted.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows open files block unlink")
def test_deferred_delete(
    server: LanStorageServer, client: LanHttpStorageBackend, source: str
) -> None:
    ref = client.put_file(source, "busy")
    blob, _ = server.paths(ref.object_id)
    opened = threading.Event()
    release = threading.Event()

    def pause(handler: _Handler, code: int, data: object = None) -> None:
        if code == 200:
            opened.set()
            assert release.wait(5)
        send(handler, code, data)

    send = _Handler._send
    with patch.object(_Handler, "_send", pause), ThreadPoolExecutor(1) as pool:
        head = pool.submit(client.head, ref.object_id)
        try:
            assert opened.wait(5)
            client.delete(ref)
            assert blob in server._deferred
        finally:
            release.set()
        assert head.result() == ref
    server.close()
    assert not blob.exists() and not server._deferred


def test_sweep_rejects_float_overflow_resume_before_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resume = tmp_path / "resume.json"
    resume.write_text('{"1": 1e999}', encoding="utf-8")
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("JOB_CKPT", str(tmp_path))
    monkeypatch.setenv("JOB_PROGRESS_FILE", str(progress))
    monkeypatch.setenv("JOB_STOP_FILE", str(tmp_path / "stop"))
    monkeypatch.setenv("JOB_OUT", str(tmp_path))
    monkeypatch.setenv("JOB_RESULT_FILE", str(tmp_path / "result.json"))
    monkeypatch.setenv("JOB_RESUME_FROM", str(resume))
    called = False

    def worker(_item: int) -> int:
        nonlocal called
        called = True
        return 1

    with pytest.raises(ValueError, match="nonfinite"):
        run_batched_sweep([1, 2], worker, checkpoint_interval=2)
    assert not called and not progress.exists()


def test_close_aborts_stalled_put_for_clean_restart(server: LanStorageServer) -> None:
    oid = "a" * 32
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=5)
    try:
        req = (
            f"PUT /v1/objects/{oid}?uri=stalled&packaging=file HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{server.port}\r\n"
            f"Authorization: Bearer {TOKEN}\r\n"
            "Content-Length: 1048576\r\n\r\n"
            "partial"
        ).encode()
        sock.sendall(req)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not list(
            (server.root / "tmp").glob("*.part")
        ):
            time.sleep(0.02)
        server.close()
    finally:
        sock.close()
    restarted = LanStorageServer(server.root, TOKEN)
    try:
        assert not list((server.root / "tmp").glob("*.part"))
    finally:
        restarted.close()


def test_failed_upload_closes_tempdir_source_handle(tmp_path: Path) -> None:
    import tempfile

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def rst_peer() -> None:
        conn, _ = srv.accept()
        conn.recv(4096)
        conn.close()

    t = threading.Thread(target=rst_peer, daemon=True)
    t.start()
    try:
        client = LanHttpStorageBackend(
            f"http://127.0.0.1:{port}", TOKEN, max_retries=0, base_backoff_s=0
        )
        with tempfile.TemporaryDirectory() as td:
            blob = Path(td) / "data.bin"
            blob.write_bytes(b"x" * (2 * 1024 * 1024))
            with pytest.raises(OSError):
                client.put_file(str(blob), "x", object_id="b" * 32)
        assert not Path(td).exists()
    finally:
        srv.close()
        t.join(timeout=2)


def test_deferred_attempt_binding(server: LanStorageServer, tmp_path: Path) -> None:
    from ml_orch.contracts.runtime_api import (
        GenerationFence,
        StartJobBody,
        StartJobRequest,
    )

    cfg = lan_node_bootstrap_config(
        base_url=server.url,
        token=TOKEN,
        state_dir=tmp_path / "node",
        read_prefixes=("inputs", "tracks/{track_id}"),
    )
    env = {
        **cfg.env,
        "ML_ORCH_LEASE_EPOCH": "2",
        "ML_ORCH_HANDOFF_TOKEN": "next",
        "ML_ORCH_CACHE_DIR": str(tmp_path / "cache"),
    }
    with (
        patch.dict(os.environ, env, clear=True),
        patch.object(RuntimeService, "http_server", autospec=True) as serve,
        patch.object(RuntimeService, "_start_runner"),
    ):
        with patch.object(RuntimeService, "close", autospec=True) as close:
            run_lan_node()
            service: RuntimeService = serve.call_args.args[0]
            close.assert_called_once()
        try:
            health = service.healthz()
            assert (
                health.bound_fence is None
                and health.handoff_token == "next"
                and health.lease_epoch == 2
            )
            code = ObjectRef("lan_http", "code", "inputs/code", None, 1, "a" * 64)
            spec = ExperimentSpec(
                code.sha256, "v", "s", {}, 1, "0" * 64, "fp32", None, ("run",)
            )
            service.start_job(
                StartJobRequest(
                    "start",
                    StartJobBody(
                        GenerationFence("lease", "attempt", 1),
                        "track",
                        spec,
                        ExperimentPolicy(2, 15, 20),
                        code,
                        lease_epoch=2,
                    ),
                )
            )
            proxy = service.proxy
            assert isinstance(proxy, StorageProxyCore)
            assert proxy.policy.remote_write_prefix == "tracks/track/attempts/attempt"
            assert proxy.policy.remote_read_prefixes == ("inputs", "tracks/track")
            assert proxy.input_cache and code.sha256 in proxy.input_cache.pinned_digests
        finally:
            service.close()
