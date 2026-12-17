"""Drive v3 wire tests. No credentials or external services required."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from ml_orch.contracts.enums import StorageVisibility
from ml_orch.contracts.errors import (
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    StorageRateLimitError,
)
from ml_orch.contracts.storage import ObjectRef, StorageCapabilities
from ml_orch.providers.storage.gdrive import GoogleDriveBackend, GoogleDriveCredentials

BLOCK = 262144


class Drive:
    def __init__(self) -> None:
        self.files: dict[str, dict[str, Any]] = {}
        self.media: dict[str, bytes] = {}
        self.pending: dict[str, dict[str, Any]] = {}
        self.ranges: list[str | None] = []
        self.pages: list[int] = []
        self.failures: list[tuple[int, str]] = []
        self.batches = self.refreshes = self.starts = 0
        self.incomplete = False
        self.partial = False
        self.requests: list[str] = []
        self.truncate = ""
        self.remaining = 0
        self.chunk_failure = 0
        self.repeat_token = False
        self.token = "valid"
        self.bad_range = False
        self.token_error = 0
        self.bad_field = ""
        self.url = ""
        self.credentials = GoogleDriveCredentials(
            "client", "secret", "refresh", "valid", time.time() + 3600
        )

    def backend(self, **options: Any) -> GoogleDriveBackend:
        return GoogleDriveBackend(
            self.credentials,
            "folder",
            api_base=self.url + "/drive/v3",
            upload_base=self.url + "/upload/drive/v3",
            chunk_size=BLOCK,
            max_retries=2,
            base_backoff_s=0,
            **options,
        )


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch) -> Iterator[Drive]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    d = Drive()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def reply(self, status: int, obj: object = b"", **headers: str) -> None:
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            if d.remaining and self.path.startswith(d.truncate) and body:
                d.remaining -= 1
                body = body[: len(body) // 2]
            self.end_headers()
            self.wfile.write(body)

        def handle_request(self) -> None:
            d.requests.append(self.command + " " + self.path)
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            path = url.path
            key = path.rsplit("/", 1)[1]
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if path == "/token":
                assert self.command == "POST"
                assert "Authorization" not in self.headers
                assert parse_qs(data.decode()) == {
                    "client_id": ["client"],
                    "client_secret": ["secret"],
                    "refresh_token": ["refresh"],
                    "grant_type": ["refresh_token"],
                }
                d.refreshes += 1
                if d.token_error:
                    self.reply(
                        d.token_error,
                        {"error": "invalid_grant", "error_description": "secret"},
                    )
                else:
                    self.reply(200, {"access_token": d.token, "expires_in": 3600})
            elif self.headers.get("Authorization") != "Bearer valid":
                self.reply(401)
            elif d.failures:
                status, reason = d.failures.pop(0)
                self.reply(status, {"error": {"errors": [{"reason": reason}]}})
            elif path == "/drive/v3/files/generateIds":
                assert params == {"count": ["10"], "space": ["drive"]}
                d.batches += 1
                self.reply(200, {"ids": [f"id-{d.batches}-{n}" for n in range(10)]})
            elif path == "/upload/drive/v3/files":
                assert self.command == "POST"
                assert params == {
                    "uploadType": ["resumable"],
                    "fields": [
                        "id,name,description,size,sha256Checksum,parents,appProperties"
                    ],
                }
                item = json.loads(data)
                assert item["parents"] == ["folder"]
                assert item["name"] == item["description"].split("/")[-1]
                for prop_k, prop_v in item.get("appProperties", {}).items():
                    if len((prop_k + prop_v).encode("utf-8")) > 124:
                        self.reply(403, {"error": {"message": "appProperty too large"}})
                        return
                d.starts += 1
                key = item.setdefault("id", f"auto-{d.starts}")
                if key in d.files:
                    self.reply(409)
                    return
                d.pending[key] = item
                d.media[key] = b""
                self.reply(200, Location=d.url + "/session/" + key)
            elif path.startswith("/session/"):
                assert self.command == "PUT"
                cr = self.headers.get("Content-Range")
                d.ranges.append(cr)
                if cr and cr.startswith("bytes */"):
                    assert self.headers["Content-Length"] == "0" and not data
                    if key in d.files:
                        self.reply(201, d.files[key])
                    elif d.media[key]:
                        self.reply(308, Range=f"bytes=0-{len(d.media[key]) - 1}")
                    else:
                        self.reply(308)
                    return
                if d.chunk_failure:
                    status, d.chunk_failure = d.chunk_failure, 0
                    if status == -1:
                        # The connection drops after the first 1234 bytes reach Drive.
                        d.media[key] += data[:1234]
                        self.close_connection = True
                    else:
                        self.reply(
                            status,
                            {"error": {"errors": [{"reason": "rateLimitExceeded"}]}},
                        )
                    return
                if data:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr or "")
                    assert match and int(match[1]) == len(d.media[key])
                    assert int(match[2]) + 1 == len(d.media[key]) + len(data)
                    size = int(match[3])
                    if int(match[2]) + 1 < size:
                        assert len(data) % BLOCK == 0
                    if d.partial:
                        data = data[:1234]
                        d.partial = False
                    d.media[key] += data
                    if len(d.media[key]) < size:
                        end = size if d.bad_range else len(d.media[key]) - 1
                        self.reply(308, Range=f"bytes=0-{end}")
                        return
                else:
                    assert self.headers["Content-Length"] == "0"
                item = d.pending.pop(key)
                item.update(
                    size=str(len(d.media[key])),
                    sha256Checksum=hashlib.sha256(d.media[key]).hexdigest(),
                )
                if d.bad_field:
                    item[d.bad_field] = "0" * 64
                d.files[key] = item
                self.reply(200, item)
            elif path == "/drive/v3/files":
                assert params["pageSize"] == ["1000"]
                assert params["q"] == ["'folder' in parents and trashed = false"]
                assert params["fields"] == [
                    "nextPageToken,incompleteSearch,files(id,name,description,size,sha256Checksum,appProperties)"
                ]
                index = int(params.get("pageToken", ["0"])[0])
                d.pages.append(index)
                files = list(d.files.values())
                page: dict[str, object] = {
                    "files": files[index : index + 2],
                    "incompleteSearch": d.incomplete and index == 0,
                }
                if index + 2 < len(files):
                    page["nextPageToken"] = str(index + 2)
                if d.repeat_token:
                    page["nextPageToken"] = "2"
                self.reply(200, page)
            elif not path.startswith("/drive/v3/files/") or key not in d.files:
                self.reply(404)
            elif self.command == "DELETE":
                del d.files[key]
                self.reply(204)
            elif params.get("alt") == ["media"]:
                self.reply(200, d.media[key])
            else:
                assert params["fields"] == [
                    "id,name,description,size,sha256Checksum,trashed,parents,appProperties"
                ]
                self.reply(200, d.files[key])

        do_GET = do_POST = do_PUT = do_DELETE = handle_request

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        d.url = f"http://127.0.0.1:{server.server_port}"
        d.credentials.token_uri = d.url + "/token"
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield d
        finally:
            server.shutdown()
            thread.join()


def test_storage_contract(drive: Drive, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from contract.storage_contract import run_storage_backend_contract

    def corrupt(ref: ObjectRef) -> None:
        drive.media[ref.object_id] = b"x" * ref.size

    run_storage_backend_contract(drive.backend, corrupt=corrupt)
    assert not drive.files


def test_capabilities(drive: Drive) -> None:
    store = drive.backend()
    assert store.namespace_id == "folder"
    assert store.capabilities() == StorageCapabilities(
        "gdrive",
        StorageVisibility.REMOTE_DURABLE,
        False,
        False,
        True,
        True,
        True,
        "sha256",
        750.0,
    )
    for size in (0, -BLOCK, BLOCK + 1):
        with pytest.raises(ValueError):
            GoogleDriveBackend(drive.credentials, "folder", chunk_size=size)


@pytest.mark.parametrize("partial", [False, True])
def test_chunks(drive: Drive, tmp_path: Path, partial: bool) -> None:
    store = drive.backend()
    drive.partial = partial
    path = tmp_path / "data"
    data = bytes(range(256)) * 3000
    path.write_bytes(data)
    ref = store.put_file(str(path), "track://x/ckpt")
    assert drive.media[ref.object_id] == data
    assert len(drive.ranges) == (4 if partial else 3)
    assert drive.ranges[0] == "bytes 0-262143/768000"
    assert drive.ranges[1] == (
        "bytes 1234-263377/768000" if partial else "bytes 262144-524287/768000"
    )
    assert ref.sha256 == hashlib.sha256(data).hexdigest()
    drive.bad_range = True
    with pytest.raises(StorageIntegrityError):
        store.put_file(str(path), "bad")


def test_empty_duplicate_pages_and_scope(drive: Drive, tmp_path: Path) -> None:
    store = drive.backend()
    path = tmp_path / "empty"
    path.touch()
    refs = [store.put_file(str(path), uri) for uri in ("abc", "a", "b", "abc", "ab/d")]
    assert len({ref.object_id for ref in refs}) == 5
    assert refs[0].sha256 == hashlib.sha256(b"").hexdigest()
    assert drive.ranges == [None] * 5
    drive.incomplete = True
    result = store.list("ab")
    assert drive.pages == [0, 2, 4] and result.incomplete_search
    assert [item.object_id for item in result.items] == [
        refs[i].object_id for i in (0, 3, 4)
    ]
    key = refs[0].object_id
    drive.files[key]["trashed"] = True
    assert store.head(key) is None
    drive.files[key].update(trashed=False, parents=["other"])
    assert store.head(key) is None
    store.delete(refs[1])
    store.delete(refs[1])
    assert store.head(refs[1].object_id) is None


def test_id_cache_and_conflict(drive: Drive, tmp_path: Path) -> None:
    store = drive.backend()
    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(lambda _: store.pregenerate_id(), range(18)))
    assert len(set(ids)) == 18 and drive.batches == 2
    path = tmp_path / "data"
    path.write_bytes(b"test")
    store.put_file(str(path), "foo", object_id=ids[0])
    with pytest.raises(StorageConflictError):
        store.put_file(str(path), "foo", object_id=ids[0])
    assert drive.starts == 2


@pytest.mark.parametrize("field", ["size", "sha256Checksum"])
def test_integrity(drive: Drive, tmp_path: Path, field: str) -> None:
    store = drive.backend()
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    drive.bad_field = field
    with pytest.raises(StorageIntegrityError):
        store.put_file(str(path), "bad")
    drive.bad_field = ""
    ref = store.put_file(str(path), "ok")
    drive.media[ref.object_id] = b"123"
    with pytest.raises(StorageIntegrityError):
        store.get_file(ref, str(path))
    assert path.read_bytes() == b"abc" and list(tmp_path.iterdir()) == [path]


def test_refresh(drive: Drive) -> None:
    store = drive.backend()
    drive.credentials.expires_at_s = time.time() + 90
    with ThreadPoolExecutor(4) as pool:
        assert all(x is None for x in pool.map(store.head, ["missing"] * 8))
    assert drive.refreshes == 1
    drive.credentials.access_token = "revoked"
    assert store.head("missing") is None
    assert drive.refreshes == 2
    drive.failures = [(401, "")] * 2
    with pytest.raises(StorageAuthExpiredError):
        store.list("")
    assert drive.refreshes == 3


@pytest.mark.parametrize("status", [400, 401, 403])
def test_invalid_grant(drive: Drive, status: int) -> None:
    drive.token_error = status
    drive.credentials.access_token = ""
    with pytest.raises(StorageAuthExpiredError) as exc:
        drive.backend().pregenerate_id()
    assert "secret" not in str(exc.value)
    drive.credentials.refresh_token = ""
    with pytest.raises(StorageAuthExpiredError):
        drive.backend().list("")
    assert drive.refreshes == 1


@pytest.mark.parametrize(
    ("status", "reason"),
    [(429, ""), (403, "rateLimitExceeded"), (403, "userRateLimitExceeded")],
)
def test_retries(drive: Drive, status: int, reason: str) -> None:
    store = drive.backend()
    drive.failures = [(status, reason), (503, "")]
    assert store.list("").items == ()
    drive.failures = [(status, reason)] * 4
    with pytest.raises(StorageRateLimitError):
        store.list("")
    assert len(drive.failures) == 1
    drive.failures = [(403, "forbidden")] * 2
    with pytest.raises(OSError, match="403"):
        store.list("")
    assert len(drive.failures) == 1


def test_config(tmp_path: Path) -> None:
    path = tmp_path / "rclone.conf"
    path.write_text(
        "[gdrive]\nclient_id = app\nclient_secret = private%123\n"
        'token = {"access_token":"access","refresh_token":"refresh","expiry":"2025-01-01T08:00:00.123456789+08:00"}\n'
    )
    creds = GoogleDriveCredentials.from_rclone_conf(path)
    assert creds == GoogleDriveCredentials(
        "app", "private%123", "refresh", "access", 1735689600.123456
    )
    assert "private" not in repr(creds)
    path.write_text("[gdrive]\nsecret_line\n")
    with pytest.raises(ValueError) as exc:
        GoogleDriveCredentials.from_rclone_conf(path)
    assert "secret_line" not in str(exc.value)


def test_quota(drive: Drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[float, float]] = []
    store = drive.backend(
        quota_warning_threshold=5 / 750e9,
        on_quota_warning=lambda used, limit: calls.append((used, limit)),
    )
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    store.put_file(str(path), "abc")
    assert not calls and store.daily_upload_bytes == 3
    now += 10
    store.put_file(str(path), "def")
    assert calls == [(6e-9, 750.0)] and store.daily_upload_bytes == 6
    now += 86390
    assert store.daily_upload_bytes == 3
    now += 10
    assert store.daily_upload_bytes == 0


def test_proxy(drive: Drive, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("no_proxy", "unrelated.invalid")
    store = GoogleDriveBackend(
        drive.credentials,
        "folder",
        api_base="http://127.0.0.1:1/drive/v3",
        proxy_url=drive.url,
    )
    assert store.pregenerate_id() == "id-1-0"
    assert drive.batches == 1


def test_long_uri_avoids_app_properties_limit(drive: Drive, tmp_path: Path) -> None:
    store = drive.backend()
    path = tmp_path / "manifest.json"
    path.write_bytes(b"{}")
    long_uri = (
        "tracks/track-20261217-longname/attempts/attempt-20261217-001/"
        "manifests/manifest.attempt-20261217-001.1." + "a" * 64 + ".json"
    )
    assert len(long_uri) > 150
    ref = store.put_file(str(path), long_uri)
    assert ref.uri == long_uri
    headed = store.head(ref.object_id)
    assert headed is not None and headed.uri == long_uri
    listed = store.list("tracks/track-20261217-longname/")
    assert [item.uri for item in listed.items] == [long_uri]


@pytest.mark.parametrize("operation", ["head", "list", "get", "put", "ids", "token"])
@pytest.mark.parametrize("failures", [1, 3])
def test_incomplete_reads(
    drive: Drive, tmp_path: Path, operation: str, failures: int
) -> None:
    store = drive.backend()
    source = tmp_path / "data"
    source.write_bytes(b"abcdefgh")
    ref = store.put_file(str(source), "foo")
    dest = tmp_path / "nested" / "dest"
    key = "/drive/v3/files/" + ref.object_id
    drive.truncate = {
        "head": key + "?fields",
        "get": key + "?alt",
        "list": "/drive/v3/files?",
        "put": "/session/",
        "ids": "/drive/v3/files/generateIds",
        "token": "/token",
    }[operation]
    drive.remaining = failures
    if operation == "token":
        drive.credentials.access_token = ""

    def run() -> None:
        if operation == "head":
            assert store.head(ref.object_id) == ref
        elif operation == "list":
            assert len(store.list("").items) == 1
        elif operation == "get":
            store.get_file(ref, str(dest))
            assert dest.read_bytes() == source.read_bytes()
        elif operation == "put":
            assert store.put_file(str(source), "bar").sha256 == ref.sha256
        else:
            assert store.pregenerate_id()

    if failures == 3:
        with pytest.raises(OSError, match="Drive transport error: IncompleteRead"):
            run()
        if operation == "get":
            assert not list(dest.parent.iterdir())
    else:
        run()
    assert drive.remaining == 0
    if operation == "put":
        assert drive.ranges == ["bytes 0-7/8"] * 2 + ["bytes */8"] * min(failures, 2)
        assert drive.starts == 2


@pytest.mark.parametrize("status", [-1, 429, 403, 503, 308])
def test_resume_chunk(drive: Drive, tmp_path: Path, status: int) -> None:
    path = tmp_path / "data"
    path.write_bytes(bytes(range(256)) * 2048)
    drive.chunk_failure = status
    ref = drive.backend().put_file(str(path), "data")
    assert drive.media[ref.object_id] == path.read_bytes()
    assert drive.ranges[0] == "bytes 0-262143/524288"
    if status == 308:
        assert drive.ranges[1] == drive.ranges[0]
    else:
        assert drive.ranges[1] == "bytes */524288"
        assert drive.ranges[2] == (
            "bytes 1234-263377/524288" if status == -1 else drive.ranges[0]
        )


def test_put_conflict(drive: Drive, tmp_path: Path) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    drive.chunk_failure = 409
    with pytest.raises(StorageConflictError):
        drive.backend().put_file(str(path), "foo")
    assert drive.ranges == ["bytes 0-2/3"]


@pytest.mark.parametrize(
    "change",
    [
        {"parents": ["other"]},
        {"parents": "otherfolder"},
        {"trashed": True},
        {"appProperties": {}},
        {"appProperties": {"ml_orch_uri": "foo"}},
    ],
)
def test_foreign_scope(drive: Drive, tmp_path: Path, change: dict[str, object]) -> None:
    store = drive.backend()
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    ref = store.put_file(str(path), "foo")
    drive.files[ref.object_id].update(change)
    drive.requests.clear()
    store.delete(ref)
    with pytest.raises(FileNotFoundError):
        store.get_file(ref, str(path))
    assert len(drive.requests) == 2
    assert all(
        r.startswith(f"GET /drive/v3/files/{ref.object_id}?fields=")
        for r in drive.requests
    )


@pytest.mark.parametrize("uri", ["", "  ", "a\r", "b\n", "a\x00b", "\x1f", "a\x7f"])
def test_invalid_uri(drive: Drive, uri: str) -> None:
    with pytest.raises(ValueError):
        drive.backend().put_file(__file__, uri)
    assert not drive.requests


@pytest.mark.parametrize("field", ["size", "sha256Checksum", "ml_orch_packaging"])
def test_corrupt_metadata(drive: Drive, field: str) -> None:
    store = drive.backend()
    bad = store.put_file(__file__, "bad")
    good = store.put_file(__file__, "good")
    item = drive.files[bad.object_id]
    target = item["appProperties"] if field == "ml_orch_packaging" else item
    target.pop(field)
    with pytest.raises(StorageIntegrityError):
        store.head(bad.object_id)
    target[field] = "broken"
    with pytest.raises(StorageIntegrityError):
        store.head(bad.object_id)
    listed = store.list("")
    assert [obj.object_id for obj in listed.items] == [good.object_id]
    assert listed.incomplete_search is True


def test_listing_guard(drive: Drive) -> None:
    store = drive.backend()
    descriptions: list[object] = [None, [], "x\n", "   ", "ok"]
    for desc in descriptions:
        ref = store.put_file(__file__, "ok")
        drive.files[ref.object_id]["description"] = desc
    listed = store.list("")
    assert [obj.uri for obj in listed.items] == ["ok"]
    assert listed.incomplete_search is True
    # Non-empty prefix must still report incomplete_search when a managed item has a blank/control-char URI
    scoped = store.list("tracks/t1/")
    assert scoped.items == ()
    assert scoped.incomplete_search is True
    drive.repeat_token = True
    with pytest.raises(OSError, match="Repeated Drive pageToken"):
        store.list("")


def test_warning_failure(drive: Drive) -> None:
    def warn(used: float, limit: float) -> None:
        raise RuntimeError()

    store = drive.backend(on_quota_warning=warn, quota_warning_threshold=0)
    ref = store.put_file(__file__, "ok")
    assert store.head(ref.object_id) == ref


def test_invalid_token(drive: Drive) -> None:
    store = drive.backend()
    drive.credentials.access_token = drive.token = "bad\u00e9"
    with pytest.raises(StorageAuthExpiredError):
        store.list("")
    drive.credentials.access_token = ""
    with pytest.raises(StorageAuthExpiredError):
        store.list("")
    assert drive.requests == ["POST /token"]


def test_empty_upload_no_range(drive: Drive, tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.touch()
    drive.chunk_failure = 503
    assert drive.backend().put_file(str(path), "empty").size == 0
    assert drive.ranges == [None, "bytes */0", None]
