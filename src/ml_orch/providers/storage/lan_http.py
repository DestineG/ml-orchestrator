"""Direct HTTP storage transport and node bootstrap for trusted LANs."""

from __future__ import annotations

import hashlib
import http.client as http
import json
import math
import os
import select
import ssl
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

from ml_orch.contracts.compute import NodeBootstrapConfig
from ml_orch.contracts.enums import ObjectPackaging, StorageVisibility
from ml_orch.contracts.errors import (
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    StorageRateLimitError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.storage import (
    ListedObject,
    ListResult,
    ManifestDocument,
    ObjectRef,
    StorageCapabilities,
    StorageProxyPolicy,
)
from ml_orch.misc import (
    atomic_output,
    read_token,
    validate_id,
    validate_token,
    validate_uri,
)

_CHUNK = 1 << 20
_T = TypeVar("_T")


class _Rejected(Exception):
    """Non-retryable HTTP status."""


def _check(response: http.HTTPResponse, expected: int) -> None:
    code = response.status
    if code == expected:
        return
    if code in (401, 403):
        raise StorageAuthExpiredError()
    if code == 409:
        raise StorageConflictError()
    if code == 429:
        raise StorageRateLimitError()
    if code == 408 or code >= 500:
        raise OSError(f"LAN storage HTTP {code}")
    raise _Rejected(f"unexpected LAN storage HTTP {code}")


def _json(response: http.HTTPResponse) -> dict[str, Any]:
    try:
        limit = 16 * 1024 * 1024
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise StorageIntegrityError("oversized JSON response")
        if response.length:
            raise http.IncompleteRead(raw, response.length)
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise StorageIntegrityError()
        return data
    except (ValueError, RecursionError) as exc:
        raise StorageIntegrityError() from exc


def _ref(data: dict[str, Any]) -> ObjectRef:
    try:
        ref = ObjectRef.from_dict(data)
        validate_id(ref.object_id)
        validate_uri(ref.uri)
        if (
            ref.backend != "lan_http"
            or ref.version is not None
            or "packaging" not in data
        ):
            raise ValueError
        return ref
    except (ValueError, TypeError) as exc:
        raise StorageIntegrityError() from exc


class LanHttpStorageBackend:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        namespace_id: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        base_backoff_s: float = 0.2,
        ssl_context: ssl.SSLContext | None = None,
    ):
        url = urlsplit(base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("invalid LAN storage URL")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid timeout")
        if max_retries < 0 or not math.isfinite(base_backoff_s) or base_backoff_s < 0:
            raise ValueError("invalid retry policy")
        self._host = url.hostname
        self._port = url.port
        self._secure = url.scheme == "https"
        self._prefix = url.path.rstrip("/")
        self._auth = "Bearer " + validate_token(token)
        self.namespace_id = (
            validate_id(namespace_id) if namespace_id is not None else ""
        )
        self._timeout = timeout_s
        self._context = ssl_context
        self._retries = max_retries
        self._delay = base_backoff_s
        self._ids: deque[str] = deque()
        self._lock = threading.Lock()

    @classmethod
    def connect(cls, base_url: str, token: str, **kwargs: Any) -> LanHttpStorageBackend:
        client = cls(base_url, token, **kwargs)
        client.namespace_id = client.info()["namespace_id"]
        return client

    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(
            "lan_http",
            StorageVisibility.REMOTE_DURABLE,
            False,
            True,
            True,
            True,
            False,
            "sha256",
            None,
        )

    def _retry(self, action: Callable[[http.HTTPConnection, int], _T]) -> _T:
        for attempt in range(self._retries + 1):
            conn: http.HTTPConnection
            if self._secure:
                conn = http.HTTPSConnection(
                    self._host, self._port, timeout=self._timeout, context=self._context
                )
            else:
                conn = http.HTTPConnection(
                    self._host, self._port, timeout=self._timeout
                )
            try:
                return action(conn, attempt)
            except FileNotFoundError:
                raise
            except _Rejected as exc:
                raise OSError(str(exc)) from exc
            except (OSError, http.HTTPException) as exc:
                if attempt == self._retries:
                    raise OSError(f"LAN storage request failed: {exc}") from exc
            finally:
                conn.close()
            time.sleep(self._delay * 2**attempt)
        raise AssertionError("unreachable")

    def _request(
        self,
        conn: http.HTTPConnection,
        method: str,
        path: str,
        body: Iterator[bytes] | None = None,
        size: int = 0,
    ) -> http.HTTPResponse:
        headers = {"Authorization": self._auth, "Content-Length": str(size)}

        def upload(blocks: Iterator[bytes]) -> Iterator[bytes]:
            for block in blocks:
                # A final response may arrive before the body is complete.
                if conn.sock and select.select([conn.sock], [], [], 0)[0]:
                    break
                yield block

        try:
            try:
                conn.request(
                    method,
                    self._prefix + "/v1/" + path,
                    upload(body) if body is not None and not self._secure else body,
                    headers,
                )
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # An early rejection (e.g. 401 or 413) can close the upload socket.
                if body is None:
                    raise
            return conn.getresponse()
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()

    def _data(self, path: str, method: str = "GET") -> dict[str, Any]:
        def fetch(conn: http.HTTPConnection, attempt: int) -> dict[str, Any]:
            with self._request(conn, method, path) as response:
                _check(response, 200)
                return _json(response)

        return self._retry(fetch)

    def info(self) -> dict[str, Any]:
        data = self._data("info")
        try:
            ns = validate_id(data["namespace_id"])
            if data.get("backend") != "lan_http" or (
                self.namespace_id and ns != self.namespace_id
            ):
                raise ValueError
        except (KeyError, ValueError) as exc:
            raise StorageIntegrityError("invalid storage namespace") from exc
        return data

    def pregenerate_id(self) -> str:
        with self._lock:
            if not self._ids:
                ids = self._data("ids?count=10", "POST").get("ids")
                try:
                    if (
                        not isinstance(ids, list)
                        or len(ids) != 10
                        or len(set(ids)) != 10
                    ):
                        raise ValueError
                    self._ids.extend([validate_id(oid) for oid in ids])
                except (ValueError, TypeError) as exc:
                    raise StorageIntegrityError() from exc
            return self._ids.popleft()

    def head(self, object_id: str) -> ObjectRef | None:
        path = f"objects/{validate_id(object_id)}/meta"

        def fetch(conn: http.HTTPConnection, attempt: int) -> ObjectRef | None:
            with self._request(conn, "GET", path) as response:
                if response.status == 404:
                    return None
                _check(response, 200)
                ref = _ref(_json(response))
                if ref.object_id != object_id:
                    raise StorageIntegrityError()
                return ref

        return self._retry(fetch)

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        validate_uri(uri)
        packaging = ObjectPackaging(packaging)
        oid = self.pregenerate_id() if object_id is None else validate_id(object_id)
        path = f"objects/{oid}?" + urlencode({"uri": uri, "packaging": packaging.value})
        source = Path(local_path)
        size = source.stat().st_size

        def upload(conn: http.HTTPConnection, attempt: int) -> ObjectRef:
            digest = hashlib.sha256()

            remaining = size
            finished = False

            def chunks() -> Iterator[bytes]:
                nonlocal remaining, finished
                with source.open("rb") as stream:
                    while remaining:
                        block = stream.read(min(_CHUNK, remaining))
                        if not block:
                            raise StorageIntegrityError("source shortened")
                        remaining -= len(block)
                        digest.update(block)
                        yield block
                    if stream.read(1):
                        raise StorageIntegrityError("source grew")
                    finished = True

            with self._request(conn, "PUT", path, chunks(), size) as response:
                retry_conflict = (
                    response.status == 409 and object_id is None and attempt > 0
                )
                if retry_conflict and not finished:
                    digest = hashlib.sha256()
                    remaining = size
                    finished = False
                    for _ in chunks():
                        pass
                expected = ObjectRef(
                    "lan_http", oid, uri, None, size, digest.hexdigest(), packaging
                )
                if retry_conflict:
                    if self.head(oid) == expected:
                        return expected
                    raise StorageConflictError()
                _check(response, 201)
                if remaining or not finished:
                    raise StorageIntegrityError("incomplete upload")
                if _ref(_json(response)) != expected:
                    raise StorageIntegrityError()
                return expected

        return self._retry(upload)

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        path = "objects/" + validate_id(ref.object_id)
        dest = Path(local_path)

        def download(conn: http.HTTPConnection, attempt: int) -> None:
            with self._request(conn, "GET", path) as response:
                if response.status == 404:
                    raise FileNotFoundError(ref.object_id)
                _check(response, 200)
                digest = hashlib.sha256()
                with atomic_output(dest) as out:
                    while chunk := response.read(_CHUNK):
                        if out.tell() + len(chunk) > ref.size:
                            raise StorageIntegrityError("oversized object")
                        out.write(chunk)
                        digest.update(chunk)
                    if remaining := getattr(response, "length", None):
                        raise http.IncompleteRead(b"", remaining)
                    if (
                        out.tell() != ref.size
                        or digest.hexdigest() != ref.sha256
                        or response.getheader("X-Content-SHA256") != ref.sha256
                    ):
                        raise StorageIntegrityError()

        self._retry(download)

    def delete(self, ref: ObjectRef) -> None:
        path = "objects/" + validate_id(ref.object_id)

        def remove(conn: http.HTTPConnection, attempt: int) -> None:
            with self._request(conn, "DELETE", path) as response:
                _check(response, 204)

        self._retry(remove)

    def list(self, prefix: str) -> ListResult:
        cursor = ""
        incomplete = False
        items: list[ListedObject] = []
        while True:
            page = self._data(
                "objects?"
                + urlencode({"prefix": prefix, "cursor": cursor, "limit": 1000})
            )
            if (
                not isinstance(page.get("items"), list)
                or type(page.get("incomplete")) is not bool
                or "next_cursor" not in page
            ):
                raise StorageIntegrityError()
            incomplete |= page["incomplete"]
            for row in page["items"]:
                ref = _ref(row)
                if not ref.uri.startswith(prefix):
                    raise StorageIntegrityError()
                items.append(ListedObject.from_dict(ref.to_dict()))
            next_cursor = page["next_cursor"]
            if next_cursor is None:
                return ListResult(tuple(items), incomplete)
            try:
                if validate_id(next_cursor) <= cursor:
                    raise ValueError
            except ValueError as exc:
                raise StorageIntegrityError("invalid listing cursor") from exc
            cursor = next_cursor

    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef:
        if expected_version is not None:
            raise UnsupportedCapabilityError()
        uri = f"{prefix.rstrip('/')}/manifest.{doc.attempt_id}.{doc.seq}.{uuid4().hex}.json"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_bytes(doc.to_json())
            return self.put_file(str(path), uri, object_id=object_id)


def lan_node_bootstrap_config(
    *,
    base_url: str,
    token: str | None = None,
    token_file: Path | None = None,
    unlink_token_file: bool = False,
    namespace_id: str | None = None,
    read_prefixes: tuple[str, ...] = ("inputs", "tracks"),
    state_dir: Path | None = None,
    port: int | None = None,
) -> NodeBootstrapConfig:
    env = {
        "ML_ORCH_STORAGE_URL": base_url,
        "ML_ORCH_STORAGE_READ_PREFIXES": json.dumps(read_prefixes),
    }
    if token is not None and token_file is not None:
        raise ValueError("choose one token source")
    if token is not None:
        env["ML_ORCH_STORAGE_TOKEN"] = validate_token(token)
    if token_file is not None:
        env["ML_ORCH_STORAGE_TOKEN_FILE"] = token_file.as_posix()
        if unlink_token_file:
            env["ML_ORCH_STORAGE_TOKEN_UNLINK"] = "1"
    if namespace_id is not None:
        env["ML_ORCH_STORAGE_NAMESPACE_ID"] = validate_id(namespace_id)
    if state_dir is not None:
        env["ML_ORCH_STATE_DIR"] = state_dir.as_posix()
    if port is not None:
        env["ML_ORCH_PORT"] = str(port)
    return NodeBootstrapConfig(
        ("python3", "-m", "ml_orch.providers.storage.lan_http"), env
    )


def run_lan_node() -> None:
    from ml_orch.node.runtime_service import RuntimeService
    from ml_orch.node.storage_proxy import StorageProxyCore

    env = os.environ
    token = env.pop("ML_ORCH_STORAGE_TOKEN", None)
    filename = env.pop("ML_ORCH_STORAGE_TOKEN_FILE", None)
    unlink = env.pop("ML_ORCH_STORAGE_TOKEN_UNLINK", "0")
    if token is None and filename:
        token = read_token(Path(filename))
        if unlink == "1":
            Path(filename).unlink()
    if token is None:
        raise ValueError("missing LAN storage token")
    storage = LanHttpStorageBackend.connect(
        env["ML_ORCH_STORAGE_URL"],
        token,
        namespace_id=env.get("ML_ORCH_STORAGE_NAMESPACE_ID"),
    )
    state_dir = Path(env.get("ML_ORCH_STATE_DIR", ".node"))
    attempt = env["ML_ORCH_ATTEMPT_ID"]
    track = env["ML_ORCH_TRACK_ID"]
    prefixes = tuple(
        json.loads(env.get("ML_ORCH_STORAGE_READ_PREFIXES", '["inputs","tracks"]'))
    )
    policy = StorageProxyPolicy(
        "lan_http",
        attempt,
        (str(state_dir.resolve() / ".idle"),),
        f"tracks/{track}/attempts/{attempt}",
        prefixes,
    )

    class LanService(RuntimeService):
        def _bind(self) -> None:
            super()._bind()
            self.proxy = StorageProxyCore(
                storage, replace(policy, local_path_allowlist=(str(self.work),))
            )

    service = LanService(state_dir, StorageProxyCore(storage, policy))
    try:
        with service.http_server(
            "127.0.0.1", int(env.get("ML_ORCH_PORT", "8080"))
        ) as server:
            server.serve_forever()
    finally:
        service.close()


if __name__ == "__main__":
    run_lan_node()
