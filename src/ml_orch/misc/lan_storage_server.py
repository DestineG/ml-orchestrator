"""Single-writer, authenticated object storage for a trusted LAN."""

from __future__ import annotations

import argparse
import errno
import hashlib
import hmac
import http.client
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.storage import ObjectRef
from ml_orch.misc import read_token, validate_id, validate_token, validate_uri

_CHUNK = 1 << 20
_LIMIT = 65536
_MAX = 16 * 1024**3


def _sync_dir(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _lock(stream: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


class LanStorageServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        data_dir: Path | str,
        token: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        namespace_id: str | None = None,
        max_object_bytes: int = _MAX,
    ):
        self.root = Path(data_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._auth = ("Bearer " + validate_token(token)).encode()
        self.max_object_bytes = max_object_bytes
        self.stripes = [threading.Lock() for _ in range(256)]
        self.guard = threading.Lock()
        self.index: dict[str, ObjectRef] = {}
        self._incomplete = False
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock_file = (self.root / ".server.lock").open("a+b")
        try:
            _lock(self._lock_file)
            self._restore(namespace_id)
            super().__init__((host, port), _Handler)
        except BaseException:
            self._lock_file.close()
            raise
        self.port = self.server_port
        self.url = f"http://{host}:{self.port}"

    def _restore(self, namespace: str | None) -> None:
        for folder in ("tmp", "meta", "objects"):
            (self.root / folder).mkdir(exist_ok=True)
        for path in (self.root / "tmp").iterdir():
            if path.suffix in (".part", ".meta"):
                path.unlink()
        ns = self.root / ".namespace_id"
        if not ns.exists():
            temp = self.root / "tmp" / "namespace.part"
            _write(
                temp,
                validate_id(
                    namespace if namespace is not None else uuid4().hex
                ).encode(),
            )
            os.replace(temp, ns)
            _sync_dir(self.root)
        self.namespace_id = validate_id(ns.read_text().strip())
        if namespace is not None and namespace != self.namespace_id:
            raise ValueError("storage namespace mismatch")
        for shard in (self.root / "meta").iterdir():
            try:
                for path in shard.iterdir():
                    if path.suffix != ".json":
                        continue
                    try:
                        oid = validate_id(path.stem)
                        blob, meta = self.paths(oid)
                        data = json.loads(path.read_bytes())
                        if not isinstance(data, dict) or set(data) != {
                            "object_id",
                            "uri",
                            "size",
                            "sha256",
                            "packaging",
                            "created_at_s",
                        }:
                            raise ValueError("invalid metadata")
                        created = data.pop("created_at_s")
                        if (
                            type(created) not in (float, int)
                            or not math.isfinite(created)
                            or created < 0
                        ):
                            raise ValueError("invalid creation time")
                        ref = ObjectRef.from_dict(
                            dict(data, backend="lan_http", version=None)
                        )
                        validate_uri(ref.uri)
                        if (
                            ref.object_id != oid
                            or path != meta
                            or not blob.is_file()
                            or blob.stat().st_size != ref.size
                        ):
                            raise ValueError("inconsistent object")
                        self.index[oid] = ref
                    except (
                        ValueError,
                        OSError,
                        TypeError,
                        RecursionError,
                        OverflowError,
                    ):
                        self._incomplete = True
            except OSError:
                self._incomplete = True
        # A crash before publishing the metadata leaves an uncommitted blob.
        for blob in (self.root / "objects").glob("*/*.blob"):
            if re.fullmatch("[a-f0-9]{32}", blob.stem):
                expected, meta = self.paths(blob.stem)
                if expected == blob:
                    try:
                        meta.stat()
                    except FileNotFoundError:
                        blob.unlink()
                    except OSError:
                        self._incomplete = True

    def paths(self, oid: str) -> tuple[Path, Path]:
        return (
            self.root / "objects" / oid[:2] / (oid + ".blob"),
            self.root / "meta" / oid[:2] / (oid + ".json"),
        )

    def start(self) -> None:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        self._running.wait()

    def serve_forever(self, poll_interval: float = 0.05) -> None:
        self._running.set()
        try:
            super().serve_forever(poll_interval)
        finally:
            self._running.clear()

    def close(self) -> None:
        if self._running.is_set():
            self.shutdown()
        self.server_close()
        if self._thread:
            self._thread.join()
        # Daemon handlers may still be receiving bytes. Fence further mutations.
        for lock in self.stripes:
            lock.acquire()
        try:
            self._lock_file.close()
        finally:
            for lock in self.stripes:
                lock.release()

    def commit(self, ref: ObjectRef, part: Path) -> bool:
        oid = ref.object_id
        blob, meta = self.paths(oid)
        with self.stripes[int(oid[:2], 16)]:
            if self._lock_file.closed:
                raise OSError("server closed")
            if meta.exists():
                return False
            for directory in (blob.parent, meta.parent):
                if not directory.exists():
                    directory.mkdir()
                    _sync_dir(directory.parent)
            data = ref.to_dict()
            del data["backend"], data["version"]
            data["created_at_s"] = time.time()
            temp = part.with_suffix(".meta")
            try:
                _write(temp, json.dumps(data).encode())
                os.replace(part, blob)
                _sync_dir(blob.parent)
                if os.name == "posix":
                    try:
                        os.link(temp, meta)
                    except FileExistsError:
                        return False
                else:
                    os.replace(temp, meta)
                try:
                    temp.unlink(missing_ok=True)
                    _sync_dir(meta.parent)
                except OSError:
                    meta.unlink(missing_ok=True)
                    _sync_dir(meta.parent)
                    raise
                with self.guard:
                    self.index[oid] = ref
            finally:
                temp.unlink(missing_ok=True)
            return True

    def remove(self, oid: str) -> None:
        blob, meta = self.paths(oid)
        with self.stripes[int(oid[:2], 16)]:
            if self._lock_file.closed:
                raise OSError("server closed")
            meta.unlink(missing_ok=True)
            try:
                if meta.parent.exists():
                    _sync_dir(meta.parent)
            finally:
                with self.guard:
                    self.index.pop(oid, None)
            try:
                blob.unlink(missing_ok=True)
            except PermissionError:
                if os.name != "nt":
                    raise


class _HeaderReader:
    """Limit aggregate bytes while http.client parses individual lines."""

    def __init__(self, source: io.BufferedIOBase):
        self.source = source
        self.remaining = _LIMIT

    def readline(self, size: int) -> bytes:
        line = self.source.readline(min(size, self.remaining + 1))
        self.remaining -= len(line)
        if self.remaining < 0:
            raise http.client.HTTPException("headers too large")
        return line


class _Handler(BaseHTTPRequestHandler):
    server: LanStorageServer
    timeout = 60.0

    def parse_request(self) -> bool:
        original = self.rfile
        self.rfile = cast(io.BufferedIOBase, _HeaderReader(original))
        try:
            return super().parse_request()
        finally:
            self.rfile = original

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send(self, code: int, data: object = None) -> None:
        raw = json.dumps(data).encode() if data is not None else b""
        self.send_response(code)
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)

    def _handle(self) -> None:
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not hmac.compare_digest(
            auth[0].encode("latin1"), self.server._auth
        ):
            return self._send(401)
        if "Transfer-Encoding" in self.headers:
            return self._send(400)
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths and self.command in ("PUT", "POST"):
            return self._send(411)
        if len(lengths) > 1 or (lengths and not re.fullmatch("[0-9]+", lengths[0])):
            return self._send(400)
        try:
            size = int(lengths[0]) if lengths else 0
            if size > (
                self.server.max_object_bytes if self.command == "PUT" else _LIMIT
            ):
                return self._send(413)
            parsed = urlsplit(self.path)
            pairs = parse_qsl(parsed.query, keep_blank_values=True, errors="strict")
            params = dict(pairs)
            if len(params) != len(pairs):
                raise ValueError("duplicate parameter")
            self._route(parsed.path, params, size)
        except ConnectionError:
            # A peer that disconnected during streaming cannot receive an error.
            return
        except (ValueError, TimeoutError):
            self._send(400)
        except OSError as exc:
            self._send(507 if exc.errno == errno.ENOSPC else 500)

    do_GET = do_PUT = do_DELETE = do_POST = _handle

    def _route(self, path: str, params: dict[str, str], size: int) -> None:
        s = self.server
        if self.command == "GET":
            if path == "/v1/info":
                return self._send(
                    200,
                    {
                        "backend": "lan_http",
                        "namespace_id": s.namespace_id,
                        "free_bytes": shutil.disk_usage(s.root).free,
                    },
                )
            if path == "/v1/objects":
                prefix = params.get("prefix", "")
                cursor = params.get("cursor", "")
                limit = min(int(params.get("limit", "1000")), 1000)
                if limit < 1:
                    raise ValueError("invalid limit")
                with s.guard:
                    rows = [
                        s.index[key]
                        for key in sorted(s.index)
                        if key > cursor and s.index[key].uri.startswith(prefix)
                    ]
                return self._send(
                    200,
                    {
                        "items": [ref.to_dict() for ref in rows[:limit]],
                        "next_cursor": rows[limit - 1].object_id
                        if len(rows) > limit
                        else None,
                        "incomplete": s._incomplete,
                    },
                )
        if self.command == "POST" and path == "/v1/ids":
            count = int(params.get("count", "10"))
            if not 1 <= count <= 100:
                raise ValueError("invalid count")
            return self._send(200, {"ids": [uuid4().hex for _ in range(count)]})
        match = re.fullmatch("/v1/objects/([^/]+)(/meta)?", path)
        if not match or (match[2] and self.command != "GET"):
            return self._send(404)
        oid = validate_id(match[1])
        if self.command == "PUT":
            uri = params.get("uri", "")
            validate_uri(uri)
            return self._put(
                oid, uri, ObjectPackaging(params.get("packaging", "")), size
            )
        if self.command == "DELETE":
            s.remove(oid)
            return self._send(204)
        if self.command != "GET":
            return self._send(404)
        blob, meta = s.paths(oid)
        with s.stripes[int(oid[:2], 16)]:
            with s.guard:
                ref = s.index.get(oid)
            if ref is None:
                return self._send(500 if meta.exists() else 404)
            if match[2]:
                if not blob.is_file():
                    return self._send(500)
                return self._send(200, ref.to_dict())
            stream = blob.open("rb")
        with stream:
            self.send_response(200)
            self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
            self.send_header("X-Content-SHA256", ref.sha256)
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile, _CHUNK)

    def _put(self, oid: str, uri: str, packaging: ObjectPackaging, size: int) -> None:
        part = self.server.root / "tmp" / f"{oid}.{uuid4().hex}.part"
        digest = hashlib.sha256()
        try:
            with part.open("xb") as out:
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(_CHUNK, remaining))
                    if not chunk:
                        raise ValueError("short upload")
                    out.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                out.flush()
                os.fsync(out.fileno())
            ref = ObjectRef(
                "lan_http", oid, uri, None, size, digest.hexdigest(), packaging
            )
            created = self.server.commit(ref, part)
        finally:
            part.unlink(missing_ok=True)
        if created:
            self._send(201, ref.to_dict())
        else:
            self._send(409)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--namespace-id")
    parser.add_argument("--max-object-bytes", type=int, default=_MAX)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    token = (
        read_token(args.token_file)
        if args.token_file
        else os.environ.pop("ML_ORCH_STORAGE_TOKEN", "")
    )
    server = LanStorageServer(
        args.data_dir,
        token,
        host=args.host,
        port=args.port,
        namespace_id=args.namespace_id,
        max_object_bytes=args.max_object_bytes,
    )
    try:
        server.serve_forever()
    finally:
        server.close()


if __name__ == "__main__":
    main()
