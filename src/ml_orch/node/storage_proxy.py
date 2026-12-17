"""L0 path checks, immutable transfer and pass-by-path local RPC."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import socket
import socketserver
import stat
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, TypeVar
from urllib.parse import unquote

from ml_orch.contracts import Message, canonical_json
from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.errors import (
    ErrorResponse,
    MlOrchError,
    PathSecurityError,
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.runtime_api import MAX_HTTP_PAYLOAD_BYTES, StartJobBody
from ml_orch.contracts.storage import (
    CommitManifestRequest,
    CommitManifestResponse,
    DownloadRequest,
    DownloadResponse,
    StorageBackend,
    StorageCapabilities,
    StorageProxyClient,
    StorageProxyPolicy,
    UploadRequest,
    UploadResponse,
)
from ml_orch.contracts.workload import FileMutationFence, validate_checkpoint_path

from .input_cache import InputCache, verify_download

T = TypeVar("T")


def _within(uri: str, prefix: str) -> bool:
    decoded = unquote(uri)
    if "\\" in decoded or any(p in (".", "..") for p in decoded.split("/")):
        raise PathSecurityError("remote traversal")
    root = prefix.rstrip("/")
    return uri == root or uri.startswith(root + "/")


def _tree(root: Path) -> dict[Path, FileMutationFence | None]:
    files: dict[Path, FileMutationFence | None] = {}

    def walk(folder: Path) -> None:
        for child in sorted(folder.iterdir()):
            if child.is_symlink():
                raise PathSecurityError("archive symlink")
            if child.is_dir():
                files[child] = None
                walk(child)
            else:
                files[child] = FileMutationFence.capture(child)

    walk(root)
    return files


@contextmanager
def _parent(path: Path, *, create: bool = False) -> Iterator[int]:
    if sys.platform == "win32":
        raise NotImplementedError("POSIX only")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    parent = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(component, dir_fd=parent)
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise PathSecurityError("unsafe component") from exc
        raise
    finally:
        os.close(parent)


def _open(path: Path) -> int:
    named = path.lstat()
    if not stat.S_ISREG(named.st_mode):
        raise PathSecurityError("regular file required")
    if sys.platform == "win32":
        fd = os.open(path, os.O_RDONLY | os.O_BINARY)
    else:
        with _parent(path) as parent:
            fd = os.open(
                path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
    if not os.path.samestat(named, os.fstat(fd)):
        os.close(fd)
        raise StorageIntegrityError("local mutation: replaced")
    return fd


def _pack(root: Path, target: Path) -> Callable[[], None]:
    if root.name.startswith("ckpt.") or root.parent.name == "ckpt":
        validate_checkpoint_path(root)
    files = _tree(root)

    def verify() -> None:
        if _tree(root) != files:
            raise StorageIntegrityError("directory changed")

    verify()
    with tarfile.open(target, "w") as archive:
        for member, fence in files.items():
            info = tarfile.TarInfo(member.relative_to(root).as_posix())
            if fence is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                archive.addfile(info)
            else:
                info.size = fence.size
                with os.fdopen(_open(member), "rb") as src:
                    opened = FileMutationFence.capture_fd(src.fileno())
                    if opened.inode != fence.inode:
                        raise StorageIntegrityError("member replaced")
                    fence.assert_unchanged(member)
                    archive.addfile(info, src)
                    opened.assert_unchanged_fd(src.fileno())
    verify()
    return verify


def _extract(source: BinaryIO, dest: Path) -> None:
    with tarfile.open(fileobj=source) as archive:
        for member in archive:
            name = member.name
            if (
                not name
                or "\\" in name
                or ":" in name
                or PureWindowsPath(name).anchor
                or ".." in name.split("/")
                or not (member.isdir() or member.isfile())
            ):
                raise PathSecurityError("unsafe archive member")
            output = dest / name
            if not output.resolve().is_relative_to(dest.resolve()):
                raise PathSecurityError()
            if member.isdir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise StorageIntegrityError()
                with stream, output.open("xb") as writer:
                    shutil.copyfileobj(stream, writer)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while block := src.read(1048576):
            digest.update(block)
    return digest.hexdigest()


def bind_policy(
    policy: StorageProxyPolicy, track: str, attempt: str
) -> StorageProxyPolicy:
    if policy.active_attempt_id not in ("{attempt_id}", attempt):
        raise ValueError("storage policy does not match controller attempt")

    def expand(value: str) -> str:
        return value.replace("{track_id}", track).replace("{attempt_id}", attempt)

    return replace(
        policy,
        active_attempt_id=attempt,
        remote_write_prefix=expand(policy.remote_write_prefix),
        remote_read_prefixes=tuple(map(expand, policy.remote_read_prefixes)),
    )


class StorageProxyCore:
    def __init__(
        self,
        backend: StorageBackend,
        policy: StorageProxyPolicy,
        scratch: Path | None = None,
        on_fatal_storage_error: Callable[[MlOrchError], None] | None = None,
        failure_tolerance_s: float = 60,
        input_cache: InputCache | None = None,
        resume_from_object_id: str | None = None,
    ):
        self.input_cache = input_cache
        self._resume_from_object_id = resume_from_object_id
        self.backend = backend
        self.policy = policy
        self.template = policy if policy.active_attempt_id == "{attempt_id}" else None
        self.scratch = scratch
        if scratch:
            scratch.mkdir(parents=True, exist_ok=True)
        self.roots = tuple(Path(p).resolve() for p in policy.local_path_allowlist)
        self.on_fatal_storage_error = on_fatal_storage_error
        self.failure_tolerance_s = failure_tolerance_s
        self._failure_since: float | None = None
        self._failure_lock = threading.Lock()

    def bind_attempt(self, body: StartJobBody, work: Path) -> None:
        self._resume_from_object_id = (
            body.resume_from.object_id if body.resume_from else None
        )
        if self.template:
            self.policy = replace(
                bind_policy(self.template, body.track_id, body.fence.attempt_id),
                local_path_allowlist=(str(work),),
            )
            self.roots = (work.resolve(),)
        if self.input_cache:
            self.input_cache.pinned_digests = {
                ref.sha256
                for ref in (body.code_ref, *body.dataset_refs, body.initial_weights_ref)
                if ref
            }

    def _call(self, fn: Callable[[], T]) -> T:
        try:
            if self.backend.capabilities().backend_name != self.policy.backend_name:
                raise PathSecurityError("backend mismatch")
            result = fn()
        except (MlOrchError, OSError) as exc:
            if isinstance(
                exc,
                (PathSecurityError, StorageConflictError, UnsupportedCapabilityError),
            ):
                raise
            with self._failure_lock:
                now = time.monotonic()
                if self._failure_since is None:
                    self._failure_since = now
                overdue = now - self._failure_since >= self.failure_tolerance_s
            if self.on_fatal_storage_error and (
                overdue or isinstance(exc, StorageAuthExpiredError)
            ):
                self.on_fatal_storage_error(
                    exc
                    if isinstance(exc, MlOrchError)
                    else StorageIntegrityError(str(exc))
                )
            raise
        with self._failure_lock:
            self._failure_since = None
        return result

    def capabilities(self) -> StorageCapabilities:
        return self.backend.capabilities()

    def pregenerate_id(self) -> str:
        return self._call(self.backend.pregenerate_id)

    def _local(self, name: str) -> Path:
        path = Path(name)
        try:
            resolved = path.resolve(strict=False)
        except (RuntimeError, OSError) as exc:
            raise PathSecurityError("invalid local path") from exc
        if (
            path.absolute() != resolved
            or path.is_symlink()
            or not any(resolved.is_relative_to(r) for r in self.roots)
        ):
            raise PathSecurityError("local path denied")
        return resolved

    def upload(self, request: UploadRequest) -> UploadResponse:
        if not _within(request.uri, self.policy.remote_write_prefix):
            raise PathSecurityError("write denied")
        return self._call(lambda: self._upload(request))

    def _upload(self, r: UploadRequest) -> UploadResponse:
        path = self._local(r.local_path)
        if r.packaging == ObjectPackaging.TAR:
            if "/checkpoints/" in r.uri:
                validate_checkpoint_path(path)
            with tempfile.TemporaryDirectory(dir=self.scratch) as folder:
                tmp = Path(folder) / "archive.tar"
                try:
                    verify = _pack(path, tmp)
                except StorageIntegrityError as exc:
                    raise StorageIntegrityError("local mutation: directory") from exc
                return self._put(r, tmp, _hash(tmp), verify)
        with os.fdopen(_open(path), "rb") as src:
            fd = src.fileno()
            fence = FileMutationFence.capture_fd(fd)
            named = FileMutationFence.capture(path)

            def check() -> None:
                fence.assert_unchanged_fd(fd)
                named.assert_unchanged(path)
                if not os.path.samestat(path.lstat(), os.fstat(fd)):
                    raise StorageIntegrityError("local mutation: replaced")

            digest = hashlib.sha256()
            while chunk := src.read(1048576):
                digest.update(chunk)
            try:
                check()
            except (StorageIntegrityError, FileNotFoundError) as exc:
                raise StorageIntegrityError("local mutation: file") from exc
            # Path-only backends can reopen the pinned descriptor on Linux.
            source = Path(f"/proc/self/fd/{fd}") if sys.platform == "linux" else path
            return self._put(r, source, digest.hexdigest(), check)

    def _put(
        self, r: UploadRequest, tmp: Path, digest: str, check: Callable[[], None]
    ) -> UploadResponse:
        size = tmp.stat().st_size
        try:
            ref = self.backend.put_file(
                str(tmp), r.uri, object_id=r.object_id, packaging=r.packaging
            )
        except StorageConflictError:
            if (
                not r.object_id
                or not (existing := self.backend.head(r.object_id))
                or existing.object_id != r.object_id
                or existing.backend != self.policy.backend_name
                or existing.size != size
                or existing.sha256 != digest
                or existing.uri != r.uri
                or existing.packaging != r.packaging
            ):
                raise
            ref = existing
        # Successful puts can reuse committed keys. Only a manifest publishes a ref.
        try:
            check()
        except (StorageIntegrityError, FileNotFoundError) as exc:
            raise StorageIntegrityError("local mutation: source changed") from exc
        if (
            ref.backend != self.policy.backend_name
            or (r.object_id is not None and ref.object_id != r.object_id)
            or ref.packaging != r.packaging
            or ref.sha256 != digest
            or ref.size != size
            or ref.uri != r.uri
        ):
            raise StorageIntegrityError()
        return UploadResponse(ref)

    def download(self, request: DownloadRequest) -> DownloadResponse:
        return self._call(lambda: self._download(request))

    def _download(self, r: DownloadRequest) -> DownloadResponse:
        ref = r.ref
        dest = self._local(r.local_path)
        if ref.backend != self.policy.backend_name or (
            ref.object_id not in self.policy.allowed_read_object_ids
            and not any(_within(ref.uri, p) for p in self.policy.remote_read_prefixes)
        ):
            raise PathSecurityError("read denied")
        actual = self.backend.head(ref.object_id)
        if (
            actual is None
            or actual.uri != ref.uri
            or actual.backend != ref.backend
            or actual.object_id != ref.object_id
        ):
            raise PathSecurityError("unverified object identity")

        if replace(actual, version=ref.version) != ref:
            raise StorageIntegrityError("object metadata mismatch")

        def stage(folder: Path) -> Path:
            tmp = folder / "data"
            tree = folder / "tree"

            def extract(src: BinaryIO) -> None:
                tree.mkdir()
                _extract(src, tree)

            consume = extract if ref.packaging == ObjectPackaging.TAR else None
            if (
                self.input_cache
                and ref.object_id != self._resume_from_object_id
                and not any(
                    part in f"/{ref.uri.lstrip('/')}"
                    for part in ("/checkpoints/", "/manifests/", "/manifest.")
                )
            ):
                self.input_cache.materialize(
                    ref,
                    tmp,
                    lambda path: self.backend.get_file(ref, str(path)),
                    consume=consume,
                )
            else:
                self.backend.get_file(ref, str(tmp))
                verify_download(tmp, ref, consume)
            return tree if consume else tmp

        if sys.platform == "win32":
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
                os.replace(stage(Path(folder)), dest)
        else:
            # Path-only backends need a stable name for the pinned directory.
            with _parent(dest, create=True) as parent:
                base = Path("/proc/self/fd" if sys.platform == "linux" else "/dev/fd")
                pinned = base / str(parent)
                with tempfile.TemporaryDirectory(dir=pinned) as folder:
                    source = stage(Path(folder))
                    os.replace(
                        source.relative_to(pinned),
                        dest.name,
                        src_dir_fd=parent,
                        dst_dir_fd=parent,
                    )
        return DownloadResponse(r.local_path, ref.sha256)

    def commit_manifest(self, request: CommitManifestRequest) -> CommitManifestResponse:
        r = request
        if (
            not _within(r.prefix, self.policy.remote_write_prefix)
            or r.doc.attempt_id != self.policy.active_attempt_id
            or "/" in r.doc.attempt_id
            or "\\" in r.doc.attempt_id
        ):
            raise PathSecurityError("manifest denied")

        def commit() -> CommitManifestResponse:
            raw = r.doc.to_json()
            digest = hashlib.sha256(raw).hexdigest()
            stem = f"{r.prefix.rstrip('/')}/manifest.{r.doc.attempt_id}.{r.doc.seq}."

            try:
                ref = self.backend.commit_manifest(
                    r.prefix,
                    r.doc,
                    expected_version=r.expected_version,
                    object_id=r.object_id,
                )
            except StorageConflictError:
                if (
                    not r.object_id
                    or not (existing := self.backend.head(r.object_id))
                    or existing.sha256 != digest
                    or existing.object_id != r.object_id
                    or existing.backend != self.policy.backend_name
                    or existing.size != len(raw)
                    or existing.packaging != ObjectPackaging.FILE
                    or not _within(existing.uri, r.prefix)
                    or not existing.uri.startswith(stem)
                    or not existing.uri.endswith(".json")
                    or "/" in existing.uri[len(stem) :]
                ):
                    raise
                ref = existing
            if ref.sha256 != digest or not _within(ref.uri, r.prefix):
                raise StorageIntegrityError("manifest mismatch")
            return CommitManifestResponse(ref)

        return self._call(commit)


class InProcessStorageProxy:
    def __init__(self, core: StorageProxyClient):
        self.core = core

    def capabilities(self) -> StorageCapabilities:
        return self.core.capabilities()

    def pregenerate_id(self) -> str:
        return self.core.pregenerate_id()

    def upload(self, request: UploadRequest) -> UploadResponse:
        return self.core.upload(request)

    def download(self, request: DownloadRequest) -> DownloadResponse:
        return self.core.download(request)

    def commit_manifest(self, request: CommitManifestRequest) -> CommitManifestResponse:
        return self.core.commit_manifest(request)


def _receive(sock: socket.socket) -> dict[str, Any]:
    def exact(n: int) -> bytes:
        data = bytearray()
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("short frame")
            data.extend(chunk)
        return bytes(data)

    n = int.from_bytes(exact(4), "big")
    if n > MAX_HTTP_PAYLOAD_BYTES:
        raise ValueError("frame too large")
    payload = json.loads(exact(n).decode())
    if not isinstance(payload, dict):
        raise TypeError("invalid frame")
    return payload


def _send(sock: socket.socket, payload: dict[str, object]) -> None:
    raw = canonical_json(payload)
    if len(raw) > MAX_HTTP_PAYLOAD_BYTES:
        raise ValueError("frame too large")
    sock.sendall(len(raw).to_bytes(4, "big") + raw)


class UnixSocketStorageProxyServer:
    server: socketserver.BaseServer
    thread: threading.Thread

    def __init__(self, path: Path | str, core: StorageProxyClient):
        self.path = Path(path)

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(30)
                try:
                    req = _receive(self.request)
                    op = req["op"]
                    body = req["body"]
                    result: object
                    if op == "capabilities":
                        result = core.capabilities().to_dict()
                    elif op == "pregenerate_id":
                        result = core.pregenerate_id()
                    elif op == "upload":
                        result = core.upload(UploadRequest.from_dict(body)).to_dict()
                    elif op == "download":
                        result = core.download(
                            DownloadRequest.from_dict(body)
                        ).to_dict()
                    elif op == "commit_manifest":
                        result = core.commit_manifest(
                            CommitManifestRequest.from_dict(body)
                        ).to_dict()
                    else:
                        raise ValueError("unknown operation")
                    _send(self.request, {"result": result})
                except MlOrchError as exc:
                    _send(
                        self.request, {"error": ErrorResponse.from_error(exc).to_dict()}
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    tarfile.TarError,
                ) as exc:
                    with suppress(OSError):
                        _send(
                            self.request,
                            {
                                "failure": str(exc)[:1024],
                                "os_error": isinstance(exc, OSError),
                                "errno": getattr(exc, "errno", None),
                            },
                        )

        if sys.platform == "win32":
            raise NotImplementedError("Unix sockets require POSIX")
        server_type = socketserver.ThreadingUnixStreamServer
        if self.path.is_socket():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.2)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    self.path.unlink()
                else:
                    raise OSError(errno.EADDRINUSE, "socket already active")
        self.server = server_type(str(path), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    def serve_forever(self) -> None:
        self.server.serve_forever(poll_interval=0.05)

    def __enter__(self) -> UnixSocketStorageProxyServer:
        self.thread.start()
        return self

    def shutdown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.path.unlink(missing_ok=True)

    def __exit__(self, *args: object) -> None:
        self.shutdown()


class UnixSocketStorageProxyClient:
    def __init__(self, path: Path | str, timeout_s: float = 120.0):
        self.timeout_s = timeout_s
        self.path = str(path)

    def _rpc(self, op: str, request: Message | None = None) -> Any:
        if sys.platform == "win32":
            raise NotImplementedError("Unix sockets require POSIX")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(self.path)
            _send(sock, {"op": op, "body": request.to_dict() if request else {}})
            response = _receive(sock)
        if "error" in response:
            raise ErrorResponse.from_dict(response["error"]).to_error()
        if "failure" in response:
            if response["os_error"]:
                raise OSError(response["errno"], response["failure"])
            raise ValueError(response["failure"])
        return response["result"]

    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities.from_dict(self._rpc("capabilities"))

    def pregenerate_id(self) -> str:
        return str(self._rpc("pregenerate_id"))

    def upload(self, request: UploadRequest) -> UploadResponse:
        return UploadResponse.from_dict(self._rpc("upload", request))

    def download(self, request: DownloadRequest) -> DownloadResponse:
        return DownloadResponse.from_dict(self._rpc("download", request))

    def commit_manifest(self, request: CommitManifestRequest) -> CommitManifestResponse:
        return CommitManifestResponse.from_dict(self._rpc("commit_manifest", request))
