"""Local object store and configurable fault simulator."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from ml_orch.contracts import canonical_json
from ml_orch.contracts.enums import ObjectPackaging, StorageVisibility
from ml_orch.contracts.errors import (
    PathSecurityError,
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
    StorageBackend,
    StorageCapabilities,
)


@contextmanager
def _temporary(parent: Path) -> Iterator[Path]:
    fd, name = tempfile.mkstemp(dir=parent)
    os.close(fd)
    try:
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def _copy(source: Path, target: Path, expected: str | None = None) -> tuple[int, str]:
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    with _temporary(target.parent) as tmp:
        with source.open("rb") as reader, tmp.open("wb") as writer:
            while chunk := reader.read(1024 * 1024):
                digest.update(chunk)
                writer.write(chunk)
            size = writer.tell()
            writer.flush()
            os.fsync(writer.fileno())
        if expected is not None and digest.hexdigest() != expected:
            raise StorageIntegrityError()
        os.replace(tmp, target)
    return size, digest.hexdigest()


def _manifest_uri(prefix: str, doc: ManifestDocument) -> str:
    return (
        f"{prefix.rstrip('/')}/manifest.{doc.attempt_id}.{doc.seq}.{uuid4().hex}.json"
    )


class LocalDirBackend:
    def __init__(
        self, root: Path, visibility: StorageVisibility = StorageVisibility.NODE_LOCAL
    ):
        self.root = Path(root).resolve()
        self.index = self.root / ".index"
        self.index.mkdir(parents=True, exist_ok=True)
        self.visibility = visibility

    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(
            "local_dir",
            self.visibility,
            False,
            True,
            False,
            False,
            False,
            "sha256",
            None,
        )

    def pregenerate_id(self) -> str:
        raise UnsupportedCapabilityError()

    def _path(self, object_id: str) -> Path:
        if len(object_id) != 64 or any(c not in "0123456789abcdef" for c in object_id):
            raise PathSecurityError()
        path = self.root / object_id
        if path.is_symlink():
            raise PathSecurityError()
        return path

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        if object_id is not None:
            raise UnsupportedCapabilityError()
        key = hashlib.sha256(uri.encode()).hexdigest()
        target = self._path(key)
        # Publish complete files with no-replace links, including across processes.
        with _temporary(self.root) as staged:
            size, digest = _copy(Path(local_path), staged)
            try:
                os.link(staged, target)
            except FileExistsError:
                existing = hashlib.sha256()
                with target.open("rb") as source:
                    while chunk := source.read(1048576):
                        existing.update(chunk)
                if existing.hexdigest() != digest:
                    raise StorageConflictError()

        with _temporary(self.root) as tmp:
            with tmp.open("wb") as out:
                out.write(canonical_json([uri, packaging.value]))
                out.flush()
                os.fsync(out.fileno())
            try:
                os.link(tmp, self.index / key)
            except FileExistsError:
                if json.loads((self.index / key).read_bytes()) != [
                    uri,
                    packaging.value,
                ]:
                    raise StorageConflictError()
        return ObjectRef("local_dir", key, uri, None, size, digest, packaging)

    def _listed(self, key: str) -> ListedObject | None:
        path = self._path(key)
        try:
            uri, packaging = json.loads((self.index / key).read_bytes())
            return ListedObject(
                "local_dir",
                key,
                uri,
                None,
                path.stat().st_size,
                None,
                ObjectPackaging(packaging),
            )
        except FileNotFoundError:
            return None

    def list(self, prefix: str) -> ListResult:
        return ListResult(
            tuple(
                item
                for meta in self.index.iterdir()
                if (item := self._listed(meta.name)) and item.uri.startswith(prefix)
            ),
            False,
        )

    def head(self, object_id: str) -> ObjectRef | None:
        if len(object_id) != 64 or any(c not in "0123456789abcdef" for c in object_id):
            return None
        item = self._listed(object_id)
        if not item:
            return None
        digest = hashlib.sha256()
        with self._path(object_id).open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return ObjectRef(
            item.backend,
            object_id,
            item.uri,
            None,
            item.size,
            digest.hexdigest(),
            item.packaging,
        )

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        item = self._listed(ref.object_id)
        if not item or item.uri != ref.uri or item.backend != ref.backend:
            raise StorageIntegrityError("unknown or inconsistent reference")
        _copy(self._path(ref.object_id), Path(local_path), ref.sha256)

    def delete(self, ref: ObjectRef) -> None:
        path = self._path(ref.object_id)
        (self.index / ref.object_id).unlink(missing_ok=True)
        path.unlink(missing_ok=True)

    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef:
        if expected_version is not None or object_id is not None:
            raise UnsupportedCapabilityError()
        with _temporary(self.root) as tmp:
            tmp.write_bytes(doc.to_json())
            return self.put_file(str(tmp), _manifest_uri(prefix, doc))


@dataclass
class FaultInjectingStorageBackend:
    backend: StorageBackend
    simulate_duplicate_names: bool = False
    simulate_pregenerated_id: bool = False
    incomplete_list: bool = False
    fail_next_uploads_rate_limit: int = 0
    auth_expired: bool = False
    abort_upload_at_bytes: int | None = None
    disk_full: bool = False
    upload_delay_s: float = 0
    timeout_after_commit: bool = False
    visible_uncommitted_blob: bool = False

    _aliases: dict[str, tuple[ObjectRef, ObjectRef]] = field(
        default_factory=dict, init=False
    )
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False)
    partial_upload: Path | None = field(default=None, init=False)

    def _response(self, ref: ObjectRef) -> ObjectRef:
        if self.timeout_after_commit:
            raise TimeoutError("lost commit response")
        return ref

    def _check(self) -> None:
        if self.auth_expired:
            raise StorageAuthExpiredError()

    def capabilities(self) -> StorageCapabilities:
        self._check()
        caps = self.backend.capabilities()
        return replace(
            caps,
            allows_duplicate_names=self.simulate_duplicate_names
            or caps.allows_duplicate_names,
            supports_pregenerated_id=self.simulate_pregenerated_id
            or caps.supports_pregenerated_id,
        )

    def pregenerate_id(self) -> str:
        self._check()
        return (
            uuid4().hex
            if self.simulate_pregenerated_id
            else self.backend.pregenerate_id()
        )

    def _fault(self, path: str, object_id: str | None, uri: str) -> None:
        if self.upload_delay_s:
            time.sleep(self.upload_delay_s)
        caps = self.capabilities()
        if object_id is not None:
            if not caps.supports_pregenerated_id:
                raise UnsupportedCapabilityError()
            if self.head(object_id):
                raise StorageConflictError()
        if self.disk_full:
            raise OSError(errno.ENOSPC, "disk full")
        if self.fail_next_uploads_rate_limit > 0:
            self.fail_next_uploads_rate_limit -= 1
            raise StorageRateLimitError()
        n = self.abort_upload_at_bytes
        if n is not None and n <= os.path.getsize(path):
            with (
                open(path, "rb") as src,
                tempfile.NamedTemporaryFile(
                    delete=False, dir=getattr(self.backend, "root", None)
                ) as out,
            ):
                self.partial_upload = Path(out.name)
                while n > 0 and (chunk := src.read(min(n, 1048576))):
                    out.write(chunk)
                    n -= len(chunk)
            if self.visible_uncommitted_blob:
                self.backend.put_file(str(self.partial_upload), uri)
            raise OSError("upload aborted")

    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef:
        with self._lock:
            self._fault(local_path, object_id, uri)
            if not (self.simulate_duplicate_names or self.simulate_pregenerated_id):
                return self._response(
                    self.backend.put_file(
                        local_path, uri, object_id=object_id, packaging=packaging
                    )
                )
            physical = uri + "." + uuid4().hex if self.simulate_duplicate_names else uri
            inner = self.backend.put_file(
                local_path,
                physical,
                object_id=None if self.simulate_pregenerated_id else object_id,
                packaging=packaging,
            )
            public = replace(inner, uri=uri, object_id=object_id or inner.object_id)
            self._aliases[public.object_id] = (public, inner)
            return self._response(public)

    def head(self, object_id: str) -> ObjectRef | None:
        self._check()
        if object_id in self._aliases:
            public, inner = self._aliases[object_id]
            current = self.backend.head(inner.object_id)
            return (
                replace(current, uri=public.uri, object_id=object_id)
                if current
                else None
            )
        return self.backend.head(object_id)

    def list(self, prefix: str) -> ListResult:
        self._check()
        with self._lock:
            result = self.backend.list(prefix)
            aliases = {
                inner.object_id: public for public, inner in self._aliases.values()
            }
            items = []
            for item in result.items:
                if item.object_id in aliases:
                    ref = aliases[item.object_id]
                    item = replace(item, uri=ref.uri, object_id=ref.object_id)
                if item.uri.startswith(prefix):
                    items.append(item)
            return ListResult(
                tuple(items), self.incomplete_list or result.incomplete_search
            )

    def get_file(self, ref: ObjectRef, local_path: str) -> None:
        self._check()
        if ref.object_id in self._aliases:
            public, inner = self._aliases[ref.object_id]
            if public.uri != ref.uri:
                raise StorageIntegrityError()
            ref = replace(inner, sha256=ref.sha256)
        self.backend.get_file(ref, local_path)

    def delete(self, ref: ObjectRef) -> None:
        self._check()
        with self._lock:
            self.backend.delete(self._aliases.get(ref.object_id, (ref, ref))[1])
            self._aliases.pop(ref.object_id, None)

    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef:
        if expected_version is not None and not self.capabilities().supports_cas:
            raise UnsupportedCapabilityError()
        with self._lock, tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "manifest.json"
            tmp.write_bytes(doc.to_json())
            if self.simulate_pregenerated_id and expected_version is None:
                return self.put_file(
                    str(tmp), _manifest_uri(prefix, doc), object_id=object_id
                )
            self._fault(str(tmp), object_id, _manifest_uri(prefix, doc))
            return self._response(
                self.backend.commit_manifest(
                    prefix, doc, expected_version=expected_version, object_id=object_id
                )
            )
