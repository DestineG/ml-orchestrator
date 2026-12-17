"""Shared content-addressed cache. Cached bytes are always untrusted."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from ml_orch.contracts.errors import StorageIntegrityError
from ml_orch.contracts.storage import ObjectRef
from ml_orch.contracts.workload import FileMutationFence

from .job_supervisor import acquire_lock, atomic_write

_DIGEST = re.compile("[0-9a-f]{64}")
_Index = dict[str, dict[str, float]]


@contextmanager
def _download_lock(path: Path) -> Iterator[None]:
    # Windows LK_LOCK gives up after ten seconds, well before large inputs finish.
    if sys.platform != "win32":
        with acquire_lock(path, wait=True):
            yield
        return
    import msvcrt

    with path.open("a+b") as handle:
        handle.seek(0)
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno != errno.EACCES:
                    raise
                time.sleep(0.05)
        yield


def _unlink(path: Path) -> None:
    if (
        os.name == "nt"
        and path.exists()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
    ):
        path.chmod(0o600)
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        if os.name != "nt" or path.lstat().st_nlink == 1:
            raise
        # Never make another owner's read-only hardlink writable.
        path.rename(path.with_name(".quarantine-" + uuid4().hex))


def _verify(src: BinaryIO, ref: ObjectRef) -> FileMutationFence:
    src.seek(0)
    if os.fstat(src.fileno()).st_nlink != 1:
        raise StorageIntegrityError("linked input")
    fence = FileMutationFence.capture_fd(src.fileno())
    digest = hashlib.sha256()
    copied = 0
    while chunk := src.read(1 << 20):
        digest.update(chunk)
        copied += len(chunk)
    fence.assert_unchanged_fd(src.fileno())
    if copied != ref.size or digest.hexdigest() != ref.sha256:
        raise StorageIntegrityError("input digest mismatch")
    return fence


def _consume(
    src: BinaryIO, fence: FileMutationFence, consume: Callable[[BinaryIO], None]
) -> None:
    src.seek(0)
    consume(src)
    fence.assert_unchanged_fd(src.fileno())


def verify_download(
    path: Path, ref: ObjectRef, consume: Callable[[BinaryIO], None] | None = None
) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise StorageIntegrityError("invalid downloaded object")
    with path.open("rb") as src:
        fence = _verify(src, ref)
        if consume:
            _consume(src, fence, consume)


class InputCache:
    def __init__(
        self,
        cache_dir: Path,
        max_bytes: int | None = None,
        min_free_bytes: int | None = None,
        *,
        pinned_digests: AbstractSet[str] = frozenset(),
    ):
        self.root = Path(cache_dir)
        self.tmp = self.root / "tmp"
        self.objects = self.root / "objects"
        self.index = self.root / "index.json"
        self.lock = self.root / ".cache.lock"
        self.pinned_digests = pinned_digests
        self.max_bytes = 0
        self.min_free_bytes = 0
        if max_bytes == 0:
            return
        try:
            for folder in (self.root, self.objects, self.tmp):
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                if folder.is_symlink():
                    return
            if os.name == "posix":
                self.root.chmod(0o700)
            total = shutil.disk_usage(self.root).total
            self.min_free_bytes = (
                max(2 << 30, int(total * 0.10))
                if min_free_bytes is None
                else min_free_bytes
            )
            self.max_bytes = (
                min(16 << 30, int(total * 0.15)) if max_bytes is None else max_bytes
            )
            for path in self.tmp.iterdir():
                with suppress(OSError):
                    if (
                        not path.name.endswith(".lock")
                        and path.lstat().st_mtime < time.time() - 3600
                    ):
                        _unlink(path)
        except OSError:
            self.max_bytes = 0

    @classmethod
    def from_env(cls) -> InputCache | None:
        folder = os.getenv("ML_ORCH_CACHE_DIR")
        if not folder:
            return None

        def limit(key: str) -> int | None:
            value = os.getenv("ML_ORCH_CACHE_" + key)
            return int(value) if value else None

        return cls(Path(folder), limit("MAX_BYTES"), limit("MIN_FREE_BYTES"))

    def _path(self, key: str) -> Path:
        if not _DIGEST.fullmatch(key):
            raise StorageIntegrityError("invalid digest")
        folder = self.objects / key[:2]
        if folder.is_symlink() or self.objects.is_symlink():
            raise OSError("unsafe cache path")
        return folder / key

    def _save(self, index: _Index) -> None:
        atomic_write(self.index, json.dumps(index).encode())

    def _load(self) -> _Index:
        try:
            if not stat.S_ISREG(self.index.lstat().st_mode):
                raise ValueError("unsafe index")
            index: _Index = json.loads(self.index.read_bytes())
            if isinstance(index, dict) and all(
                _DIGEST.fullmatch(k)
                and isinstance(v, dict)
                and type(v.get("size")) is int
                and v["size"] >= 0
                and math.isfinite(v["last_used_s"])
                for k, v in index.items()
            ):
                size = len(index)
                for key in tuple(index):
                    with suppress(OSError):
                        path = self._path(key)
                        if path.lstat().st_nlink != 1:
                            index.pop(key)
                            _unlink(path)
                if len(index) != size:
                    self._save(index)
                return index
        except (
            FileNotFoundError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ):
            pass
        index = {}
        for path in self.objects.glob("*/*"):
            with suppress(OSError):
                if _DIGEST.fullmatch(path.name) and path == self._path(path.name):
                    st = path.lstat()
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                        _unlink(path)
                        continue
                    index[path.name] = {"size": st.st_size, "last_used_s": st.st_mtime}
        self._save(index)
        return index

    def _hit(self, ref: ObjectRef, out: BinaryIO) -> FileMutationFence | None:
        key = ref.sha256
        opened = None
        try:
            with ExitStack() as files:
                with acquire_lock(self.lock, wait=True):
                    path = self._path(key)
                    index = self._load()
                    if key not in index and not path.is_symlink():
                        return None
                    if not stat.S_ISREG(path.lstat().st_mode):
                        raise OSError("unsafe object")
                    flags = (
                        os.O_RDONLY
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_BINARY", 0)
                        | getattr(os, "O_NONBLOCK", 0)
                    )
                    src = files.enter_context(os.fdopen(os.open(path, flags), "rb"))
                    opened = os.fstat(src.fileno())
                    if (
                        opened.st_nlink != 1
                        or not stat.S_ISREG(opened.st_mode)
                        or opened.st_size != ref.size
                    ):
                        raise OSError("invalid cache object")
                    index[key]["last_used_s"] = time.time()
                    self._save(index)
                source_fence = FileMutationFence.capture_fd(src.fileno())
                shutil.copyfileobj(src, out, 1 << 20)
                out.flush()
                source_fence.assert_unchanged_fd(src.fileno())
                return _verify(out, ref)
        except (StorageIntegrityError, OSError):
            out.seek(0)
            out.truncate()
            with suppress(OSError), acquire_lock(self.lock, wait=True):
                path = self._path(key)
                if opened is None or os.path.samestat(path.lstat(), opened):
                    _unlink(path)
                    index = self._load()
                    index.pop(key, None)
                    self._save(index)
            return None

    def _room(self, ref: ObjectRef, *, staged: bool) -> bool:
        index = self._load()
        size = sum(v["size"] for v in index.values())
        needed = self.min_free_bytes + (0 if staged else ref.size)

        def fits() -> bool:
            return (
                size + ref.size <= self.max_bytes
                and shutil.disk_usage(self.root).free >= needed
            )

        previous = len(index)
        for key in sorted(index, key=lambda k: index[k]["last_used_s"]):
            if fits():
                break
            if key in self.pinned_digests:
                continue
            _unlink(self._path(key))
            size -= index.pop(key)["size"]
        if len(index) != previous:
            self._save(index)
        return fits()

    def _install(self, ref: ObjectRef, source: Path) -> None:
        tmp = self.tmp / f"{ref.sha256}.{os.getpid()}.{uuid4().hex}"
        try:
            with acquire_lock(self.lock, wait=True):
                if not self._room(ref, staged=False):
                    return
            with tmp.open("xb") as out, source.open("rb") as src:
                if os.fstat(src.fileno()).st_nlink != 1:
                    return
                shutil.copyfileobj(src, out, 1 << 20)
                out.flush()
                if os.fstat(out.fileno()).st_nlink != 1:
                    return
                os.fsync(out.fileno())
                if hasattr(os, "fchmod"):
                    os.fchmod(out.fileno(), 0o444)
            with acquire_lock(self.lock, wait=True):
                if not self._room(ref, staged=True):
                    return
                path = self._path(ref.sha256)
                path.parent.mkdir(mode=0o700, exist_ok=True)
                index = self._load()
                if tmp.lstat().st_nlink != 1:
                    return
                os.replace(tmp, path)
                if path.lstat().st_nlink != 1:
                    _unlink(path)
                    return
                index[ref.sha256] = {"size": ref.size, "last_used_s": time.time()}
                try:
                    self._save(index)
                except OSError:
                    _unlink(path)
                    raise
        finally:
            _unlink(tmp)

    def materialize(
        self,
        ref: ObjectRef,
        dest: Path,
        fetch: Callable[[Path], None],
        *,
        consume: Callable[[BinaryIO], None] | None = None,
    ) -> None:
        if not _DIGEST.fullmatch(ref.sha256):
            raise StorageIntegrityError("invalid digest")
        stage = dest.parent / (".input-" + uuid4().hex)
        eligible = self.max_bytes > 0 and ref.size <= self.max_bytes
        with ExitStack() as locks:
            if eligible:
                flags = (
                    os.O_CREAT
                    | os.O_EXCL
                    | os.O_RDWR
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_BINARY", 0)
                )
                fd = os.open(stage, flags, 0o600)
                locks.callback(stage.unlink, missing_ok=True)
                with os.fdopen(fd, "w+b") as out:
                    if os.fstat(fd).st_nlink != 1:
                        raise StorageIntegrityError("linked stage")
                    fence = self._hit(ref, out)
                    if fence is None:
                        try:
                            locks.enter_context(
                                _download_lock(self.tmp / (ref.sha256 + ".dl.lock"))
                            )
                        except OSError:
                            eligible = False
                        if eligible:
                            fence = self._hit(ref, out)
                    if fence and not os.path.samestat(stage.lstat(), os.fstat(fd)):
                        raise StorageIntegrityError("replaced stage")
                    if fence and consume:
                        _consume(out, fence, consume)
                        return
                if fence:
                    os.replace(stage, dest)
                    return
                stage.unlink()
            else:
                locks.callback(stage.unlink, missing_ok=True)
            fetch(stage)
            verify_download(stage, ref, consume)
            if eligible:
                with suppress(OSError):
                    self._install(ref, stage)
            if not consume:
                os.replace(stage, dest)
