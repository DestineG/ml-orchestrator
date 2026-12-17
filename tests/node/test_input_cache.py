import errno
import hashlib
import json
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.errors import PathSecurityError, StorageIntegrityError
from ml_orch.contracts.storage import DownloadRequest, ObjectRef, StorageProxyPolicy
from ml_orch.contracts.workload import FileMutationFence
from ml_orch.node.input_cache import InputCache
from ml_orch.node.job_supervisor import acquire_lock
from ml_orch.node.storage_proxy import StorageProxyCore
from ml_orch.providers.storage.local_dir import LocalDirBackend


def reference(data: bytes) -> ObjectRef:
    return ObjectRef(
        "local_dir", "id", "inputs/a", None, len(data), hashlib.sha256(data).hexdigest()
    )


def populate(cache: InputCache, dest: Path, data: bytes) -> Path:
    ref = reference(data)

    def fetch(path: Path) -> None:
        with acquire_lock(cache.lock):
            path.write_bytes(data)

    cache.materialize(ref, dest, fetch)
    assert dest.read_bytes() == data
    return cache.objects / ref.sha256[:2] / ref.sha256


def test_lru_pin_and_quota(tmp_path: Path) -> None:
    cache = InputCache(tmp_path / "cache", 6, 0)
    dest = tmp_path / "dest"
    a, b, c = (populate(cache, dest, x) for x in (b"aa", b"bb", b"cc"))
    cache.pinned_digests = {a.name}
    populate(cache, dest, b"bb")
    d = populate(cache, dest, b"dd")
    assert a.exists() and b.exists() and d.exists() and not c.exists()
    assert not populate(cache, dest, b"too big").exists()
    cache.index.write_text("{")
    populate(cache, dest, b"dd")
    assert set(json.loads(cache.index.read_bytes())) == {a.name, b.name, d.name}
    cache.min_free_bytes = 1 << 62
    assert not populate(cache, dest, b"no").exists()
    assert a.exists()


@pytest.mark.parametrize("tamper", ["symlink", "write", "during", "size"])
def test_corruption(
    tmp_path: Path, tamper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    dest = tmp_path / "dest"
    data = b"x" * (2 << 20)
    ref = reference(data)
    obj = populate(cache, dest, data)
    assert not obj.samefile(dest)
    if os.name == "posix":
        assert obj.stat().st_mode & 0o777 == 0o444
    obj.chmod(0o600)
    if tamper == "symlink":
        obj.unlink()
        try:
            obj.symlink_to(dest)
        except OSError:
            pytest.skip("requires symlink privilege")
    elif tamper == "during":
        check = FileMutationFence.assert_unchanged_fd

        def change(self: FileMutationFence, fd: int) -> None:
            if obj.exists() and os.path.samestat(obj.stat(), os.fstat(fd)):
                with acquire_lock(cache.lock):
                    obj.write_bytes(b"!")
            check(self, fd)

        monkeypatch.setattr(FileMutationFence, "assert_unchanged_fd", change)
    else:
        obj.write_bytes(b"?" * (ref.size if tamper == "write" else 1))
    calls = []

    def fetch(path: Path) -> None:
        calls.append(path)
        path.write_bytes(data)

    cache.materialize(ref, dest, fetch)
    assert len(calls) == 1 and dest.read_bytes() == data and not obj.is_symlink()
    assert not list(tmp_path.glob(".input-*"))


def test_corrupt_backend_and_full_cache(tmp_path: Path) -> None:
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    dest = tmp_path / "dest"
    with pytest.raises(StorageIntegrityError):
        cache.materialize(reference(b"a"), dest, lambda p: p.touch())
    assert not dest.exists()
    with patch(
        "ml_orch.node.input_cache.shutil.copyfileobj",
        side_effect=OSError(errno.ENOSPC, "full"),
    ):
        assert not populate(cache, dest, b"a").exists()
    assert all(p.suffix == ".lock" for p in cache.tmp.iterdir())


@pytest.mark.parametrize("archive", [False, True])
def test_proxy_identity_and_raw_tar(tmp_path: Path, archive: bool) -> None:
    backend = LocalDirBackend(tmp_path / "store")
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    policy = StorageProxyPolicy("local_dir", "a", (str(tmp_path),), "out", ("inputs",))
    proxy = StorageProxyCore(backend, policy, input_cache=cache)
    src = tmp_path / "file"
    src.write_bytes(b"hello")
    if archive:
        with tarfile.open(tmp_path / "archive", "w") as t:
            t.add(src, arcname="file")
        src = tmp_path / "archive"
    ref = backend.put_file(
        str(src),
        "inputs/test",
        packaging=ObjectPackaging.TAR if archive else ObjectPackaging.FILE,
    )
    obj = cache.objects / ref.sha256[:2] / ref.sha256
    with (
        patch.object(backend, "get_file", wraps=backend.get_file) as get,
        patch.object(backend, "head", wraps=backend.head) as head,
    ):
        for i in range(3):
            if i == 2:
                obj.chmod(0o600)
                obj.write_bytes(b"x" * ref.size)
            dest = tmp_path / str(i)
            proxy.download(DownloadRequest(ref, str(dest)))
            assert (dest / "file" if archive else dest).read_bytes() == b"hello"
            assert obj.read_bytes() == src.read_bytes()
            assert get.call_count == (2 if i == 2 else 1)
        assert head.call_count >= 3
        with pytest.raises(StorageIntegrityError):
            proxy.download(
                DownloadRequest(replace(ref, size=ref.size + 1), str(tmp_path / "bad"))
            )
        proxy.policy = replace(policy, remote_read_prefixes=())
        with pytest.raises(PathSecurityError):
            proxy.download(DownloadRequest(ref, str(tmp_path / "bad")))
        assert get.call_count == 2


def _download(root: Path, name: str) -> bytes:
    data = b"shared"

    def fetch(path: Path) -> None:
        with (root / "calls").open("ab") as out:
            out.write(b"x")
        time.sleep(0.25)
        path.write_bytes(data)

    cache = InputCache(root / "cache", min_free_bytes=0)
    cache.materialize(reference(data), root / name, fetch)
    return (root / name).read_bytes()


def test_process_dedup(tmp_path: Path) -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(_download, [tmp_path] * 2, ["a", "b"])) == [b"shared"] * 2
    assert (tmp_path / "calls").read_bytes() == b"x"


@pytest.mark.parametrize("rebuild", [True, False])
def test_hardlink_quarantined(tmp_path: Path, rebuild: bool) -> None:
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    dest = tmp_path / "dest"
    obj = populate(cache, dest, b"safe")
    outside = tmp_path / "outside"
    outside.hardlink_to(obj)
    if rebuild:
        cache.index.write_text("{")
    calls = []

    def fetch(path: Path) -> None:
        calls.append(path)
        path.write_bytes(b"safe")

    cache.materialize(reference(b"safe"), dest, fetch)
    assert len(calls) == 1 and outside.read_bytes() == b"safe"
    assert obj.stat().st_nlink == 1 and not outside.samefile(obj)


def test_rebuild_skips_unreadable_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    bad, good = (populate(cache, tmp_path / "dest", data) for data in (b"bad", b"good"))
    cache.index.unlink()
    original = cache._path

    def inaccessible(key: str) -> Path:
        if key == bad.name:
            raise OSError()
        return original(key)

    monkeypatch.setattr(cache, "_path", inaccessible)
    assert set(cache._load()) == {good.name}


def test_tar_hit_uses_verified_descriptor(tmp_path: Path) -> None:
    backend = LocalDirBackend(tmp_path / "store")
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    policy = StorageProxyPolicy("local_dir", "a", (str(tmp_path),), "out", ("inputs",))
    proxy = StorageProxyCore(backend, policy, input_cache=cache)
    src = tmp_path / "src"
    src.write_bytes(b"payload")
    archive = tmp_path / "archive"
    with tarfile.open(archive, "w") as tar:
        tar.add(src, arcname="src")
    ref = backend.put_file(str(archive), "inputs/a", packaging=ObjectPackaging.TAR)
    proxy.download(DownloadRequest(ref, str(tmp_path / "one")))
    verified: list[int] = []
    check = FileMutationFence.assert_unchanged_fd

    def record(self: FileMutationFence, fd: int) -> None:
        check(self, fd)
        verified.append(fd)

    with (
        patch.object(FileMutationFence, "assert_unchanged_fd", record),
        patch.object(tarfile, "open", wraps=tarfile.open) as opened,
        patch.object(backend, "get_file", side_effect=AssertionError),
    ):
        proxy.download(DownloadRequest(ref, str(tmp_path / "two")))
        assert opened.call_args.kwargs["fileobj"].closed
        assert len(verified) >= 3 and verified[-1] == verified[-2]
    assert (tmp_path / "two" / "src").read_bytes() == b"payload"


@pytest.mark.parametrize(
    "uri", ["checkpoints/a", "manifests/a", "manifest.1", "inputs/resume"]
)
def test_proxy_cache_exclusions(tmp_path: Path, uri: str) -> None:
    from .test_runtime import setup_job

    proxy, backend, req = setup_job(tmp_path)
    proxy.input_cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    proxy.policy = replace(proxy.policy, remote_read_prefixes=(uri,))
    ref = backend.put_file(str(tmp_path / "train.py"), uri)
    proxy.bind_attempt(
        replace(req.body, resume_from=ref if uri == "inputs/resume" else None), tmp_path
    )
    with patch.object(proxy.input_cache, "materialize", side_effect=AssertionError):
        proxy.download(DownloadRequest(ref, str(tmp_path / "out")))
    assert (tmp_path / "out").read_bytes() == (tmp_path / "train.py").read_bytes()


def test_mutation_during_tar_extraction_rejects_tree(tmp_path: Path) -> None:
    from typing import BinaryIO

    from ml_orch.node import storage_proxy

    backend = LocalDirBackend(tmp_path / "store")
    cache = InputCache(tmp_path / "cache", min_free_bytes=0)
    policy = StorageProxyPolicy("local_dir", "a", (str(tmp_path),), "out", ("inputs",))
    proxy = StorageProxyCore(backend, policy, input_cache=cache)
    archive = tmp_path / "archive"
    with tarfile.open(archive, "w"):
        pass
    ref = backend.put_file(str(archive), "inputs/a", packaging=ObjectPackaging.TAR)
    proxy.download(DownloadRequest(ref, str(tmp_path / "one")))
    original = storage_proxy._extract

    def mutate(src: BinaryIO, dest: Path) -> None:
        original(src, dest)
        os.ftruncate(src.fileno(), 0)

    with (
        patch.object(storage_proxy, "_extract", mutate),
        pytest.raises(StorageIntegrityError),
    ):
        proxy.download(DownloadRequest(ref, str(tmp_path / "two")))
    assert not (tmp_path / "two").exists()
