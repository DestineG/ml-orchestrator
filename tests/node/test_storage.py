from __future__ import annotations

import errno
import os
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from ml_orch.contracts.enums import ManifestKind, ObjectPackaging, StorageVisibility
from ml_orch.contracts.errors import (
    MlOrchError,
    PathSecurityError,
    StorageAuthExpiredError,
    StorageConflictError,
    StorageIntegrityError,
    StorageRateLimitError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.storage import (
    CommitManifestRequest,
    DownloadRequest,
    ManifestDocument,
    ObjectRef,
    StorageBackend,
    StorageProxyClient,
    StorageProxyPolicy,
    UploadRequest,
)
from ml_orch.node.storage_proxy import (
    InProcessStorageProxy,
    StorageProxyCore,
    UnixSocketStorageProxyClient,
    UnixSocketStorageProxyServer,
)
from ml_orch.providers.storage.local_dir import (
    FaultInjectingStorageBackend,
    LocalDirBackend,
)

DOC = ManifestDocument(
    "t",
    "a",
    1,
    "l",
    0,
    ManifestKind.TERMINAL_STOPPED,
    "0" * 64,
    1,
    stopped_before_launch=True,
)


def proxy(tmp: Path, backend: StorageBackend) -> StorageProxyCore:
    return StorageProxyCore(
        backend, StorageProxyPolicy("local_dir", "a", (str(tmp),), "p", ("p",))
    )


def test_local(tmp_path: Path) -> None:
    b = LocalDirBackend(tmp_path / "root", StorageVisibility.SHARED_FILESYSTEM)
    path = tmp_path / "input"
    path.write_bytes(b"hello")
    ref = b.put_file(str(path), "track://t/foo")
    assert b.head(ref.object_id) == ref
    assert b.list("track://").items[0].sha256 is None
    assert not Path(ref.object_id).is_absolute()
    (b.root / ref.object_id).write_bytes(b"corrupt")
    with pytest.raises(StorageIntegrityError):
        b.get_file(ref, str(path))
    assert path.read_bytes() == b"hello"
    for call in (
        b.pregenerate_id,
        lambda: b.put_file(str(path), "p", object_id="1"),
        lambda: b.commit_manifest("p", DOC, object_id="1"),
        lambda: b.commit_manifest("p", DOC, expected_version="1"),
    ):
        with pytest.raises(UnsupportedCapabilityError):
            call()
    manifest = b.commit_manifest("p", DOC)
    assert (b.root / manifest.object_id).read_bytes() == DOC.to_json()
    assert manifest != b.commit_manifest("p", DOC)
    b.delete(ref)
    assert b.head(ref.object_id) is None


def test_faults(tmp_path: Path) -> None:
    b = FaultInjectingStorageBackend(
        LocalDirBackend(tmp_path / "store"), True, True, True, 1
    )
    path = tmp_path / "src"
    path.write_bytes(b"abcdefgh")
    with pytest.raises(StorageRateLimitError):
        b.put_file(str(path), "p")
    b.abort_upload_at_bytes = 4
    with pytest.raises(OSError):
        b.put_file(str(path), "p")
    assert b.partial_upload and b.partial_upload.read_bytes() == b"abcd"
    assert not b.list("").items and b.list("").incomplete_search
    b.abort_upload_at_bytes = None
    b.disk_full = True
    with pytest.raises(OSError) as exc:
        b.commit_manifest("p", DOC)
    assert exc.value.errno == errno.ENOSPC
    b.disk_full = False
    assert b.put_file(str(path), "p") != b.put_file(str(path), "p")
    assert len(b.list("p").items) == 2
    errors: list[MlOrchError] = []
    core = proxy(tmp_path, b)
    core.on_fatal_storage_error = errors.append
    b.auth_expired = True
    with pytest.raises(StorageAuthExpiredError):
        core.pregenerate_id()
    assert isinstance(errors[0], StorageAuthExpiredError)
    b.auth_expired = False
    core.failure_tolerance_s = 0
    b.fail_next_uploads_rate_limit = 1
    with pytest.raises(StorageRateLimitError):
        core.upload(UploadRequest(str(path), "p/f"))
    assert isinstance(errors[1], StorageRateLimitError)


def test_read_identity(tmp_path: Path) -> None:
    backend = LocalDirBackend(tmp_path / "store")
    source = tmp_path / "src"
    source.write_bytes(b"input")
    ref = backend.put_file(str(source), "private/a")
    client = proxy(tmp_path, backend)
    dest = tmp_path / "copy"
    with pytest.raises(PathSecurityError):
        client.download(DownloadRequest(replace(ref, uri="p/forged"), str(dest)))
    policy = replace(client.policy, allowed_read_object_ids=(ref.object_id,))
    StorageProxyCore(backend, policy).download(DownloadRequest(ref, str(dest)))
    assert dest.read_bytes() == source.read_bytes()


def exercise(client: StorageProxyClient, tmp: Path) -> None:
    path = tmp / "src"
    path.write_bytes(b"abc")
    request = UploadRequest(str(path), "p/file", client.pregenerate_id())
    ref = client.upload(request).ref
    assert client.upload(request).ref == ref
    client.download(DownloadRequest(ref, str(tmp / "copy")))
    assert (tmp / "copy").read_bytes() == b"abc"
    path.write_bytes(b"xyz")
    with pytest.raises(StorageConflictError):
        client.upload(request)
    manifest = CommitManifestRequest("p", DOC, object_id=client.pregenerate_id())
    assert client.commit_manifest(manifest) == client.commit_manifest(manifest)
    for uri in ("px/b", "p/../x", "p/%2e%2e/x", "p\\x"):
        with pytest.raises(PathSecurityError):
            client.upload(UploadRequest(str(path), uri))
    with pytest.raises(PathSecurityError):
        client.download(DownloadRequest(ref, str(tmp.parent / "outside")))
    with pytest.raises(PathSecurityError):
        client.download(DownloadRequest(replace(ref, uri="px/b"), str(path)))
    with pytest.raises(PathSecurityError):
        client.commit_manifest(replace(manifest, prefix="px"))


def test_direct(tmp_path: Path) -> None:
    b = FaultInjectingStorageBackend(LocalDirBackend(tmp_path / "store"), True, True)
    exercise(InProcessStorageProxy(proxy(tmp_path, b)), tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX")
def test_uds(tmp_path: Path) -> None:
    b = FaultInjectingStorageBackend(LocalDirBackend(tmp_path / "store"), True, True)
    with UnixSocketStorageProxyServer(tmp_path / "socket", proxy(tmp_path, b)):
        exercise(UnixSocketStorageProxyClient(tmp_path / "socket"), tmp_path)


@pytest.mark.parametrize("directory", [True, False])
def test_mutation(tmp_path: Path, directory: bool) -> None:
    root = tmp_path / "ckpt.1.pt"
    if directory:
        root.mkdir()
        (root / ".READY").touch()
    member = root / "file" if directory else root
    member.write_bytes(b"before")

    class Mutator(LocalDirBackend):
        def put_file(
            self,
            local_path: str,
            uri: str,
            *,
            object_id: str | None = None,
            packaging: ObjectPackaging = ObjectPackaging.FILE,
        ) -> ObjectRef:
            member.write_bytes(b"changed")
            return super().put_file(
                local_path, uri, object_id=object_id, packaging=packaging
            )

    backend = Mutator(tmp_path / "store")
    with pytest.raises(StorageIntegrityError):
        proxy(tmp_path, backend).upload(
            UploadRequest(
                str(root),
                "p/object",
                packaging=ObjectPackaging.TAR if directory else ObjectPackaging.FILE,
            )
        )
    assert not backend.list("").items


def test_tar(tmp_path: Path) -> None:
    b = LocalDirBackend(tmp_path / "store")
    client = proxy(tmp_path, b)
    root = tmp_path / "ckpt.2"
    root.mkdir()
    (root / "sub").mkdir()
    (root / "sub" / "w").write_bytes(b"weights")
    req = UploadRequest(str(root), "p/obj", packaging=ObjectPackaging.TAR)
    with pytest.raises(ValueError):
        client.upload(req)
    (root / ".READY").touch()
    ref = client.upload(req).ref
    assert ref == client.upload(req).ref == b.head(ref.object_id)
    client.download(DownloadRequest(ref, str(tmp_path / "dest")))
    assert (tmp_path / "dest" / "sub" / "w").read_bytes() == b"weights"


@pytest.mark.skipif(os.name != "posix", reason="symlink privileges")
def test_symlinks(tmp_path: Path) -> None:
    client = proxy(tmp_path, LocalDirBackend(tmp_path / "store"))
    root = tmp_path / "ckpt.1"
    root.mkdir()
    (root / ".READY").touch()
    link = root / "link"
    link.symlink_to(root / ".READY")
    with pytest.raises(PathSecurityError):
        client.upload(UploadRequest(str(root), "p/a", packaging=ObjectPackaging.TAR))
    with pytest.raises(PathSecurityError):
        client.upload(UploadRequest(str(link), "p/a"))
    link.unlink()
    link.symlink_to(tmp_path.parent)
    with pytest.raises(PathSecurityError):
        client.upload(UploadRequest(str(link / "x"), "p/a"))


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("../bad", tarfile.REGTYPE),
        ("/bad", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("link", tarfile.LNKTYPE),
    ],
)
def test_bad_tar(tmp_path: Path, name: str, kind: bytes) -> None:
    path = tmp_path / "bad.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo(name)
        member.type = kind
        archive.addfile(member)
    b = LocalDirBackend(tmp_path / "store")
    ref = b.put_file(str(path), "p/bad")
    with pytest.raises(PathSecurityError):
        proxy(tmp_path, b).download(DownloadRequest(ref, str(tmp_path / "dest")))
    assert not (tmp_path / "dest").exists()
