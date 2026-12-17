"""Supply an isolated backend and optionally an out-of-band corruption hook."""

import hashlib
import tarfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from ml_orch.contracts.enums import ManifestKind, ObjectPackaging
from ml_orch.contracts.errors import (
    StorageConflictError,
    StorageIntegrityError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.storage import (
    ListedObject,
    ManifestDocument,
    ObjectRef,
    StorageBackend,
)


def run_storage_backend_contract(
    factory: Callable[[], StorageBackend],
    *,
    corrupt: Callable[[ObjectRef], None] | None = None,
) -> None:
    store = factory()
    caps = store.capabilities()
    prefix = "contract/" + uuid4().hex
    with TemporaryDirectory() as folder:
        root = Path(folder)
        file, tar = root / "payload.bin", root / "bundle.tar"
        file.write_bytes(
            bytes(range(256)) * (1200 if caps.supports_resumable_upload else 300)
        )
        with tarfile.open(tar, "w") as archive:
            archive.add(file, arcname=file.name)
        dest = root / "download"
        refs = []
        for path, packaging in [
            (file, ObjectPackaging.FILE),
            (tar, ObjectPackaging.TAR),
        ]:
            uri = prefix + "/" + path.name
            key = store.pregenerate_id() if caps.supports_pregenerated_id else None
            ref = store.put_file(str(path), uri, object_id=key, packaging=packaging)
            refs.append(ref)
            assert ref.backend == caps.backend_name and ref.uri == uri
            assert ref.packaging is packaging
            assert ref.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
            assert ref.size == path.stat().st_size
            assert store.head(ref.object_id) == ref
            store.get_file(ref, str(dest))
            assert dest.read_bytes() == path.read_bytes()
            if key is not None:
                assert ref.object_id == key
                with pytest.raises(StorageConflictError) as conflict:
                    store.put_file(str(path), uri, object_id=key, packaging=packaging)
                assert conflict.value.http_status == 409
                assert store.head(key) == ref
                other = tar if path == file else file
                with pytest.raises(StorageConflictError) as mismatch:
                    store.put_file(str(other), uri, object_id=key, packaging=packaging)
                assert mismatch.value.http_status == 409
                assert store.head(key) == ref
        if caps.allows_duplicate_names:
            duplicates = [
                store.put_file(
                    str(file), prefix + "/duplicate", packaging=ObjectPackaging.FILE
                )
                for _ in range(2)
            ]
            assert duplicates[0].object_id != duplicates[1].object_id
            assert {r.object_id for r in duplicates} == {
                r.object_id
                for r in store.list(prefix + "/duplicate").require_complete()
            }
            refs.extend(duplicates)
        items = store.list(prefix + "/").require_complete()
        assert all(isinstance(i, ListedObject) for i in items)
        assert {i.object_id for i in items} == {r.object_id for r in refs}
        assert not store.list(prefix + "/missing").require_complete()
        doc = ManifestDocument(
            "t",
            "a",
            1,
            "l",
            0,
            ManifestKind.CHECKPOINT,
            "a" * 64,
            1,
            checkpoint_ref=refs[0],
        )
        if not caps.supports_pregenerated_id:
            with pytest.raises(UnsupportedCapabilityError):
                store.pregenerate_id()
            with pytest.raises(UnsupportedCapabilityError):
                store.put_file(str(file), prefix + "/other", object_id="id")
            with pytest.raises(UnsupportedCapabilityError):
                store.commit_manifest(prefix, doc, object_id="id")
        if not caps.supports_cas:
            with pytest.raises(UnsupportedCapabilityError):
                store.commit_manifest(prefix, doc, expected_version="1")
        key = store.pregenerate_id() if caps.supports_pregenerated_id else None
        first = store.commit_manifest(prefix, doc, object_id=key)
        if key is not None:
            assert first.object_id == key
            with pytest.raises(StorageConflictError) as replay:
                store.commit_manifest(prefix, doc, object_id=key)
            assert replay.value.http_status == 409
            with pytest.raises(StorageConflictError):
                store.commit_manifest(
                    prefix, replace(doc, created_at_s=2), object_id=key
                )
            assert store.head(key) == first
        second = store.commit_manifest(prefix, replace(doc, seq=1))
        assert second.object_id != first.object_id
        assert store.head(first.object_id) == first
        store.get_file(first, str(dest))
        assert ManifestDocument.from_json(dest.read_bytes()) == doc
        victim = refs[1]
        if corrupt:
            corrupt(victim)
        else:
            victim = replace(victim, sha256="0" * 64)
        with pytest.raises(StorageIntegrityError):
            store.get_file(victim, str(dest))
        for obj in (first, second, *refs):
            store.delete(obj)
            assert store.head(obj.object_id) is None
        assert not store.list(prefix + "/").require_complete()
