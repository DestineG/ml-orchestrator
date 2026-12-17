from dataclasses import replace
from pathlib import Path

import pytest

from ml_orch.contracts.errors import MlOrchError, UnsupportedCapabilityError
from ml_orch.contracts.storage import (
    ObjectRef,
    StorageBackend,
    StorageCapabilities,
    StorageProxyPolicy,
)
from ml_orch.node.storage_proxy import InProcessStorageProxy, StorageProxyCore
from ml_orch.providers.storage.local_dir import (
    FaultInjectingStorageBackend,
    LocalDirBackend,
)

from .storage_contract import run_storage_backend_contract


@pytest.mark.parametrize("drive", [False, True], ids=["local", "drive-emulation"])
def test_storage(tmp_path: Path, drive: bool) -> None:
    local = LocalDirBackend(tmp_path)

    def factory() -> StorageBackend:
        if drive:
            return FaultInjectingStorageBackend(
                local, simulate_duplicate_names=True, simulate_pregenerated_id=True
            )
        return local

    def corrupt(ref: ObjectRef) -> None:
        (physical,) = local.list(ref.uri).require_complete()
        (tmp_path / physical.object_id).write_bytes(b"x" * ref.size)

    run_storage_backend_contract(factory, corrupt=corrupt)


def test_resumable(tmp_path: Path) -> None:
    class Resumable(LocalDirBackend):
        def capabilities(self) -> StorageCapabilities:
            return replace(super().capabilities(), supports_resumable_upload=True)

    run_storage_backend_contract(lambda: Resumable(tmp_path))


def test_capabilities(tmp_path: Path) -> None:
    errors: list[MlOrchError] = []
    store = LocalDirBackend(tmp_path)
    policy = StorageProxyPolicy("local_dir", "a", (str(tmp_path),), "p")
    client = InProcessStorageProxy(
        StorageProxyCore(
            store, policy, on_fatal_storage_error=errors.append, failure_tolerance_s=0
        )
    )
    assert client.capabilities() == store.capabilities()
    with pytest.raises(UnsupportedCapabilityError):
        client.pregenerate_id()
    assert not errors
