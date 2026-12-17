from pathlib import Path

import pytest

from ml_orch.contracts.storage import ObjectRef, StorageBackend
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
