"""Discover adapters without importing third-party plugins at module import."""

from collections.abc import Callable
from importlib import metadata
from typing import Any

from .compute.colab import ColabProvider
from .compute.lab_ssh import LabSSHProvider
from .compute.mock import MockComputeProvider
from .storage.gdrive import GoogleDriveBackend
from .storage.lan_http import LanHttpStorageBackend
from .storage.local_dir import LocalDirBackend

Factory = Callable[..., Any]
COMPUTE_PROVIDERS: dict[str, Factory] = {
    "colab": ColabProvider,
    "lab_ssh": LabSSHProvider,
    "mock": MockComputeProvider,
}
STORAGE_BACKENDS: dict[str, Factory] = {
    "gdrive": GoogleDriveBackend,
    "lan_http": LanHttpStorageBackend,
    "local_dir": LocalDirBackend,
}


def _discover(group: str, builtins: dict[str, Factory]) -> dict[str, Factory]:
    result = builtins.copy()
    for ep in metadata.entry_points(group=group):
        if ep.name in result:
            raise ValueError("duplicate adapter registration")
        factory = ep.load()
        if not callable(factory):
            raise TypeError("adapter factory must be callable")
        result[ep.name] = factory
    return result


def compute_providers() -> dict[str, Factory]:
    return _discover("ml_orch.compute_providers", COMPUTE_PROVIDERS)


def storage_backends() -> dict[str, Factory]:
    return _discover("ml_orch.storage_backends", STORAGE_BACKENDS)


discover_compute_providers = compute_providers
discover_storage_backends = storage_backends
