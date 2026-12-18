from unittest.mock import Mock, patch

from ml_orch.conformance.runner import run_compute_conformance, run_storage_conformance
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.registry import compute_providers, storage_backends
from ml_orch.providers.storage.local_dir import LocalDirBackend


def test_adapters(tmp_path):
    provider = MockComputeProvider()
    assert run_compute_conformance(lambda: provider).passed
    assert not provider.list()
    storage = LocalDirBackend(tmp_path)
    assert run_storage_conformance(lambda: storage).passed
    assert not storage.list("conformance").items


def test_plugin():
    entry = Mock()
    entry.name = "test"
    entry.load.return_value = MockComputeProvider
    with patch(
        "ml_orch.providers.registry.metadata.entry_points", return_value=[entry]
    ) as points:
        assert compute_providers()["test"] is MockComputeProvider
        points.assert_called_once_with(group="ml_orch.compute_providers")
        assert "local_dir" in storage_backends()


def test_failure_sanitized():
    result = run_compute_conformance(Mock(side_effect=RuntimeError("sensitive")))
    assert not result.ok and "sensitive" not in str(result.to_dict())
