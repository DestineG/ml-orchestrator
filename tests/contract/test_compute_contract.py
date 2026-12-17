from dataclasses import replace

import pytest

from ml_orch.contracts.compute import (
    AllocationCapabilities,
    ComputeCapabilities,
    HardwareRequirement,
)
from ml_orch.contracts.enums import BillingUnit, ResourceOwnership
from ml_orch.contracts.errors import AllocationAmbiguousError
from ml_orch.providers.compute.mock import DEFAULT_CAPABILITIES, MockComputeProvider

from .compute_contract import run_compute_provider_contract


@pytest.mark.parametrize(
    "caps",
    [
        DEFAULT_CAPABILITIES,
        replace(
            DEFAULT_CAPABILITIES,
            resource_ownership=ResourceOwnership.SHARED_RESERVED,
            billing_unit=BillingUnit.NONE,
            preemptible=False,
            allocation=AllocationCapabilities(True, True, True, True),
        ),
    ],
    ids=["ephemeral-weak", "reserved-strong"],
)
def test_compute(caps: ComputeCapabilities) -> None:
    run_compute_provider_contract(
        lambda: MockComputeProvider(caps), hardware=HardwareRequirement(gpu_count=2)
    )


def test_unattributed_inventory() -> None:
    provider = MockComputeProvider()
    lease = provider.acquire("r", HardwareRequirement())
    assert provider.list() == [replace(lease, request_id=None)]
    with pytest.raises(AllocationAmbiguousError):
        provider.reconcile("r")


def test_delayed_visibility_without_forwarding() -> None:
    caps = replace(
        DEFAULT_CAPABILITIES,
        supports_port_forward=False,
        max_concurrent_tunnels_per_lease=0,
    )
    run_compute_provider_contract(
        lambda: MockComputeProvider(caps, delayed_list_visibility=2)
    )


def test_wrong_tunnel_failure_is_not_a_limit() -> None:
    class WrongError(MockComputeProvider):
        def connect(
            self, lease_id: str, remote_port: int, *, force: bool = False
        ) -> str:
            if lease_id in self.tunnels:
                raise RuntimeError("offline")
            return super().connect(lease_id, remote_port, force=force)

    with pytest.raises(AssertionError, match="429"):
        run_compute_provider_contract(WrongError)
