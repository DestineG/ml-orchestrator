from dataclasses import replace

import pytest

from ml_orch.contracts.compute import AllocationCapabilities, ComputeCapabilities
from ml_orch.contracts.enums import BillingUnit, ResourceOwnership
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
    run_compute_provider_contract(lambda: MockComputeProvider(caps))
