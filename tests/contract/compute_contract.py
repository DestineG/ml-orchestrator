"""Run against an isolated account with immediately visible inventory."""

from collections.abc import Callable
from uuid import uuid4

import pytest

from ml_orch.contracts.compute import (
    ComputeProvider,
    HardwareRequirement,
    NodeBootstrapConfig,
)
from ml_orch.contracts.enums import (
    BillingUnit,
    ProviderInstanceState,
    ResourceOwnership,
)
from ml_orch.contracts.errors import (
    AllocationAmbiguousError,
    UnsupportedCapabilityError,
)


def run_compute_provider_contract(
    factory: Callable[[], ComputeProvider],
    *,
    hardware: HardwareRequirement | None = None,
    bootstrap: NodeBootstrapConfig | None = None,
    port: int = 8080,
) -> None:
    hardware = hardware or HardwareRequirement()
    bootstrap = bootstrap or NodeBootstrapConfig(("python", "-V"))
    provider = factory()
    caps = provider.capabilities()
    limit = caps.max_concurrent_tunnels_per_lease
    assert limit is None or (limit > 0) == caps.supports_port_forward
    assert isinstance(caps.resource_ownership, ResourceOwnership)
    assert isinstance(caps.billing_unit, BillingUnit)
    request = uuid4().hex
    rate = provider.estimate_rate_per_hour(hardware)
    assert rate >= 0
    lease = provider.acquire(request, hardware)
    key = lease.lease_id
    try:
        assert lease.provider_name == caps.provider_name
        assert lease.resource_ownership == caps.resource_ownership
        assert lease.request_id == request
        assert provider.inspect(key).state is ProviderInstanceState.RUNNING
        assert lease in provider.list()
        assert provider.reconcile(request) == lease
        billing = provider.get_billing()
        if caps.billing_unit is BillingUnit.NONE:
            assert rate == 0
            assert billing is None or billing.rate_per_hour == 0
        else:
            assert billing is not None
        if billing:
            assert billing.billing_unit == caps.billing_unit
        provider.bootstrap(key, bootstrap)
        if caps.supports_port_forward:
            try:
                for _ in range(limit or 1):
                    assert provider.connect(key, port)
                if limit:
                    with pytest.raises(RuntimeError):
                        provider.connect(key, port)
                    if limit == 1:
                        assert provider.connect(key, port, force=True)
                        with pytest.raises(RuntimeError):
                            provider.connect(key, port)
            finally:
                provider.disconnect(key)
            assert provider.connect(key, port)
            provider.disconnect(key)
        else:
            with pytest.raises(UnsupportedCapabilityError):
                provider.connect(key, port)
    finally:
        assert provider.release(key)
    assert provider.inspect(key).state is ProviderInstanceState.ABSENT
    assert all(item.lease_id != key for item in provider.list())
    missing = uuid4().hex
    if caps.allocation.supports_authoritative_absence:
        assert provider.reconcile(missing) is None
    else:
        with pytest.raises(AllocationAmbiguousError):
            provider.reconcile(missing)
