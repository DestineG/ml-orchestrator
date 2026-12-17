"""Run against an isolated account with eventually visible inventory."""

from collections.abc import Callable
from dataclasses import replace
from time import monotonic, sleep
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
    visibility_timeout_s: float = 5,
) -> None:
    hardware = hardware or HardwareRequirement()
    bootstrap = bootstrap or NodeBootstrapConfig(("python3", "-V"))
    provider = factory()

    def eventually(predicate: Callable[[], bool]) -> None:
        deadline = monotonic() + visibility_timeout_s
        while True:
            try:
                if predicate():
                    return
            except AllocationAmbiguousError:
                pass
            if monotonic() >= deadline:
                pytest.fail("provider inventory failed to converge")
            sleep(0.05)

    caps = provider.capabilities()
    limit = caps.max_concurrent_tunnels_per_lease
    assert limit is None or (limit > 0) == caps.supports_port_forward
    assert isinstance(caps.resource_ownership, ResourceOwnership)
    assert isinstance(caps.billing_unit, BillingUnit)
    request = uuid4().hex
    rate = provider.estimate_rate_per_hour(hardware)
    assert rate >= 0
    if not caps.supports_cgroup_v2_isolation:
        with pytest.raises(UnsupportedCapabilityError):
            unexpected = provider.acquire(
                uuid4().hex, replace(hardware, requires_cgroup_v2_isolation=True)
            )
            provider.release(unexpected.lease_id)
    lease = provider.acquire(request, hardware)
    key = lease.lease_id
    try:
        assert lease.provider_name == caps.provider_name
        assert lease.resource_ownership == caps.resource_ownership
        eventually(lambda: provider.inspect(key).state is ProviderInstanceState.RUNNING)
        inspection = provider.inspect(key)
        assert inspection.state is ProviderInstanceState.RUNNING
        if hardware.gpu_count:
            assert (
                len({gpu.device_id for gpu in inspection.gpu_info})
                >= hardware.gpu_count
            )
        eventually(lambda: any(item.lease_id == key for item in provider.list()))
        listed = [item for item in provider.list() if item.lease_id == key]
        assert len(listed) == 1
        if caps.allocation.supports_lookup_by_request_id:
            assert listed[0].request_id == lease.request_id == request
            eventually(lambda: provider.reconcile(request) == lease)
        if caps.allocation.supports_idempotent_allocate:
            assert provider.acquire(request, hardware) == lease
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
                    with pytest.raises(RuntimeError, match="429"):
                        provider.connect(key, port)
                    if limit == 1:
                        assert provider.connect(key, port, force=True)
                        with pytest.raises(RuntimeError, match="429"):
                            provider.connect(key, port)
            finally:
                provider.disconnect(key)
            assert provider.connect(key, port)
            provider.disconnect(key)
            provider.disconnect(key)
        else:
            with pytest.raises(UnsupportedCapabilityError):
                provider.connect(key, port)
        if caps.resource_ownership is ResourceOwnership.SHARED_RESERVED:
            other = provider.acquire(uuid4().hex, hardware)
            try:
                assert other.lease_id != key
                if hardware.gpu_count:
                    assert lease.gpu_ids and other.gpu_ids
                    assert set(lease.gpu_ids).isdisjoint(other.gpu_ids)
                assert provider.release(key)
                eventually(
                    lambda: (
                        provider.inspect(other.lease_id).state
                        is ProviderInstanceState.RUNNING
                    )
                )
                eventually(
                    lambda: any(
                        item.lease_id == other.lease_id for item in provider.list()
                    )
                )
            finally:
                assert provider.release(other.lease_id)
    finally:
        assert provider.release(key)
    assert provider.release(key)
    eventually(lambda: provider.inspect(key).state is ProviderInstanceState.ABSENT)
    eventually(lambda: all(item.lease_id != key for item in provider.list()))
    if not caps.allocation.supports_lookup_by_request_id:
        return
    missing = uuid4().hex
    if caps.allocation.supports_authoritative_absence:
        assert provider.reconcile(missing) is None
    else:
        with pytest.raises(AllocationAmbiguousError):
            provider.reconcile(missing)
