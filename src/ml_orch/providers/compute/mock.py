"""Deterministic in-memory compute control plane with independent inventory lag."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import count, islice

from ml_orch.contracts.compute import (
    AllocationCapabilities,
    BillingSnapshot,
    ComputeCapabilities,
    ComputeProvider,
    GPUInfo,
    HardwareRequirement,
    LeaseDescriptor,
    LeaseInspection,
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

DEFAULT_CAPABILITIES = ComputeCapabilities(
    provider_name="mock",
    supports_recycle=True,
    resource_ownership=ResourceOwnership.EPHEMERAL_OWNED,
    preemptible=True,
    max_session_s=43200,
    billing_unit=BillingUnit.CU,
    supports_self_release=False,
    supports_native_deadline=False,
    supports_port_forward=True,
    max_concurrent_tunnels_per_lease=1,
    supports_cgroup_v2_isolation=False,
    supports_cgroup_v2_metrics=False,
    supports_subreaper=True,
    supports_negative_oom_adj=False,
    allocation=AllocationCapabilities(False, False, False, False),
)


class MockComputeProvider(ComputeProvider):
    def __init__(
        self,
        capabilities: ComputeCapabilities = DEFAULT_CAPABILITIES,
        *,
        balance: float = 100,
        rate_per_hour: float = 1,
        drop_next_acquire_response: bool = False,
        delayed_list_visibility: int = 0,
        unattributed_leases: list[LeaseDescriptor] | None = None,
        enforce_tunnel_limit: bool = True,
        fail_connect: bool = False,
        recycle_hook: Callable[[str, NodeBootstrapConfig], None] | None = None,
        fail_next_recycle: bool = False,
        bootstrap_hook: Callable[[str, NodeBootstrapConfig], None] | None = None,
        connect_url_factory: Callable[[str, int], str] | None = None,
    ) -> None:
        self._caps = capabilities
        self.balance = balance
        self.rate_per_hour = (
            0.0 if capabilities.billing_unit is BillingUnit.NONE else rate_per_hour
        )
        self.drop_next_acquire_response = drop_next_acquire_response
        self.delayed_list_visibility = delayed_list_visibility
        self.unattributed_leases = list(unattributed_leases or ())
        self.enforce_tunnel_limit = enforce_tunnel_limit
        self.fail_connect = fail_connect
        self.recycle_calls: list[str] = []
        self.recycle_hook = recycle_hook
        self.fail_next_recycle = fail_next_recycle
        self.bootstrap_hook = bootstrap_hook
        self.connect_url_factory = connect_url_factory
        self._ids = count(1)
        self._leases: dict[str, LeaseDescriptor] = {}
        self._hidden: dict[str, int] = {}
        self._hardware: dict[str, HardwareRequirement] = {}
        self._unhealthy: dict[str, str] = {}
        self.tunnels: dict[str, int] = {}
        self.connect_calls: list[tuple[str, int, bool]] = []
        self.acquire_calls: list[str] = []

    def capabilities(self) -> ComputeCapabilities:
        return self._caps

    def acquire(self, request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        self.acquire_calls.append(request_id)
        if (
            hw_req.requires_cgroup_v2_isolation
            and not self._caps.supports_cgroup_v2_isolation
        ):
            raise UnsupportedCapabilityError()
        if self._caps.allocation.supports_idempotent_allocate:
            for lease in self._leases.values():
                if lease.request_id == request_id:
                    return lease
        key = f"lease-{next(self._ids)}"
        duration = self._caps.max_session_s
        occupied: set[str] = set()
        if self._caps.resource_ownership is ResourceOwnership.SHARED_RESERVED:
            occupied = {
                gpu
                for existing in (*self._leases.values(), *self.unattributed_leases)
                for gpu in existing.gpu_ids
            }
        free = (str(i) for i in count() if str(i) not in occupied)
        lease = LeaseDescriptor(
            key,
            request_id,
            self._caps.provider_name,
            self._caps.resource_ownership,
            tuple(islice(free, hw_req.gpu_count)),
            time.time() + duration if duration else None,
        )
        self._leases[key] = lease
        self._hardware[key] = hw_req
        self._hidden[key] = self.delayed_list_visibility
        if self.drop_next_acquire_response:
            self.drop_next_acquire_response = False
            raise TimeoutError("acquire response dropped")
        return lease

    def inspect(self, lease_id: str) -> LeaseInspection:
        state = ProviderInstanceState
        if lease_id not in self._leases and not any(
            l.lease_id == lease_id for l in self.unattributed_leases
        ):
            return LeaseInspection(lease_id, state.ABSENT, time.time())
        reason = self._unhealthy.get(lease_id)
        hw = self._hardware.get(lease_id, HardwareRequirement())
        descriptor = self._leases.get(lease_id) or next(
            l for l in self.unattributed_leases if l.lease_id == lease_id
        )
        gpus = tuple(
            GPUInfo(
                device,
                hw.gpu_model or "mock",
                max(hw.min_gpu_memory_bytes, 16 << 30),
                not reason,
            )
            for device in descriptor.gpu_ids
        )
        return LeaseInspection(
            lease_id,
            state.UNHEALTHY if reason else state.RUNNING,
            time.time(),
            gpus,
            reason,
        )

    def list(self) -> list[LeaseDescriptor]:
        visible = list(self.unattributed_leases)
        for key, lease in self._leases.items():
            if self._hidden[key] > 0:
                self._hidden[key] -= 1
            else:
                visible.append(lease)
        if not self._caps.allocation.supports_lookup_by_request_id:
            return [replace(item, request_id=None) for item in visible]
        return visible

    def reconcile(self, request_id: str) -> LeaseDescriptor | None:
        if not self._caps.allocation.supports_lookup_by_request_id:
            if (
                self.active_assignments
                or not self._caps.allocation.supports_authoritative_absence
            ):
                raise AllocationAmbiguousError(request_id)
            return None
        matches = [lease for lease in self.list() if lease.request_id == request_id]
        total = sum(lease.request_id == request_id for lease in self._leases.values())
        if len(matches) == total == 1:
            return matches[0]
        if (
            not total
            and self._caps.allocation.supports_authoritative_absence
            and not self.unattributed_leases
        ):
            return None
        raise AllocationAmbiguousError(request_id)

    def preempt_lease(self, lease_id: str) -> None:
        self.disconnect(lease_id)
        self._leases.pop(lease_id, None)
        self._hidden.pop(lease_id, None)
        self._hardware.pop(lease_id, None)
        self._unhealthy.pop(lease_id, None)
        self.unattributed_leases[:] = [
            l for l in self.unattributed_leases if l.lease_id != lease_id
        ]

    def mark_unhealthy(self, lease_id: str, reason: str) -> None:
        self._unhealthy[lease_id] = reason

    def release(self, lease_id: str) -> bool:
        self.preempt_lease(lease_id)
        return True

    def connect(self, lease_id: str, remote_port: int, *, force: bool = False) -> str:
        self.connect_calls.append((lease_id, remote_port, force))
        if not self._caps.supports_port_forward:
            raise UnsupportedCapabilityError()
        if self.fail_connect or lease_id not in self._leases:
            raise ConnectionError("tunnel unavailable")
        active = 0 if force else self.tunnels.get(lease_id, 0)
        limit = self._caps.max_concurrent_tunnels_per_lease
        if self.enforce_tunnel_limit and limit is not None and active >= limit:
            raise RuntimeError("429: Already-active tunnel")
        url = (
            self.connect_url_factory(lease_id, remote_port)
            if self.connect_url_factory
            else f"http://127.0.0.1:{remote_port}"
        )
        self.tunnels[lease_id] = active + 1
        return url

    def disconnect(self, lease_id: str) -> None:
        self.tunnels.pop(lease_id, None)

    def recycle(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        if not self._caps.supports_recycle:
            raise UnsupportedCapabilityError()
        self.recycle_calls.append(lease_id)
        self.disconnect(lease_id)
        if self.fail_next_recycle:
            self.fail_next_recycle = False
            raise ConnectionError("recycle failed")
        if (
            lease_id not in self._leases
            or self.inspect(lease_id).state is not ProviderInstanceState.RUNNING
        ):
            raise ConnectionError("lease unavailable")
        hook = self.recycle_hook or self.bootstrap_hook
        if hook:
            hook(lease_id, config)

    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None:
        if lease_id not in self._leases:
            raise ConnectionError("lease absent")
        if self.bootstrap_hook:
            self.bootstrap_hook(lease_id, config)

    @property
    def active_assignments(self) -> int:
        return len(self._leases) + len(self.unattributed_leases)

    def get_billing(self) -> BillingSnapshot:
        unit = self._caps.billing_unit
        return BillingSnapshot(
            unit,
            None if unit is BillingUnit.NONE else self.balance,
            self.rate_per_hour * self.active_assignments,
            time.time(),
            self.active_assignments,
        )

    def estimate_rate_per_hour(self, hw_req: HardwareRequirement) -> float:
        return self.rate_per_hour

    def deduct_billing(self, amount: float) -> None:
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("invalid spend")
        if self._caps.billing_unit is not BillingUnit.NONE:
            self.balance -= amount
