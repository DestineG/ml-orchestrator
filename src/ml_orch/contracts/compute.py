from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from . import Amount, Count, Message, Name, Positive
from .enums import BillingUnit, LeaseState, ResourceOwnership


@dataclass(frozen=True)
class AllocationCapabilities(Message):
    supports_idempotent_allocate: bool
    supports_lookup_by_request_id: bool
    supports_resource_tags: bool
    supports_authoritative_absence: bool


@dataclass(frozen=True)
class ComputeCapabilities(Message):
    provider_name: Name
    resource_ownership: ResourceOwnership
    preemptible: bool
    max_session_s: Positive | None
    billing_unit: BillingUnit
    supports_self_release: bool
    supports_native_deadline: bool
    supports_port_forward: bool
    max_concurrent_tunnels_per_lease: Count | None
    supports_cgroup_v2_isolation: bool
    supports_cgroup_v2_metrics: bool
    supports_subreaper: bool
    supports_negative_oom_adj: bool
    allocation: AllocationCapabilities


@dataclass(frozen=True)
class HardwareRequirement(Message):
    gpu_count: Count = 1
    gpu_model: Name | None = None
    min_gpu_memory_bytes: Count = 0
    min_ram_bytes: Count = 0
    min_disk_bytes: Count = 0
    min_shm_bytes: Count = 0
    requires_cgroup_v2_isolation: bool = False


@dataclass(frozen=True)
class GPUInfo(Message):
    device_id: Name
    model: Name
    free_memory_bytes: Count
    healthy: bool


@dataclass(frozen=True)
class LeaseDescriptor(Message):
    lease_id: Name
    request_id: Name
    provider_name: Name
    resource_ownership: ResourceOwnership
    gpu_ids: tuple[Name, ...] = ()
    expires_at_s: Amount | None = None


@dataclass(frozen=True)
class LeaseInspection(Message):
    lease_id: Name
    state: LeaseState
    observed_at_s: Amount
    gpu_info: tuple[GPUInfo, ...] = ()
    error_signature: Name | None = None


@dataclass(frozen=True)
class BillingSnapshot(Message):
    billing_unit: BillingUnit
    balance: float | None
    rate_per_hour: Amount
    observed_at_s: Amount
    active_assignments: Count


class ComputeProvider(Protocol):
    def capabilities(self) -> ComputeCapabilities: ...
    def acquire(
        self, request_id: str, hw_req: HardwareRequirement
    ) -> LeaseDescriptor: ...
    def inspect(self, lease_id: str) -> LeaseInspection: ...
    def list(self) -> list[LeaseDescriptor]: ...
    def reconcile(self, request_id: str) -> LeaseDescriptor | None: ...
    def release(self, lease_id: str) -> bool: ...
    def connect(self, lease_id: str, remote_port: int) -> str: ...
    def get_billing(self) -> BillingSnapshot | None: ...
