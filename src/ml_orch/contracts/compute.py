from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from . import Amount, Count, Message, Name, Positive
from .enums import BillingUnit, ProviderInstanceState, ResourceOwnership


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
    supports_recycle: bool = False
    supports_idle_watchdog: bool = False
    supports_input_cache: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        limit = self.max_concurrent_tunnels_per_lease
        if limit is not None and (limit > 0) != self.supports_port_forward:
            raise ValueError("tunnel limit contradicts port forwarding capability")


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
    total_memory_bytes: Count | None = None


@dataclass(frozen=True)
class LeaseDescriptor(Message):
    lease_id: Name
    request_id: Name | None
    provider_name: Name
    resource_ownership: ResourceOwnership
    gpu_ids: tuple[Name, ...] = ()
    expires_at_s: Amount | None = None


@dataclass(frozen=True)
class LeaseInspection(Message):
    lease_id: Name
    state: ProviderInstanceState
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


@dataclass(frozen=True)
class NodeBootstrapConfig(Message):
    command: tuple[Name, ...]
    env: Mapping[Name, str] = field(default_factory=dict)
    working_dir: Name | None = None
    startup_timeout_s: Positive = 60

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.command:
            raise ValueError("empty bootstrap command")


class ComputeProvider(Protocol):
    def capabilities(self) -> ComputeCapabilities: ...
    def acquire(self, request_id: str, hw_req: HardwareRequirement) -> LeaseDescriptor:
        """Return a descriptor matching request_id."""
        ...

    def recycle(self, lease_id: str, config: NodeBootstrapConfig) -> None: ...
    def bootstrap(self, lease_id: str, config: NodeBootstrapConfig) -> None: ...
    def estimate_rate_per_hour(self, hw_req: HardwareRequirement) -> float: ...
    def inspect(self, lease_id: str) -> LeaseInspection: ...
    def list(self) -> list[LeaseDescriptor]:
        """Only unattributed inventory may have a null request_id."""
        ...

    def reconcile(self, request_id: str) -> LeaseDescriptor | None:
        """Match request_id, return None only on authoritative absence, or raise AllocationAmbiguousError."""
        ...

    def release(self, lease_id: str) -> bool: ...
    def connect(
        self, lease_id: str, remote_port: int, *, force: bool = False
    ) -> str: ...
    def disconnect(self, lease_id: str) -> None: ...
    def get_billing(self) -> BillingSnapshot | None: ...
