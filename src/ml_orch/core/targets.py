"""Live execution bindings and their durable, non-secret identities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from ml_orch.contracts import Message, Name
from ml_orch.contracts.compute import ComputeProvider, NodeBootstrapConfig
from ml_orch.contracts.enums import BillingUnit, TargetState
from ml_orch.contracts.storage import StorageBackend


@dataclass(frozen=True)
class TargetRecord(Message):
    target_id: Name
    provider_name: Name
    backend_name: Name
    billing_scope: Name
    billing_unit: BillingUnit
    storage_namespace_id: Name
    state: TargetState = TargetState.ACTIVE


@dataclass(frozen=True)
class ExecutionTarget:
    target_id: str
    provider: ComputeProvider
    storage: StorageBackend
    billing_scope: str = ""
    storage_namespace_id: str = ""
    bootstrap_config: NodeBootstrapConfig | None = None
    remote_port: int = 8080
    drain_timeout_s: int = 60
    safety_buffer: float = 0.0
    startup_margin_s: float = 0.0

    def __post_init__(self) -> None:
        caps = self.provider.capabilities()
        if not self.billing_scope:
            object.__setattr__(
                self, "billing_scope", f"{caps.provider_name}:{caps.billing_unit.value}"
            )
        if not self.storage_namespace_id:
            object.__setattr__(
                self, "storage_namespace_id", self.storage.capabilities().backend_name
            )
        if (
            any(
                not math.isfinite(v) or v < 0
                for v in (
                    self.startup_margin_s,
                    self.safety_buffer,
                    self.drain_timeout_s,
                )
            )
            or not 1 <= self.remote_port <= 65535
        ):
            raise ValueError("invalid target limits")

    def record(self) -> TargetRecord:
        caps = self.provider.capabilities()
        return TargetRecord(
            self.target_id,
            caps.provider_name,
            self.storage.capabilities().backend_name,
            self.billing_scope,
            caps.billing_unit,
            self.storage_namespace_id,
        )


class TargetResolver(Protocol):
    def resolve(self, target_id: str) -> ExecutionTarget:
        """Raise TargetUnavailableError if the binding is absent."""
        ...
