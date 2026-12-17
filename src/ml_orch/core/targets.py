"""Live execution bindings and their durable, non-secret identities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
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
    provider_account_id: Name | None = None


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
    idle_ttl_s: int = 120
    idle_watchdog_margin_s: float = 120.0
    recycle_timeout_s: float = 180.0
    max_active_leases: int | None = None

    def __post_init__(self) -> None:
        caps = self.provider.capabilities()
        if not self.billing_scope:
            acct = getattr(self.provider, "account_id", None)
            suffix = f":{acct}" if isinstance(acct, str) and acct else ""
            object.__setattr__(
                self,
                "billing_scope",
                f"{caps.provider_name}:{caps.billing_unit.value}{suffix}",
            )
        if not self.storage_namespace_id:
            backend = self.storage.capabilities().backend_name
            inner = getattr(self.storage, "backend", None)
            root = getattr(self.storage, "root", None) or getattr(inner, "root", None)
            ns = getattr(self.storage, "namespace_id", None) or getattr(
                inner, "namespace_id", None
            )
            if isinstance(ns, str) and ns:
                default_ns = f"{backend}:{ns}"
            elif isinstance(root, (str, Path)):
                default_ns = f"{backend}:{Path(root).resolve().as_posix()}"
            else:
                default_ns = backend
            object.__setattr__(self, "storage_namespace_id", default_ns)
        if (
            any(
                not math.isfinite(v) or v < 0
                for v in (
                    self.idle_watchdog_margin_s,
                    self.recycle_timeout_s,
                    self.startup_margin_s,
                    self.safety_buffer,
                    self.drain_timeout_s,
                )
            )
            or type(self.idle_ttl_s) is not int
            or not 0 <= self.idle_ttl_s <= 3600
            or self.recycle_timeout_s <= 0
            or (
                self.max_active_leases is not None
                and (
                    type(self.max_active_leases) is not int
                    or self.max_active_leases < 1
                )
            )
            or not 1 <= self.remote_port <= 65535
        ):
            raise ValueError("invalid target limits")

    def record(self) -> TargetRecord:
        caps = self.provider.capabilities()
        acct = getattr(self.provider, "account_id", None)
        return TargetRecord(
            self.target_id,
            caps.provider_name,
            self.storage.capabilities().backend_name,
            self.billing_scope,
            caps.billing_unit,
            self.storage_namespace_id,
            provider_account_id=acct if isinstance(acct, str) and acct else None,
        )


class TargetResolver(Protocol):
    def resolve(self, target_id: str) -> ExecutionTarget:
        """Raise TargetUnavailableError if the binding is absent."""
        ...
