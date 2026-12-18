"""Executable adapter contract probes. Only run against disposable test resources."""

import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from ml_orch.contracts.compute import (
    ComputeProvider,
    HardwareRequirement,
    NodeBootstrapConfig,
)
from ml_orch.contracts.enums import BillingUnit, ManifestKind
from ml_orch.contracts.enums import ProviderInstanceState as P
from ml_orch.contracts.errors import (
    AllocationAmbiguousError,
    StorageConflictError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.storage import ManifestDocument, ObjectRef, StorageBackend


@dataclass
class ConformanceReport:
    kind: str
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def ok(self) -> bool:
        return self.passed

    @property
    def failures(self) -> list[str]:
        return [k for k, v in self.checks.items() if not v]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed, "failures": self.failures}


def run_compute_conformance(
    factory: Callable[[], ComputeProvider],
) -> ConformanceReport:
    report = ConformanceReport("compute")
    checks = report.checks
    ids = set()
    request = uuid4().hex
    try:
        provider = factory()
        caps = provider.capabilities()
        hw = HardwareRequirement()
        checks["estimate"] = provider.estimate_rate_per_hour(hw) >= 0
        lease = provider.acquire(request, hw)
        key = lease.lease_id
        ids.add(key)
        checks["acquire"] = (
            lease.request_id == request
            and lease.provider_name == caps.provider_name
            and lease.resource_ownership == caps.resource_ownership
        )
        checks["inspect"] = provider.inspect(key).state in (P.PROVISIONING, P.RUNNING)
        checks["list"] = any(item.lease_id == key for item in provider.list())
        if caps.allocation.supports_idempotent_allocate:
            retry = provider.acquire(request, hw)
            ids.add(retry.lease_id)
            checks["idempotent_allocate"] = retry.lease_id == key
        if caps.allocation.supports_lookup_by_request_id:
            checks["lookup"] = provider.reconcile(request) == lease
        try:
            missing = provider.reconcile(uuid4().hex)
            checks["unknown"] = (
                missing is None and caps.allocation.supports_authoritative_absence
            )
        except AllocationAmbiguousError:
            checks["unknown"] = True
        bill = provider.get_billing()
        checks["billing"] = (
            bill is None and caps.billing_unit == BillingUnit.NONE
        ) or (
            bill is not None
            and bill.billing_unit == caps.billing_unit
            and bill.active_assignments >= 1
            and bill.rate_per_hour >= 0
        )
        if caps.supports_recycle:
            config = NodeBootstrapConfig(
                ("python", "-m", "ml_orch.node.runtime_service")
            )
            provider.bootstrap(key, config)
            provider.recycle(key, config)
            checks["recycle"] = provider.inspect(key).state == P.RUNNING
    except Exception:  # noqa: BLE001 - do not propagate third-party diagnostics
        checks["compute_operation"] = False
    finally:
        for lease_id in ids:
            try:
                provider.release(lease_id)
                checks["release"] = provider.inspect(lease_id).state == P.ABSENT
                provider.release(lease_id)
                checks["idempotent_release"] = provider.inspect(
                    lease_id
                ).state == P.ABSENT and all(
                    item.lease_id != lease_id for item in provider.list()
                )
            except Exception:  # noqa: BLE001 - do not propagate third-party diagnostics
                checks["release"] = False
    return report


def run_storage_conformance(factory: Callable[[], StorageBackend]) -> ConformanceReport:
    report = ConformanceReport("storage")
    checks = report.checks
    refs: list[ObjectRef] = []
    prefix = "conformance/" + uuid4().hex
    try:
        backend = factory()
        caps = backend.capabilities()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload"
            data = b"conformance"
            path.write_bytes(data)
            uri = prefix + "/data"
            ref = backend.put_file(str(path), uri)
            refs.append(ref)
            checks["put"] = (
                ref.backend == caps.backend_name
                and ref.uri == uri
                and ref.size == len(data)
                and ref.sha256 == hashlib.sha256(data).hexdigest()
            )
            checks["head"] = backend.head(ref.object_id) == ref
            dest = Path(tmp) / "download"
            backend.get_file(ref, str(dest))
            checks["get"] = dest.read_bytes() == data
            checks["list"] = [
                item.object_id for item in backend.list(prefix + "/").require_complete()
            ] == [ref.object_id]
            checks["namespace"] = not backend.list(
                prefix + "-other/"
            ).require_complete()
            doc = ManifestDocument(
                "track",
                "attempt",
                1,
                "lease",
                1,
                ManifestKind.CHECKPOINT,
                "0" * 64,
                1,
                checkpoint_ref=ref,
            )
            manifest = backend.commit_manifest(prefix, doc)
            refs.append(manifest)
            checks["manifest"] = backend.head(manifest.object_id) == manifest
            try:
                refs.append(
                    backend.commit_manifest(prefix, doc, expected_version="stale")
                )
                checks["cas"] = False
            except UnsupportedCapabilityError:
                checks["cas"] = not caps.supports_cas
            except StorageConflictError:
                checks["cas"] = caps.supports_cas
    except Exception:  # noqa: BLE001 - do not propagate third-party diagnostics
        checks["storage_operation"] = False
    finally:
        for obj in reversed(refs):
            try:
                backend.delete(obj)
                checks["delete"] = backend.head(obj.object_id) is None and checks.get(
                    "delete", True
                )
            except Exception:  # noqa: BLE001 - do not propagate third-party diagnostics
                checks["delete"] = False
    return report
