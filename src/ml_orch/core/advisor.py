"""Read-only placement advice derived from durable attempt summaries."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum

from ml_orch.contracts import Amount, Count, Message, Name
from ml_orch.contracts.enums import BillingUnit, TargetState
from ml_orch.contracts.errors import (
    HardwareIncompatibleError,
    TargetUnavailableError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy, ExperimentSpec

from .grants import GrantExceededError, check_grant_admission
from .ledger import AttemptRecord, Journal
from .local_service import LocalControlService


class AdvisorAction(str, Enum):
    KEEP = "KEEP"
    DOWNSIZE = "DOWNSIZE"
    UPSIZE = "UPSIZE"
    PACK_SWEEP = "PACK_SWEEP"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class TargetProfile(Message):
    target_id: Name
    gpu_model: Name | None = None
    gpu_count: Count = 0
    gpu_vram_bytes: Count = 0
    ram_bytes: Count = 0
    rate_per_hour: Amount | None = None
    healthy: bool = True
    storage_namespace_id: Name | None = None


@dataclass(frozen=True)
class RoutingRecommendation(Message):
    track_id: Name
    action: AdvisorAction
    current_target_id: Name
    recommended_target_id: Name | None
    min_gpu_memory_bytes: Count = 0
    min_ram_bytes: Count = 0
    samples: Count = 0
    projected_savings_pct: Amount = 0
    confidence: Amount = 0
    reason: Name = "keep"
    feasible_targets: tuple[Name, ...] = ()


_GPU_OOM = re.compile(
    "cuda error: out of memory|cuda out of memory|cuda oom|outofmemoryerror|cublas_status_alloc_failed|gpu oom",
    re.IGNORECASE,
)
_RAM_OOM = re.compile(
    r"\boom\b|oom_kill|oomkill|out of memory|memoryerror|memory limit exceeded",
    re.IGNORECASE,
)


@dataclass
class _Usage:
    samples: int = 0
    peak_gpu: int = 0
    peak_ram: int = 0
    peak_cpu: int = 0
    oom_kills: int = 0
    gpu_samples: int = 0
    gpu_sum: float = 0
    warned: bool = False
    ram_floor: int = 0
    gpu_floor: int = 0
    unknown_capacity: bool = False

    def add(self, a: AttemptRecord, source: TargetProfile, gpu: bool) -> None:
        s = a.summary
        self.warned |= a.low_util_warned
        if s:
            self.samples += s.samples
            self.peak_gpu = max(self.peak_gpu, s.peak_gpu_bytes or 0)
            self.peak_ram = max(self.peak_ram, s.peak_ram_bytes or 0)
            self.peak_cpu = max(self.peak_cpu, s.peak_cpu_millicores or 0)
            self.oom_kills += s.oom_kills or 0
            if s.mean_gpu_pct is not None:
                self.gpu_samples += a.gpu_samples
                self.gpu_sum += s.mean_gpu_pct * a.gpu_samples
        ram = bool(s and s.oom_kills)
        for sig in (
            a.error_signature,
            a.terminal.error_signature if a.terminal else None,
        ):
            if gpu and sig and _GPU_OOM.search(sig):
                self.unknown_capacity |= source.gpu_vram_bytes <= 0
                self.gpu_floor = max(self.gpu_floor, source.gpu_vram_bytes + 1)
            elif sig and _RAM_OOM.search(sig.replace("_", " ")):
                ram = True
        if ram:
            self.unknown_capacity |= source.ram_bytes <= 0
            self.ram_floor = max(self.ram_floor, source.ram_bytes + 1)

    @property
    def oom(self) -> bool:
        return bool(self.ram_floor or self.gpu_floor)

    def floors(self, spec: ExperimentSpec) -> tuple[int, int]:
        hw = spec.hardware
        if self.samples < 3 and not self.oom:
            return hw.min_gpu_memory_bytes, hw.min_ram_bytes
        return (
            max(hw.min_gpu_memory_bytes, self.gpu_floor, (5 * self.peak_gpu + 3) // 4),
            max(hw.min_ram_bytes, self.ram_floor, (5 * self.peak_ram + 3) // 4),
        )


class RightSizingAdvisor:
    def __init__(
        self,
        service: LocalControlService,
        target_profiles: Mapping[str, TargetProfile] | None = None,
    ) -> None:
        self.service = service
        self.profiles = target_profiles if target_profiles is not None else {}

    def _history(
        self, data: Journal, spec: ExperimentSpec, ids: Sequence[str]
    ) -> _Usage:
        digest = spec.compute_spec_sha256()
        tracks = {
            key: t
            for key in set(ids)
            if (t := data.tracks.get(key))
            and t.spec.hardware.gpu_count == spec.hardware.gpu_count
            and t.spec.compute_spec_sha256() == digest
        }
        current = {t.attempt_id: key for key, t in tracks.items()}
        usage = _Usage()
        for a in data.attempts.values():
            key = a.track_id or current.get(a.attempt_id)
            if key in tracks:
                hw = tracks[key].spec.hardware
                source = self.profiles.get(a.target_id)
                if not source or source.target_id != a.target_id:
                    source = TargetProfile(a.target_id)
                usage.add(a, source, hw.gpu_count > 0)
        return usage

    def _rates(
        self,
        data: Journal,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        ids: Sequence[str],
        usage: _Usage,
        namespace: str | None = None,
        unavailable: set[str] | None = None,
        grant_id: str | None = None,
        workflow_id: str | None = None,
    ) -> dict[str, float]:
        if usage.unknown_capacity:
            return {}
        hw = spec.hardware
        vram, ram = usage.floors(spec)
        rates: dict[str, float] = {}
        for key in dict.fromkeys(ids):
            record = data.targets.get(key)
            if (
                not record
                or record.state is not TargetState.ACTIVE
                or (namespace and record.storage_namespace_id != namespace)
            ):
                continue
            p = self.profiles.get(key)
            if p and (
                not p.healthy
                or p.target_id != key
                or p.storage_namespace_id not in (None, record.storage_namespace_id)
                or p.gpu_count < hw.gpu_count
                or (hw.gpu_count and p.gpu_vram_bytes < vram)
                or p.ram_bytes < ram
                or (
                    hw.gpu_model is not None
                    and not re.search(
                        rf"(?<![a-z0-9]){re.escape(hw.gpu_model.casefold())}(?![a-z0-9])",
                        (p.gpu_model or "").casefold(),
                    )
                )
            ):
                continue
            if usage.oom and not p:
                # An estimate alone cannot establish strictly larger capacity.
                continue
            try:
                target = self.service.resolve(key)
                caps = target.provider.capabilities()
                if not caps.supports_port_forward or (
                    hw.requires_cgroup_v2_isolation
                    and not caps.supports_cgroup_v2_isolation
                ):
                    continue
                probe = replace(
                    hw,
                    min_gpu_memory_bytes=vram,
                    min_ram_bytes=ram,
                    gpu_model=p.gpu_model if p and hw.gpu_count else hw.gpu_model,
                )
                estimate = target.provider.estimate_rate_per_hour(probe)
                rate = estimate if not p or p.rate_per_hour is None else p.rate_per_hour
            except TargetUnavailableError:
                if unavailable is not None:
                    unavailable.add(key)
                continue
            except (HardwareIncompatibleError, UnsupportedCapabilityError):
                continue
            if not all(math.isfinite(v) and v >= 0 for v in (rate, estimate)):
                continue
            if record.billing_unit is BillingUnit.NONE:
                rate = 0.0
            else:
                cap = (
                    policy.max_cu
                    if record.billing_unit is BillingUnit.CU
                    else policy.max_usd
                )
                effective_rate = max(rate, estimate)
                hours = (policy.hard_deadline_s + target.startup_margin_s) / 3600.0
                if cap is not None and (cap <= 0 or effective_rate * hours > cap):
                    continue
                if grant_id is not None:
                    try:
                        check_grant_admission(
                            data.grants.get(grant_id),
                            data.leases.values(),
                            billing_scope=record.billing_scope,
                            target_id=key,
                            supports_native_deadline=caps.supports_native_deadline,
                            needed_amount=cap
                            if cap is not None
                            else effective_rate * hours,
                            duration_s=policy.hard_deadline_s,
                            workflow_id=workflow_id,
                        )
                    except GrantExceededError:
                        continue
            rates[key] = rate
        return rates

    @staticmethod
    def _rank(
        data: Journal, rates: Mapping[str, float], ids: Sequence[str]
    ) -> list[str]:
        # Stable sorting preserves candidate order for ties.
        return sorted(
            (k for k in dict.fromkeys(ids) if k in rates),
            key=lambda k: (
                data.targets[k].billing_unit is not BillingUnit.NONE,
                rates[k],
            ),
        )

    def rank_targets(
        self,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        candidate_targets: Sequence[str],
        *,
        history_track_ids: Sequence[str] = (),
        unavailable: set[str] | None = None,
        grant_id: str | None = None,
        workflow_id: str | None = None,
    ) -> list[str]:
        with self.service.store.lock:
            data = self.service.store.data
        usage = self._history(data, spec, history_track_ids)
        rates = self._rates(
            data,
            spec,
            policy,
            candidate_targets,
            usage,
            unavailable=unavailable,
            grant_id=grant_id,
            workflow_id=workflow_id,
        )
        return self._rank(data, rates, candidate_targets)

    def recommend(
        self,
        track_id: str,
        *,
        candidate_targets: Sequence[str] | None = None,
        require_same_namespace: bool = False,
    ) -> RoutingRecommendation:
        with self.service.store.lock:
            track, _, _ = self.service.store.snapshot(track_id)
            data = self.service.store.data
        cur = track.target_id
        ids = (
            tuple(data.targets)
            if candidate_targets is None
            else tuple(candidate_targets)
        )
        ns = data.targets[cur].storage_namespace_id if require_same_namespace else None
        usage = self._history(data, track.spec, [track_id])
        rates = self._rates(data, track.spec, track.policy, (*ids, cur), usage, ns)
        eligible = tuple(self._rank(data, rates, ids))
        best = eligible[0] if eligible else None
        confidence = round(min(1.0, usage.samples / 12.0), 3)
        savings = 0.0
        choice = cur if cur in rates else best
        if usage.oom and cur not in rates:
            action, choice = AdvisorAction.UPSIZE, best
            reason = "ram_oom" if usage.ram_floor else "gpu_oom"
        elif usage.samples < 3:
            action, reason, confidence = (
                AdvisorAction.INSUFFICIENT_DATA,
                "insufficient_data",
                0.0,
            )
        elif cur not in rates:
            action, reason = AdvisorAction.UPSIZE, "current_ineligible"
        elif best and rates[best] < rates[cur]:
            action, choice, reason = AdvisorAction.DOWNSIZE, best, "lower_rate"
            savings = round((rates[cur] - rates[best]) / rates[cur] * 100.0, 2)
        elif track.spec.hardware.gpu_count and (
            usage.warned
            or (usage.gpu_samples and usage.gpu_sum / usage.gpu_samples < 25)
        ):
            action, reason = AdvisorAction.PACK_SWEEP, "sequential_batched_sweep"
        else:
            action, reason = AdvisorAction.KEEP, "keep"
        return RoutingRecommendation(
            track_id,
            action,
            cur,
            choice,
            *usage.floors(track.spec),
            usage.samples,
            savings,
            confidence,
            reason,
            eligible,
        )
