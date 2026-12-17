from dataclasses import replace

import pytest
from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414

from ml_orch.contracts import UsageSummary
from ml_orch.contracts.enums import BillingUnit, ManifestKind
from ml_orch.core import AdvisorAction as Action
from ml_orch.core import ExecutionTarget, RightSizingAdvisor, TargetProfile
from ml_orch.providers.compute import MockComputeProvider


def register(r: Rig, key: str, *, free: bool = False, ns: str = "memory") -> None:
    caps = r.provider.capabilities()
    provider = MockComputeProvider(
        replace(caps, billing_unit=BillingUnit.NONE) if free else caps
    )
    r.service.add_target(
        ExecutionTarget(key, provider, r.storage, storage_namespace_id=ns)
    )


def test_gate_and_utilization(rig: Rig) -> None:
    key = rig.start().track_id
    advisor = RightSizingAdvisor(rig.service)
    store = rig.service.store
    _, a, _ = store.current(key)
    for count, pct, warned, action in (
        (2, 0.0, True, Action.INSUFFICIENT_DATA),
        (3, 24.9, False, Action.PACK_SWEEP),
        (3, 99.0, True, Action.PACK_SWEEP),
        (3, 25.0, False, Action.KEEP),
        (12, 99.0, False, Action.KEEP),
    ):
        store.save(
            attempt=replace(
                a,
                summary=UsageSummary(count, pct),
                gpu_samples=count,
                low_util_warned=warned,
            )
        )
        before = store.path.read_bytes()
        rec = advisor.recommend(key)
        assert rec.action is action and rec.recommended_target_id == "default"
        assert rec.confidence == (0.0 if count == 2 else count / 12)
        assert store.path.read_bytes() == before


@pytest.mark.parametrize(
    "signature",
    [
        "CUDA out of memory",
        "cuda OOM",
        "OutOfMemoryError",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "host RAM OOM",
        None,
    ],
)
def test_oom_priority(rig: Rig, signature: str | None) -> None:
    key = rig.start().track_id
    register(rig, "big")
    cur = TargetProfile("default", "test", 1, 80, 100, 4)
    ram = signature in ("host RAM OOM", None)
    profiles = {
        "default": cur,
        "big": replace(
            cur,
            target_id="big",
            ram_bytes=101 if ram else 100,
            gpu_vram_bytes=80 if ram else 81,
        ),
    }
    store = rig.service.store
    _, a, _ = store.current(key)
    terminal = (
        replace(rig.doc(ManifestKind.TERMINAL_FAILED), error_signature=signature)
        if signature == "cuda OOM"
        else None
    )
    store.save(
        attempt=replace(
            a,
            summary=UsageSummary(1, oom_kills=int(signature is None)),
            error_signature=None if terminal else signature,
            terminal=terminal,
        )
    )
    advisor = RightSizingAdvisor(rig.service, profiles)
    rec = advisor.recommend(key)
    assert rec.action is Action.UPSIZE and rec.recommended_target_id == "big"
    assert (rec.min_ram_bytes if ram else rec.min_gpu_memory_bytes) == (
        101 if ram else 81
    )
    assert (
        advisor.recommend(key, candidate_targets=["default"]).recommended_target_id
        is None
    )


def test_ranking_and_filters(rig: Rig) -> None:
    key = rig.start().track_id
    store = rig.service.store
    _, a, _ = store.current(key)
    store.save(
        attempt=replace(a, summary=UsageSummary(3, peak_gpu_bytes=9, peak_ram_bytes=7))
    )
    cur = TargetProfile("default", "test", 2, 100, 100, 6)
    profiles = {"default": cur}
    for name, rate in (
        ("removed", 1),
        ("draining", 1),
        ("bad", 1),
        ("costly", 300),
        ("free", 7),
        ("a", 2),
        ("b", 2),
        ("small", 1),
    ):
        register(
            rig, name, free=name == "free", ns="other" if name == "free" else "memory"
        )
        profiles[name] = replace(
            cur,
            target_id=name,
            rate_per_hour=rate,
            healthy=name != "bad",
            gpu_vram_bytes=11 if name == "small" else 100,
        )
    rig.service.drain_target("draining")
    rig.service.remove_target("removed")
    advisor = RightSizingAdvisor(rig.service, profiles)
    before = rig.spec.to_json()
    rec = advisor.recommend(key)
    assert rec.action is Action.DOWNSIZE and rec.projected_savings_pct == 100
    assert rec.recommended_target_id == "free" and rec.confidence == 0.25
    assert (rec.min_gpu_memory_bytes, rec.min_ram_bytes) == (12, 9)
    same = advisor.recommend(key, require_same_namespace=True)
    assert (
        same.feasible_targets == ("a", "b", "default")
        and same.projected_savings_pct == 66.67
    )
    ids = ["b", "small", "free", "a"]
    assert advisor.rank_targets(rig.spec, rig.policy, ids, history_track_ids=[key]) == [
        "free",
        "b",
        "a",
    ]
    assert advisor.rank_targets(
        replace(rig.spec, seed=8), rig.policy, ids, history_track_ids=[key]
    ) == ["free", "small", "b", "a"]
    assert rig.spec.to_json() == before and store.snapshot(key)[0].spec == rig.spec


def test_multi_gpu_and_weighted_attempts(rig: Rig) -> None:
    key = rig.start().track_id
    store = rig.service.store
    t, a, _ = store.current(key)
    spec = replace(t.spec, hardware=replace(t.spec.hardware, gpu_count=2))
    old = replace(
        a,
        attempt_id="old",
        detached=True,
        summary=UsageSummary(2, 10.0, peak_gpu_bytes=101),
        gpu_samples=2,
    )
    store.save(track=replace(t, spec=spec), attempt=old)
    store.save(attempt=replace(a, summary=UsageSummary(1, 50.0), gpu_samples=1))
    advisor = RightSizingAdvisor(rig.service)
    rec = advisor.recommend(key)
    assert (
        rec.samples == 3
        and rec.min_gpu_memory_bytes == 127
        and rec.action is Action.PACK_SWEEP
    )
    assert advisor.rank_targets(
        rig.spec, t.policy, ["default"], history_track_ids=[key]
    ) == ["default"]
