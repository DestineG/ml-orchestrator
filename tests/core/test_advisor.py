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
        "CUDA error: out of memory",
        "torch.cuda.OutOfMemoryError",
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


def test_free_first_and_provider_budget_floor(rig: Rig) -> None:
    register(rig, "free", free=True)
    register(rig, "paid")
    profiles = {
        "default": TargetProfile("default", gpu_count=1),
        "paid": TargetProfile("paid", gpu_count=1, rate_per_hour=0),
    }
    advisor = RightSizingAdvisor(rig.service, profiles)
    ids = ["default", "paid", "free"]
    assert advisor.rank_targets(rig.spec, rig.policy, ids) == [
        "free",
        "paid",
        "default",
    ]
    for cap in (0, 0.001):
        assert advisor.rank_targets(rig.spec, replace(rig.policy, max_cu=cap), ids) == [
            "free"
        ]
    rig.provider.rate_per_hour = 9999
    profiles["default"] = replace(profiles["default"], rate_per_hour=0.1)
    assert advisor.rank_targets(rig.spec, rig.policy, ids) == ["free", "paid"]


@pytest.mark.parametrize("signature", ["OutOfMemoryError", "out of memory"])
def test_cpu_oom_and_unknown_source(rig: Rig, signature: str) -> None:
    rig.spec = replace(rig.spec, hardware=replace(rig.spec.hardware, gpu_count=0))
    key = rig.start().track_id
    register(rig, "big")
    store = rig.service.store
    _, a, _ = store.current(key)
    store.save(attempt=replace(a, error_signature=signature))
    profiles = {"big": TargetProfile("big", ram_bytes=200)}
    advisor = RightSizingAdvisor(rig.service, profiles)
    for size in (None, 0, 100):
        if size is not None:
            profiles["default"] = TargetProfile("default", ram_bytes=size)
        rec = advisor.recommend(key)
        assert rec.reason == "ram_oom" and rec.min_gpu_memory_bytes == 0
        assert rec.recommended_target_id == ("big" if size else None)


def test_gpu_oom_unknown_capacity_and_larger_resume(rig: Rig) -> None:
    key = rig.start().track_id
    register(rig, "small")
    store = rig.service.store
    _, a, _ = store.current(key)
    old = replace(
        a,
        attempt_id="old",
        target_id="small",
        detached=True,
        error_signature="cuda oom",
    )
    store.save(attempt=old)
    store.save(attempt=replace(a, summary=UsageSummary(5, 80)))
    profiles = {"default": TargetProfile("default", gpu_count=1, gpu_vram_bytes=100)}
    advisor = RightSizingAdvisor(rig.service, profiles)
    assert advisor.recommend(key).recommended_target_id is None
    profiles["small"] = TargetProfile("small", gpu_count=1, gpu_vram_bytes=80)
    rec = advisor.recommend(key)
    assert rec.min_gpu_memory_bytes == 81 and rec.action is Action.KEEP
    assert rec.feasible_targets == ("default",)


def test_advisor_gpu_model_word_boundary_matching(rig: Rig) -> None:
    register(rig, "a100")
    profiles = {
        "default": TargetProfile(
            "default", gpu_count=1, gpu_model="Tesla T4", gpu_vram_bytes=16 * 1024**3
        ),
        "a100": TargetProfile(
            "a100",
            gpu_count=1,
            gpu_model="NVIDIA A100-SXM4-40GB",
            gpu_vram_bytes=40 * 1024**3,
        ),
    }
    advisor = RightSizingAdvisor(rig.service, profiles)
    t4_spec = replace(rig.spec, hardware=replace(rig.spec.hardware, gpu_model="T4"))
    assert advisor.rank_targets(t4_spec, rig.policy, ["default", "a100"]) == ["default"]
    a100_spec = replace(rig.spec, hardware=replace(rig.spec.hardware, gpu_model="A100"))
    assert advisor.rank_targets(a100_spec, rig.policy, ["default", "a100"]) == ["a100"]
    a10_spec = replace(rig.spec, hardware=replace(rig.spec.hardware, gpu_model="A10"))
    assert advisor.rank_targets(a10_spec, rig.policy, ["default", "a100"]) == []

