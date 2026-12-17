from dataclasses import replace

import pytest
from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414

from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.runtime_api import RuntimeStateResponse, StateQuery, Telemetry
from ml_orch.contracts.spec_policy import UsageSummary
from ml_orch.core.broker import HttpRuntimeClient


@pytest.mark.parametrize("gpu_count", [0, 1])
def test_usage_and_warning(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, gpu_count: int
) -> None:
    rig.spec = replace(
        rig.spec, hardware=replace(rig.spec.hardware, gpu_count=gpu_count)
    )
    rig.start()
    fence = rig.starts[-1].fence
    broker = rig.service.broker
    sample = Telemetry(
        sample_seq=1,
        sample_age_ms=15001,
        low_util_s=300,
        gpu_utilization_pct=10,
        gpu_used_bytes=123,
        memory_peak_bytes=500,
        cpu_millicores=550,
        oom_kills=0,
    )
    state = A.RUNNING

    def get_state(self: HttpRuntimeClient, query: StateQuery) -> RuntimeStateResponse:
        return RuntimeStateResponse(
            query.to_fence(), state, 1, 2, 3, 0, telemetry=sample
        )

    monkeypatch.setattr(HttpRuntimeClient, "get_state", get_state)

    def poll() -> None:
        broker.poll_once(fence.lease_id, fence, log_offset=None)

    def warnings() -> int:
        return sum(e.kind is E.LOW_UTILIZATION_WARNING for e in broker.events)

    poll()
    assert broker.store.data.attempts[fence.attempt_id].summary is None
    assert warnings() == 0
    sample = replace(sample, sample_age_ms=15000, low_util_s=299)
    poll()
    assert warnings() == 0
    sample = Telemetry(
        sample_seq=2, sample_age_ms=0, low_util_s=300, memory_current_bytes=600
    )
    poll()
    assert warnings() == gpu_count
    poll()
    assert warnings() == gpu_count
    broker = rig.reload().broker
    attempt = broker.store.data.attempts[fence.attempt_id]
    assert attempt.low_util_warned is bool(gpu_count)
    assert attempt.summary == UsageSummary(2, 10, 123, 600, 550, 0, 2)
    sample = replace(sample, gpu_utilization_pct=90)
    poll()
    assert broker.store.data.attempts[fence.attempt_id].summary == attempt.summary
    sample = replace(sample, sample_seq=3, gpu_utilization_pct=30, gpu_used_bytes=222)
    poll()
    assert warnings() == 0
    state = A.FAILED
    sample = Telemetry(
        sample_seq=4, sample_age_ms=50000, memory_peak_bytes=800, oom_kills=2
    )
    poll()
    assert rig.reload().store.data.attempts[fence.attempt_id].summary == UsageSummary(
        4, 20, 222, 800, 550, 2, 4
    )
    assert not rig.stops
