from __future__ import annotations

import json
from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from ml_orch.contracts import Message
from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import GPUInfo, HardwareRequirement
from ml_orch.contracts.enums import AttemptState, IsolationMode, TrustLevel
from ml_orch.contracts.errors import (
    GenerationConflictError,
    PolicyRevConflictError,
    ProtocolVersionMismatchError,
)
from ml_orch.contracts.spec_policy import (
    ExperimentPolicy,
    ExperimentSpec,
    compute_spec_sha256,
)
from ml_orch.contracts.storage import ObjectRef

FENCE = api.GenerationFence("l", "a", 1)
REF = ObjectRef("store", "id", "track://t/a/1", None, 50, "a" * 64)
SPEC = ExperimentSpec(
    "a" * 64,
    "data",
    "split",
    {"lr": 0.01, "params": [None, True, {"k": "值"}]},
    42,
    "b" * 64,
    "fp32",
    None,
    "train.py",
)
POLICY = ExperimentPolicy(15, 120, 180)
HEALTH = api.HealthzResponse(
    (GPUInfo("0", "model", 128, True),),
    IsolationMode.CGROUP_V2,
    TrustLevel.L0,
    True,
    200,
    300,
    False,
    api.PROTOCOL_VERSION,
)
START = api.StartJobRequest(FENCE, POLICY, 1000, 1060, "key", "track", SPEC, REF)
STATE = api.RuntimeStateResponse(
    FENCE,
    AttemptState.RUNNING,
    None,
    None,
    2,
    45,
    105,
    0,
    7,
    REF,
    REF,
    api.Telemetry(85),
)
ENDPOINTS: dict[str, tuple[Message, Message]] = {
    "GET /healthz": (Message(), HEALTH),
    "POST /jobs": (START, api.StartJobResponse(FENCE)),
    "PATCH /policy": (
        api.UpdatePolicyRequest(FENCE, replace(POLICY, policy_rev=1), 1000, 1060, 0),
        api.UpdatePolicyResponse(FENCE, 1),
    ),
    "GET /state": (FENCE, STATE),
    "GET /logs": (
        api.LogsQuery(FENCE, 2, 100),
        api.LogsResponse("s", 10, 12, True, "hi"),
    ),
    "POST /stop": (api.StopJobRequest("stop", FENCE, 20), api.StopJobResponse(FENCE)),
}


@pytest.mark.parametrize("route", ENDPOINTS)
def test_http_contract(route: str) -> None:
    assert set(ENDPOINTS) == set(api.RUNTIME_API_SCHEMAS)
    for side, msg in zip(("request", "response"), ENDPOINTS[route], strict=True):
        schema = api.RUNTIME_API_SCHEMAS[route][side]
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        wire = json.loads(msg.to_json())
        validator.validate(wire)
        assert type(msg).from_dict(wire) == type(msg).from_json(msg.to_json()) == msg
        required = schema["required"]
        assert isinstance(required, list)
        for key in [*required, "extra"]:
            bad = wire.copy()
            if key == "extra":
                bad[key] = None
            else:
                del bad[key]
            assert not validator.is_valid(bad)
            with pytest.raises(ValueError):
                type(msg).from_dict(bad)


@pytest.mark.parametrize("generation", [0, -1, True, "1", 1.2, None])
def test_invalid_generation(generation: object) -> None:
    data = {**FENCE.to_dict(), "generation": generation}
    assert not Draft202012Validator(FENCE.schema()).is_valid(data)
    with pytest.raises(ValueError):
        api.GenerationFence.from_dict(data)


def test_generation_scope() -> None:
    FENCE.require_current(FENCE)
    newer = replace(FENCE, generation=2)
    assert newer.is_newer_than(FENCE)
    for current in (
        newer,
        replace(FENCE, lease_id="other"),
        replace(FENCE, attempt_id="other"),
    ):
        with pytest.raises(GenerationConflictError):
            FENCE.require_current(current)


def test_payload_bytes() -> None:
    empty = api.LogsResponse("s", 0, 0, False, "")
    full = replace(empty, data="a" * (65536 - len(empty.to_json())))
    assert len(full.to_json()) == api.MAX_HTTP_PAYLOAD_BYTES
    for extra in ("x", "界", "\n"):
        with pytest.raises(ValueError):
            replace(full, data=full.data[:-1] + "x" + extra)
    with pytest.raises(ValueError):
        api.LogsResponse.from_json(full.to_json() + b" ")
    with pytest.raises(ValueError):
        replace(empty, data="界" * 22000)
    with pytest.raises(ValueError):
        replace(START, idempotency_key="a" * 65536)
    raw = STATE.to_json().ljust(api.MAX_STATE_PAYLOAD_BYTES - 1)
    assert api.RuntimeStateResponse.from_json(raw) == STATE
    with pytest.raises(ValueError):
        api.RuntimeStateResponse.from_json(raw + b" ")
    with pytest.raises(ValueError):
        replace(STATE, error_signature="x" * 2048)


def test_runtime_invariants() -> None:
    HEALTH.require_compatible()
    with pytest.raises(ProtocolVersionMismatchError):
        replace(HEALTH, protocol_version="old").require_compatible()
    assert api.StartJobResponse.http_status == 202
    with pytest.raises(ValueError):
        api.StartJobResponse(FENCE, AttemptState.RUNNING)
    with pytest.raises(ValueError):
        api.LogsResponse("s", 4, 3, False, "")
    with pytest.raises(ValueError):
        api.LogsQuery(FENCE, 0, 65537)
    with pytest.raises(ValueError):
        replace(START, hard_deadline=1000)
    with pytest.raises(PolicyRevConflictError):
        api.UpdatePolicyRequest(FENCE, POLICY, 2, 3, 0)
    with pytest.raises(ValueError):
        api.StopJobRequest.from_json('{"idempotency_key":"a","idempotency_key":"b"}')


def test_supervisor_evidence() -> None:
    snapshot = api.SupervisorStateSnapshot(
        FENCE, AttemptState.UNKNOWN, None, None, 1, 2, 100, 200, 50
    )
    assert type(snapshot).from_json(snapshot.to_json()) == snapshot
    with pytest.raises(ValueError):
        replace(snapshot, state=AttemptState.SUCCEEDED)
    with pytest.raises(ValueError):
        replace(snapshot, exit_code=0, exit_signal=9)


def test_scientific_hash() -> None:
    expected = compute_spec_sha256(SPEC)
    assert len(expected) == 64
    assert (
        replace(
            START,
            fence=api.GenerationFence("new", "b", 2),
            track_id="other",
            policy=replace(POLICY, max_usd=3),
            hard_deadline=1200,
        ).spec.compute_spec_sha256()
        == expected
    )
    assert (
        replace(SPEC, hardware=HardwareRequirement(0)).compute_spec_sha256() == expected
    )
    data: list[object] = [None, True, {"k": "值"}]
    reordered = replace(SPEC, hyperparameters={"params": data, "lr": 0.01})
    data.clear()
    assert reordered.compute_spec_sha256() == expected
    changes: dict[str, object] = {
        "code_sha256": "c" * 64,
        "dataset_version": "v2",
        "split_version": "other",
        "hyperparameters": {},
        "seed": 1,
        "dependency_lock_sha256": "d" * 64,
        "precision": "fp16",
        "initial_weights_sha256": "e" * 64,
        "entrypoint": "other",
    }
    for name, value in changes.items():
        assert (
            ExperimentSpec.from_dict(
                {**SPEC.to_dict(), name: value}
            ).compute_spec_sha256()
            != expected
        )
    for bad in (float("nan"), float("inf"), object(), {1: 2}):
        with pytest.raises(ValueError):
            replace(SPEC, hyperparameters={"bad": bad})


def test_policy() -> None:
    assert POLICY.latest == 3 and POLICY.keep_best and not POLICY.allow_warm_reuse
    for clocks in [(0, 1, 2), (1, 1, 2), (2, 1, 3), (1, 2, 2), (1, 3, 2)]:
        with pytest.raises(ValueError):
            ExperimentPolicy(*clocks)
    with pytest.raises(ValueError):
        replace(POLICY, max_cu=-1)
