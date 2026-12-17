from __future__ import annotations

import json
from dataclasses import dataclass, replace

import pytest
from jsonschema import Draft202012Validator

from ml_orch.contracts import Message, truncate_error_signature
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
    ("python", "train.py"),
)
POLICY = ExperimentPolicy(15, 120, 180)
HEALTH = api.HealthzResponse(
    (GPUInfo("0", "model", 128, True),),
    IsolationMode.CGROUP_V2,
    TrustLevel.L0,
    True,
    200,
    300,
    400,
    1234,
    False,
    api.PROTOCOL_VERSION,
)
START = api.StartJobRequest(
    "key", api.StartJobBody(FENCE, "track", SPEC, POLICY, REF, resume_from=REF)
)
STATE = api.RuntimeStateResponse(
    FENCE,
    AttemptState.RUNNING,
    2,
    45,
    105,
    0,
    7,
    REF,
    "id",
    REF.sha256,
    api.Telemetry(85),
)
UPDATE = api.UpdatePolicyRequest(
    "update", api.UpdatePolicyBody(FENCE, 0, replace(POLICY, policy_rev=1))
)
STOP = api.StopJobRequest("stop", api.StopJobBody(FENCE, 20))
ENDPOINTS: dict[str, tuple[Message | None, Message]] = {
    "GET /healthz": (None, HEALTH),
    "POST /jobs": (START.body, api.StartJobResponse(FENCE)),
    "PATCH /policy": (UPDATE.body, api.UpdatePolicyResponse(FENCE, 1)),
    "GET /state": (api.StateQuery("l", "a", 1), STATE),
    "GET /logs": (
        api.LogsQuery("l", "a", 1, 2, 100),
        api.LogsResponse("s", 10, 12, True, "hi"),
    ),
    "POST /stop": (STOP.body, api.StopJobResponse(FENCE)),
}


@pytest.mark.parametrize("route", ENDPOINTS)
def test_http_contract(route: str) -> None:
    assert set(ENDPOINTS) == set(api.RUNTIME_API_SCHEMAS)
    schemas = api.RUNTIME_API_SCHEMAS[route]
    assert set(schemas) == {"headers", "body", "query", "response"}
    get = route.startswith("GET")
    assert schemas["body" if get else "query"] is None
    headers = schemas["headers"]
    if get:
        assert headers is None
    else:
        assert headers is not None
        Draft202012Validator.check_schema(headers)
        check = Draft202012Validator(headers)
        check.validate({"Idempotency-Key": "key"})
        assert not check.is_valid({})
        assert not check.is_valid({"Idempotency-Key": "key\\n"})
    for side, msg in zip(
        ("query" if get else "body", "response"), ENDPOINTS[route], strict=True
    ):
        schema = schemas[side]
        if msg is None:
            assert schema is None
            continue
        assert schema is not None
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
        api.StartJobResponse(FENCE, AttemptState.LOST)
    with pytest.raises(ValueError):
        api.LogsResponse("s", 4, 3, False, "")
    with pytest.raises(ValueError):
        api.LogsQuery("l", "a", 1, 0, 65537)
    with pytest.raises(ValueError):
        api.StartJobBody.from_dict({**START.body.to_dict(), "hard_deadline": 1000})
    with pytest.raises(PolicyRevConflictError):
        api.UpdatePolicyBody(FENCE, 0, POLICY)
    with pytest.raises(ValueError):
        api.StopJobRequest.from_json('{"idempotency_key":"a","idempotency_key":"b"}')


def test_supervisor_evidence() -> None:
    snapshot = api.SupervisorStateSnapshot(
        FENCE,
        AttemptState.UNKNOWN,
        1,
        2,
        100,
        200,
        50,
        workload_pid=2,
        workload_pgid=2,
        workload_start_time_ticks=10,
    )
    assert type(snapshot).from_json(snapshot.to_json()) == snapshot
    with pytest.raises(ValueError):
        replace(snapshot, state=AttemptState.SUCCEEDED)
    with pytest.raises(ValueError):
        replace(snapshot, exit_code=0, exit_signal=9)


def test_scientific_hash() -> None:
    expected = compute_spec_sha256(SPEC)
    assert (
        expected == "0cd25572761e26005942cb90571c116be02c582114e47ea63724f1ce62587aa6"
    )
    assert (
        replace(
            START.body,
            fence=api.GenerationFence("new", "b", 2),
            track_id="other",
            policy=replace(POLICY, max_usd=3),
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
        "entrypoint": ["other"],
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


@dataclass(frozen=True)
class Nullable(Message):
    first: None | int
    last: int | None


def test_wire_primitives() -> None:
    for value in (None, 1):
        nullable = Nullable(value, value)
        assert Nullable.from_json(nullable.to_json()) == nullable
        Draft202012Validator(Nullable.schema()).validate(nullable.to_dict())
    for raw in (b"\xff", b"{", b"[" * 3000 + b"]" * 3000):
        with pytest.raises(ValueError):
            Nullable.from_json(raw)
    for name in (" ", "\x00", "\x7f", "a\n", "a\rb", "a\t"):
        with pytest.raises(ValueError):
            replace(FENCE, lease_id=name)
    assert truncate_error_signature("\x00 abc\nde\x7f") == "abc de"
    assert truncate_error_signature("   \n\t  ") is None
    cjk_trunc = truncate_error_signature("界" * 300)
    assert cjk_trunc is not None and len(cjk_trunc.encode("utf-8")) <= 256
    assert truncate_error_signature("abc", 2) == "ab"
    for request in (START, STOP, UPDATE):
        assert type(request).from_json(request.to_json()) == request
        for key in ("bad\r\nX: y", "bad\n", "bad key", "x" * 129, "", "界"):
            with pytest.raises(ValueError):
                type(request).from_dict({**request.to_dict(), "idempotency_key": key})
        with pytest.raises(ValueError):
            type(request.body).from_dict(
                {**request.body.to_dict(), "idempotency_key": "key"}
            )


def test_depth_and_precision() -> None:
    nested: object = 1
    for _ in range(30):
        nested = [nested]
    boundary = replace(SPEC, hyperparameters={"nested": nested})
    assert ExperimentSpec.from_json(boundary.to_json()) == boundary
    nested = [nested]
    with pytest.raises(ValueError):
        replace(SPEC, hyperparameters={"nested": nested})
    with pytest.raises(ValueError):
        ExperimentSpec.from_json(
            json.dumps({**SPEC.to_dict(), "hyperparameters": {"nested": nested}})
        )
    big = 2**53 + 1
    assert replace(SPEC, hyperparameters={"n": big}).hyperparameters["n"] == big
    with pytest.raises(ValueError):
        replace(POLICY, max_usd=big)
    assert replace(POLICY, max_usd=2**53).max_usd == float(2**53)
    assert (
        replace(POLICY, max_usd=-0.0).to_json()
        == replace(POLICY, max_usd=0.0).to_json()
    )
    assert (
        replace(SPEC, hyperparameters={"n": -0.0}).compute_spec_sha256()
        == replace(SPEC, hyperparameters={"n": 0.0}).compute_spec_sha256()
    )
    with pytest.raises(ValueError):
        replace(SPEC, entrypoint=())


def test_job_references() -> None:
    weights = replace(REF, sha256="c" * 64)
    spec = replace(SPEC, initial_weights_sha256=weights.sha256)
    job = replace(
        START.body, spec=spec, initial_weights_ref=weights, dataset_refs=(REF,)
    )
    assert api.StartJobBody.from_json(job.to_json()) == job
    with pytest.raises(ValueError):
        replace(job, code_ref=weights)
    for wrong in (None, REF):
        with pytest.raises(ValueError):
            replace(job, initial_weights_ref=wrong)
    with pytest.raises(ValueError):
        replace(START.body, initial_weights_ref=REF)
    with pytest.raises(ValueError):
        replace(job, track_id="x" * 65536)


def test_queries_and_receipts() -> None:
    state = api.StateQuery("l", "a", 1)
    logs = api.LogsQuery("l", "a", 1, 0, 65536)
    assert state.to_fence() == logs.to_fence() == FENCE
    assert state.to_query_params() == {
        "lease_id": "l",
        "attempt_id": "a",
        "generation": "1",
    }
    assert logs.to_query_params() == {
        **state.to_query_params(),
        "offset": "0",
        "limit": "65536",
    }
    assert replace(logs, stream_id="s").to_query_params()["stream_id"] == "s"
    assert api.PROTOCOL_VERSION == "1.1"
    assert STOP.body.stop_reason == "user_stop"
    assert (
        api.StartJobResponse(FENCE, AttemptState.RUNNING).state is AttemptState.RUNNING
    )
    for terminal in (AttemptState.SUCCEEDED, AttemptState.FAILED, AttemptState.STOPPED):
        assert api.StopJobResponse(FENCE, terminal).state is terminal
    with pytest.raises(ValueError):
        api.StopJobResponse(FENCE, AttemptState.RUNNING)
    Draft202012Validator.check_schema(api.ERROR_RESPONSE_SCHEMA)


def test_node_evidence() -> None:
    for state in (
        AttemptState.PENDING,
        AttemptState.LOST,
        AttemptState.FROZEN_CONFLICT,
    ):
        with pytest.raises(ValueError):
            replace(STATE, state=state)
        with pytest.raises(ValueError):
            api.StartJobResponse(FENCE, state)
    for state in (
        AttemptState.PREPARING,
        AttemptState.STARTING,
        AttemptState.RUNNING,
        AttemptState.DRAINING,
        AttemptState.UNKNOWN,
    ):
        for key, value in (
            ("exit_code", 0),
            ("exit_signal", 9),
            ("stopped_before_launch", True),
        ):
            with pytest.raises(ValueError):
                api.RuntimeStateResponse.from_dict(
                    {**STATE.to_dict(), "state": state, key: value}
                )
    early = replace(STATE, state=AttemptState.STOPPED, stopped_before_launch=True)
    replace(early, stopped_before_launch=False, exit_code=75)
    with pytest.raises(ValueError):
        replace(early, exit_code=75)
    with pytest.raises(ValueError):
        replace(early, stopped_before_launch=False)
    replace(STATE, state=AttemptState.SUCCEEDED, exit_code=0)
    failed = replace(STATE, state=AttemptState.FAILED, exit_signal=9)
    with pytest.raises(ValueError):
        replace(failed, exit_code=1)
    for code in (-1, 256):
        with pytest.raises(ValueError):
            replace(failed, exit_signal=None, exit_code=code)
    snapshot = api.SupervisorStateSnapshot(
        FENCE, AttemptState.STARTING, 123, 1, 100, 200, 50, kill_deadline_mono_s=200
    )
    with pytest.raises(ValueError):
        replace(snapshot, authorized_deadline_mono_s=200)
    with pytest.raises(ValueError):
        replace(snapshot, kill_deadline_mono_s=201)


def test_lab_drive_state_budget() -> None:
    ref = ObjectRef(
        "gdrive",
        "1" + "x" * 32,
        "drive://lab-ssh/experiments/"
        + "a" * 36
        + "/checkpoints/epoch=1-step=1000.ckpt",
        "123456789",
        8_000_000_000,
        "f" * 64,
    )
    state = replace(
        STATE,
        fence=api.GenerationFence("lab-ssh-545server2-" + "a" * 36, "b" * 36, 123),
        latest_object_ref=ref,
        latest_manifest_id="1" + "m" * 32,
        telemetry=api.Telemetry(
            89.1,
            16_000_000_000,
            1,
            1000,
            42,
            250,
            9000000000,
            16000000000,
            4000,
            17000000000,
            120,
        ),
        error_signature="界" * 256,
    )
    assert len(state.to_json()) < 2048
    with pytest.raises(ValueError):
        replace(state, error_signature="x" * 257)
