"""HTTP DTOs. Idempotency keys travel as Idempotency-Key headers at the transport boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, ClassVar, Protocol

from . import (
    Amount,
    Count,
    Digest,
    ErrorSignature,
    ExitCode,
    HeaderToken,
    Message,
    Name,
    Positive,
    _schema,
)
from .compute import GPUInfo
from .enums import (
    NODE_REPORTABLE_ATTEMPT_STATES,
    AttemptState,
    IsolationMode,
    TrustLevel,
)
from .errors import (
    ErrorResponse,
    GenerationConflictError,
    PolicyRevConflictError,
    ProtocolVersionMismatchError,
)
from .spec_policy import ExperimentPolicy, ExperimentSpec
from .storage import ObjectRef
from .workload import EXIT_OK, validate_stop_exit

PROTOCOL_VERSION = "1.1"
MAX_HTTP_PAYLOAD_BYTES = 65536
MAX_STATE_PAYLOAD_BYTES = 2048


class HttpMessage(Message):
    max_bytes = MAX_HTTP_PAYLOAD_BYTES


@dataclass(frozen=True)
class GenerationFence(HttpMessage):
    lease_id: Name
    attempt_id: Name
    generation: Positive

    def is_newer_than(self, other: GenerationFence) -> bool:
        """Caller scopes comparisons to one track, including across leases."""
        return self.generation > other.generation

    def require_current(self, current: GenerationFence) -> None:
        if self != current:
            raise GenerationConflictError()


@dataclass(frozen=True)
class HealthzResponse(HttpMessage):
    gpu_info: tuple[GPUInfo, ...]
    isolation_mode: IsolationMode
    trust_level: TrustLevel
    storage_proxy_ready: bool
    shm_free_bytes: Count
    disk_free_bytes: Count
    ram_free_bytes: Count
    server_time_s: Amount
    supports_self_release: bool
    protocol_version: Name
    lease_epoch: Count = 0
    bound_fence: GenerationFence | None = None
    handoff_token: HeaderToken | None = None
    idle_guard_ready: bool = False
    idle_remaining_s: Amount | None = None
    cpu_limit_millicores: Count | None = None
    memory_limit_bytes: Count | None = None
    shm_total_bytes: Count | None = None

    def require_compatible(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolVersionMismatchError(self.protocol_version)


@dataclass(frozen=True)
class StartJobBody(HttpMessage):
    """Convert policy durations to node-local monotonic deadlines on first acceptance only."""

    fence: GenerationFence
    track_id: Name
    spec: ExperimentSpec
    policy: ExperimentPolicy
    code_ref: ObjectRef
    dataset_refs: tuple[ObjectRef, ...] = ()
    initial_weights_ref: ObjectRef | None = None
    resume_from: ObjectRef | None = None
    lease_epoch: Count = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.code_ref.sha256 != self.spec.code_sha256:
            raise ValueError("code digest mismatch")
        weights = self.initial_weights_ref
        if (weights.sha256 if weights else None) != self.spec.initial_weights_sha256:
            raise ValueError("initial weights missing, unexpected or mismatched")


@dataclass(frozen=True)
class StartJobRequest(Message):
    idempotency_key: HeaderToken
    body: StartJobBody


@dataclass(frozen=True)
class StartJobResponse(HttpMessage):
    """Replay returns the original cached 202 receipt without sliding deadlines."""

    http_status: ClassVar[int] = 202
    fence: GenerationFence
    state: AttemptState = AttemptState.PREPARING

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.state not in NODE_REPORTABLE_ATTEMPT_STATES:
            raise ValueError("controller-only state")


@dataclass(frozen=True)
class UpdatePolicyBody(HttpMessage):
    """Derive monotonic countdowns anchored at attempt_start_mono_s, clamped to lease
    expiry (so budget-only edits never extend runtime). Replay the cached receipt for
    the same Idempotency-Key unless draining or terminal (409).
    """

    fence: GenerationFence
    if_policy_rev: Count
    policy: ExperimentPolicy

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.policy.policy_rev != self.if_policy_rev + 1:
            raise PolicyRevConflictError(
                "replacement policy must increment revision by one"
            )


@dataclass(frozen=True)
class UpdatePolicyRequest(Message):
    idempotency_key: HeaderToken
    body: UpdatePolicyBody


@dataclass(frozen=True)
class UpdatePolicyResponse(HttpMessage):
    fence: GenerationFence
    policy_rev: Count


@dataclass(frozen=True)
class Telemetry(Message):
    gpu_utilization_pct: Annotated[float, ("minimum", 0), ("maximum", 100)] | None = (
        None
    )
    memory_current_bytes: Count | None = None
    oom_kills: Count | None = None
    global_step: Count | None = None
    sample_seq: Count | None = None
    sample_age_ms: Count | None = None
    gpu_used_bytes: Count | None = None
    gpu_total_bytes: Count | None = None
    cpu_millicores: Count | None = None
    memory_peak_bytes: Count | None = None
    low_util_s: Count | None = None


@dataclass(frozen=True)
class _ExecutionState(Message):
    fence: GenerationFence
    state: AttemptState
    stopped_before_launch: bool = field(default=False, kw_only=True)
    exit_code: ExitCode | None = field(default=None, kw_only=True)
    exit_signal: Positive | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.state not in NODE_REPORTABLE_ATTEMPT_STATES:
            raise ValueError("controller-only state")
        if self.exit_signal is not None and (
            self.state is not AttemptState.FAILED or self.exit_code is not None
        ):
            raise ValueError("signal requires failure without exit code")
        if self.state is AttemptState.STOPPED:
            validate_stop_exit(self.stopped_before_launch, self.exit_code)
            return
        if self.stopped_before_launch:
            raise ValueError("pre-launch stop requires STOPPED")
        if self.state is AttemptState.SUCCEEDED:
            if self.exit_code != EXIT_OK:
                raise ValueError("missing successful exit")
        elif self.state is not AttemptState.FAILED and self.exit_code is not None:
            raise ValueError("non-terminal exit code")


@dataclass(frozen=True)
class RuntimeStateResponse(_ExecutionState):
    # RFC requires strictly less than 2 KiB.
    max_bytes = MAX_STATE_PAYLOAD_BYTES - 1
    heartbeat_remaining_s: Amount
    authorized_remaining_s: Amount
    hard_deadline_remaining_s: Amount
    policy_rev: Count
    last_committed_checkpoint_age_s: Amount | None = None
    latest_object_ref: ObjectRef | None = None
    latest_manifest_id: Name | None = None
    latest_manifest_sha256: Digest | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)
    error_signature: ErrorSignature | None = None


@dataclass(frozen=True)
class StateQuery(Message):
    lease_id: Name
    attempt_id: Name
    generation: Positive

    def to_fence(self) -> GenerationFence:
        return GenerationFence(self.lease_id, self.attempt_id, self.generation)

    def to_query_params(self) -> dict[str, str]:
        return {
            key: str(value)
            for key, value in self.to_dict().items()
            if value is not None
        }


@dataclass(frozen=True)
class LogsQuery(StateQuery):
    """Limit bounds source bytes. Pack at most 65536 UTF-8 JSON bytes,
    advancing next_offset by the source bytes actually consumed.
    """

    offset: Count
    limit: Annotated[int, ("minimum", 1), ("maximum", MAX_HTTP_PAYLOAD_BYTES)]
    stream_id: Name | None = None


@dataclass(frozen=True)
class LogsResponse(HttpMessage):
    stream_id: Name
    earliest_offset: Count
    next_offset: Count
    truncated: bool
    data: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.next_offset < self.earliest_offset:
            raise ValueError("invalid log cursor")


@dataclass(frozen=True)
class StopJobBody(HttpMessage):
    """effective_drain_deadline = min(hard_deadline_mono, first_stop_mono + drain_timeout_s, existing_kill_mono)."""

    fence: GenerationFence
    drain_timeout_s: Count
    stop_reason: Name = "user_stop"


@dataclass(frozen=True)
class StopJobRequest(Message):
    idempotency_key: HeaderToken
    body: StopJobBody


@dataclass(frozen=True)
class StopJobResponse(HttpMessage):
    fence: GenerationFence
    state: AttemptState = AttemptState.DRAINING

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.state not in {
            AttemptState.DRAINING,
            AttemptState.STOPPED,
            AttemptState.SUCCEEDED,
            AttemptState.FAILED,
        }:
            raise ValueError("stop must be draining or terminal")


@dataclass(frozen=True)
class SupervisorStateSnapshot(_ExecutionState):
    """Atomic local state file. No exit evidence means UNKNOWN after supervisor death."""

    supervisor_pid: Positive
    policy_rev: Count
    authorized_deadline_mono_s: Amount
    hard_deadline_mono_s: Amount
    updated_at_mono_s: Amount
    kill_deadline_mono_s: Amount | None = None
    workload_pid: Positive | None = None
    workload_pgid: Positive | None = None
    workload_start_time_ticks: Count | None = None
    stop_reason: Name | None = None
    error_signature: ErrorSignature | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.authorized_deadline_mono_s >= self.hard_deadline_mono_s:
            raise ValueError("invalid supervisor deadlines")
        if (
            self.kill_deadline_mono_s is not None
            and self.kill_deadline_mono_s > self.hard_deadline_mono_s
        ):
            raise ValueError("kill deadline exceeds hard deadline")
        if self.stopped_before_launch and (
            self.workload_pid is not None
            or self.workload_pgid is not None
            or self.workload_start_time_ticks is not None
        ):
            raise ValueError("pre-launch stop cannot carry workload process identity")


class RuntimeServiceClient(Protocol):
    def healthz(self) -> HealthzResponse: ...
    def start_job(self, request: StartJobRequest) -> StartJobResponse: ...
    def update_policy(self, request: UpdatePolicyRequest) -> UpdatePolicyResponse: ...
    def get_state(self, query: StateQuery) -> RuntimeStateResponse: ...
    def get_logs(self, query: LogsQuery) -> LogsResponse: ...
    def stop_job(self, request: StopJobRequest) -> StopJobResponse: ...


ERROR_RESPONSE_SCHEMA = ErrorResponse.schema()
_HEADERS: dict[str, object] = {
    "type": "object",
    "properties": {"Idempotency-Key": _schema(HeaderToken)},
    "required": ["Idempotency-Key"],
}
# Query schemas describe parsed parameters, before conversion to URL strings.
RUNTIME_API_SCHEMAS: dict[str, dict[str, dict[str, object] | None]] = {
    route: {
        "headers": _HEADERS if body else None,
        "query": query.schema() if query else None,
        "body": body.schema() if body else None,
        "response": response.schema(),
    }
    for route, query, body, response in (
        ("GET /healthz", None, None, HealthzResponse),
        ("POST /jobs", None, StartJobBody, StartJobResponse),
        ("PATCH /policy", None, UpdatePolicyBody, UpdatePolicyResponse),
        ("GET /state", StateQuery, None, RuntimeStateResponse),
        ("GET /logs", LogsQuery, None, LogsResponse),
        ("POST /stop", None, StopJobBody, StopJobResponse),
    )
}
