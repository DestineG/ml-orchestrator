"""HTTP DTOs. Idempotency keys travel as Idempotency-Key headers at the transport boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, ClassVar, Protocol

from . import Amount, Count, Message, Name, Positive
from .compute import GPUInfo
from .enums import AttemptState, IsolationMode, TrustLevel
from .errors import (
    GenerationConflictError,
    PolicyRevConflictError,
    ProtocolVersionMismatchError,
)
from .spec_policy import ExperimentPolicy, ExperimentSpec
from .storage import ObjectRef
from .workload import EXIT_GRACEFUL_STOP, EXIT_OK

PROTOCOL_VERSION = "1.0-rc"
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
    supports_self_release: bool
    protocol_version: Name

    def require_compatible(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolVersionMismatchError(self.protocol_version)


@dataclass(frozen=True)
class _PolicyRequest(HttpMessage):
    fence: GenerationFence
    policy: ExperimentPolicy
    authorized_until: Amount
    hard_deadline: Amount

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.authorized_until >= self.hard_deadline:
            raise ValueError("authorized_until must precede hard_deadline")


@dataclass(frozen=True)
class StartJobRequest(_PolicyRequest):
    idempotency_key: Name
    track_id: Name
    spec: ExperimentSpec
    resume_from: ObjectRef | None = None


@dataclass(frozen=True)
class StartJobResponse(HttpMessage):
    http_status: ClassVar[int] = 202
    fence: GenerationFence
    state: Annotated[AttemptState, ("const", "PREPARING")] = AttemptState.PREPARING


@dataclass(frozen=True)
class UpdatePolicyRequest(_PolicyRequest):
    if_policy_rev: Count

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.policy.policy_rev != self.if_policy_rev + 1:
            raise PolicyRevConflictError(
                "replacement policy must increment revision by one"
            )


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


@dataclass(frozen=True)
class _ExecutionState(Message):
    fence: GenerationFence
    state: AttemptState
    exit_code: int | None
    exit_signal: Positive | None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.exit_code is not None and self.exit_signal is not None:
            raise ValueError("exit code and signal are mutually exclusive")
        if self.state is AttemptState.SUCCEEDED and self.exit_code != EXIT_OK:
            raise ValueError("missing successful exit")
        if self.state is AttemptState.STOPPED and self.exit_code != EXIT_GRACEFUL_STOP:
            raise ValueError("missing graceful exit")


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
    latest_manifest_ref: ObjectRef | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)
    error_signature: Name | None = None


@dataclass(frozen=True)
class LogsQuery(HttpMessage):
    fence: GenerationFence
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
class StopJobRequest(HttpMessage):
    idempotency_key: Name
    fence: GenerationFence
    drain_timeout_s: Count


@dataclass(frozen=True)
class StopJobResponse(HttpMessage):
    fence: GenerationFence
    state: Annotated[AttemptState, ("const", "DRAINING")] = AttemptState.DRAINING


@dataclass(frozen=True)
class SupervisorStateSnapshot(_ExecutionState):
    """Atomic local state file. No exit evidence means UNKNOWN after supervisor death."""

    supervisor_pid: Positive
    workload_pid: Positive | None
    authorized_until: Amount
    hard_deadline: Amount
    updated_at_s: Amount

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.authorized_until >= self.hard_deadline:
            raise ValueError("invalid supervisor deadlines")


class RuntimeServiceClient(Protocol):
    def healthz(self) -> HealthzResponse: ...
    def start_job(self, request: StartJobRequest) -> StartJobResponse: ...
    def update_policy(self, request: UpdatePolicyRequest) -> UpdatePolicyResponse: ...
    def get_state(self, fence: GenerationFence) -> RuntimeStateResponse: ...
    def get_logs(self, query: LogsQuery) -> LogsResponse: ...
    def stop_job(self, request: StopJobRequest) -> StopJobResponse: ...


RUNTIME_API_SCHEMAS = {
    route: {"request": request.schema(), "response": response.schema()}
    for route, request, response in (
        ("GET /healthz", HttpMessage, HealthzResponse),
        ("POST /jobs", StartJobRequest, StartJobResponse),
        ("PATCH /policy", UpdatePolicyRequest, UpdatePolicyResponse),
        ("GET /state", GenerationFence, RuntimeStateResponse),
        ("GET /logs", LogsQuery, LogsResponse),
        ("POST /stop", StopJobRequest, StopJobResponse),
    )
}
