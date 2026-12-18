"""Short polling over a single authenticated provider tunnel per lease."""

from __future__ import annotations

import inspect
import os
import time
from collections.abc import Callable
from dataclasses import replace
from http.client import HTTPException
from typing import TypeVar
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from ml_orch.contracts import Message
from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import ComputeProvider
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import BillingUnit as B
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.errors import (
    ErrorResponse,
    GenerationConflictError,
    MlOrchError,
    StorageAuthExpiredError,
    StorageRateLimitError,
    TargetUnavailableError,
    error_from_dict,
)
from ml_orch.contracts.spec_policy import SemanticEvent, TrackState, UsageSummary

from .ledger import AttemptRecord, BudgetLedger, ControlStateStore
from .state_machines import AttemptStateMachine
from .targets import TargetResolver

T = TypeVar("T", bound=Message)
R = TypeVar("R")


class InvalidRequestError(ValueError):
    """Definitive request rejection, independent of transport availability."""


class HttpRuntimeClient(api.RuntimeServiceClient):
    def __init__(
        self,
        base_url: str,
        timeout_s: float = 10,
        *,
        auth_token: str | None = None,
        expected_bundle_sha256: str | None = None,
    ) -> None:
        self.auth_token = auth_token
        self.expected_bundle_sha256 = expected_bundle_sha256 or os.getenv(
            "ML_ORCH_EXPECTED_BUNDLE_SHA256"
        )
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _send(
        self,
        path: str,
        response: type[T],
        method: str = "GET",
        request: api.StartJobRequest
        | api.StopJobRequest
        | api.UpdatePolicyRequest
        | None = None,
    ) -> T:
        headers = {}
        data = None
        if request:
            headers = {
                "Content-Type": "application/json",
                "Idempotency-Key": request.idempotency_key,
            }
            data = request.body.to_json()
        if self.auth_token:
            headers["Authorization"] = "Bearer " + self.auth_token
        req = Request(self.base_url + path, data, headers, method=method)
        try:
            with build_opener(ProxyHandler({})).open(
                req, timeout=self.timeout_s
            ) as reply:
                if (
                    self.expected_bundle_sha256
                    and reply.headers.get("X-ML-Orch-Runtime-SHA256")
                    != self.expected_bundle_sha256
                ):
                    raise ConnectionError("runtime bundle SHA-256 mismatch")
                raw = reply.read(api.MAX_HTTP_PAYLOAD_BYTES + 1)
        except HTTPError as exc:
            with exc:
                try:
                    error = ErrorResponse.from_json(
                        exc.read(api.MAX_HTTP_PAYLOAD_BYTES + 1)
                    )
                except ValueError:
                    if exc.code in (400, 422):
                        raise InvalidRequestError(f"HTTP {exc.code}") from exc
                    if 400 <= exc.code < 500:
                        raise ValueError(f"HTTP {exc.code}") from exc
                    raise ConnectionError(f"unexpected HTTP {exc.code}") from exc
                raise error_from_dict(error.to_dict()) from exc
        return response.from_json(raw)

    def healthz(self) -> api.HealthzResponse:
        return self._send("/healthz", api.HealthzResponse)

    def start_job(self, request: api.StartJobRequest) -> api.StartJobResponse:
        return self._send("/jobs", api.StartJobResponse, "POST", request)

    def update_policy(
        self, request: api.UpdatePolicyRequest
    ) -> api.UpdatePolicyResponse:
        return self._send("/policy", api.UpdatePolicyResponse, "PATCH", request)

    def stop_job(self, request: api.StopJobRequest) -> api.StopJobResponse:
        return self._send("/stop", api.StopJobResponse, "POST", request)

    def get_state(self, query: api.StateQuery) -> api.RuntimeStateResponse:
        return self._send(
            "/state?" + urlencode(query.to_query_params()), api.RuntimeStateResponse
        )

    def get_logs(self, query: api.LogsQuery) -> api.LogsResponse:
        return self._send(
            "/logs?" + urlencode(query.to_query_params()), api.LogsResponse
        )


class ClientPool(dict[tuple[str, str], api.RuntimeServiceClient]):
    def __getitem__(self, key: tuple[str, str] | str) -> api.RuntimeServiceClient:
        # Preserve default-target lookups without duplicate entries.
        return super().__getitem__(("default", key) if isinstance(key, str) else key)


def _peak(*values: int | None) -> int | None:
    return max((v for v in values if v is not None), default=None)


def _accumulate(
    attempt: AttemptRecord, state: api.RuntimeStateResponse
) -> AttemptRecord:
    sample = state.telemetry
    prev = attempt.summary or UsageSummary()
    if (
        sample.sample_seq is None
        or sample.sample_seq <= prev.last_seq
        or (
            sample.sample_age_ms is not None
            and sample.sample_age_ms > 15000
            and not AttemptStateMachine.is_terminal(state.state)
        )
    ):
        return attempt
    count = attempt.gpu_samples
    mean = prev.mean_gpu_pct
    if sample.gpu_utilization_pct is not None:
        count += 1
        mean = (mean or 0.0) + (sample.gpu_utilization_pct - (mean or 0.0)) / count
    summary = UsageSummary(
        samples=prev.samples + 1,
        mean_gpu_pct=mean,
        peak_gpu_bytes=_peak(prev.peak_gpu_bytes, sample.gpu_used_bytes),
        peak_ram_bytes=_peak(
            prev.peak_ram_bytes, sample.memory_peak_bytes, sample.memory_current_bytes
        ),
        peak_cpu_millicores=_peak(prev.peak_cpu_millicores, sample.cpu_millicores),
        oom_kills=_peak(prev.oom_kills, sample.oom_kills),
        last_seq=sample.sample_seq,
    )
    return replace(attempt, summary=summary, gpu_samples=count)


class HttpBroker:
    def __init__(
        self,
        provider: ComputeProvider | None,
        store: ControlStateStore,
        *,
        remote_port: int = 8080,
        clock: Callable[[], float] = time.monotonic,
        client_factory: Callable[..., api.RuntimeServiceClient] = HttpRuntimeClient,
    ) -> None:
        self.resolver: TargetResolver | None = None
        self.provider = provider
        self.store = store
        self.remote_port = remote_port
        self.clock = clock
        self.client_factory = client_factory
        self.clients = ClientPool()
        self.last_seen: dict[tuple[str, api.GenerationFence], float] = {}
        self.events: list[SemanticEvent] = []
        self.logs: dict[tuple[str, str], api.LogsResponse] = {}
        self.log_cursors: dict[tuple[str, api.GenerationFence], str] = {}
        self._observed: dict[
            tuple[str, api.GenerationFence], api.RuntimeStateResponse
        ] = {}

    def emit(self, track_id: str, kind: E, message: str) -> None:
        state = self.store.state(track_id)
        self.events.append(
            SemanticEvent(
                track_id, kind, time.time(), message, state.attempt_id, state.generation
            )
        )

    def changes(self, before: TrackState) -> None:
        key = before.track_id
        after = self.store.state(key)
        if before.lease_state != after.lease_state and after.lease_state:
            self.emit(key, E.LEASE_STATE_CHANGED, after.lease_state.value)
        if before.attempt_state != after.attempt_state:
            self.emit(key, E.ATTEMPT_STATE_CHANGED, after.attempt_state.value)
            if after.attempt_state is A.FROZEN_CONFLICT:
                self.emit(key, E.FROZEN_CONFLICT, "conflicting terminal evidence")
            elif (
                AttemptStateMachine.is_terminal(after.attempt_state)
                and after.latest_manifest_ref
                and after.attempt_state is not A.LOST
            ):
                self.emit(
                    key, E.TERMINAL_COMMITTED, after.latest_manifest_ref.object_id
                )
        if before.policy_rev != after.policy_rev:
            self.emit(key, E.POLICY_UPDATED, str(after.policy_rev))

    def _binding(self, target_id: str) -> tuple[ComputeProvider, int]:
        if self.resolver:
            target = self.resolver.resolve(target_id)
            return target.provider, target.remote_port
        if self.provider is None or target_id != "default":
            raise ValueError("missing broker provider")
        return self.provider, self.remote_port

    def disconnect(self, lease_id: str, *, target_id: str = "default") -> None:
        key = (target_id, lease_id)
        with self.store.mutex("lease", repr(key)):
            self.clients.pop(key, None)
            self._binding(target_id)[0].disconnect(lease_id)

    def call(
        self,
        lease_id: str,
        operation: Callable[[api.RuntimeServiceClient], R],
        *,
        target_id: str = "default",
        on_retry: Callable[[], None] | None = None,
    ) -> R:
        key = (target_id, lease_id)
        with self.store.mutex("lease", repr(key)):
            provider, port = self._binding(target_id)
            for force in (False, True):
                try:
                    if force or key not in self.clients:
                        options = getattr(provider, "runtime_client_options", None)
                        try:
                            kwargs = options(lease_id) if options else {}
                        except TargetUnavailableError as exc:
                            # Credential lookup can encounter the same outage as connect.
                            raise ConnectionError(
                                "runtime options unavailable"
                            ) from exc
                        url = provider.connect(lease_id, port, force=force)
                        if kwargs:
                            try:
                                inspect.signature(self.client_factory).bind(
                                    url, **kwargs
                                )
                            except TypeError:
                                kwargs = {}
                        self.clients[key] = self.client_factory(url, **kwargs)
                    return operation(self.clients[key])
                except Exception as exc:
                    if force:
                        try:
                            self.disconnect(lease_id, target_id=target_id)
                        except (OSError, MlOrchError, RuntimeError):
                            pass
                    if not (
                        isinstance(exc, (OSError, HTTPException))
                        or (isinstance(exc, RuntimeError) and "429" in str(exc))
                    ):
                        raise
                    self.clients.pop(key, None)
                    if not force and on_retry:
                        on_retry()
                    if force:
                        raise ConnectionError("runtime transport unavailable") from exc
            raise AssertionError("unreachable")

    def poll_once(
        self, lease_id: str, fence: api.GenerationFence, *, log_offset: int | None = 0
    ) -> api.RuntimeStateResponse | None:
        with self.store.lock:
            attempt = self.store.data.attempts.get(fence.attempt_id)
            if not attempt or not attempt.track_id or lease_id != fence.lease_id:
                raise GenerationConflictError()
            key = attempt.track_id
        with self.store.track_lock(key):
            t, a, lease = self.store.current(key)
            a.require_active_on(lease)
            cursor = (t.target_id, fence)
            fence.require_current(a.fence(lease))
            if AttemptStateMachine.is_terminal(a.state):
                return None
            before = self.store.state(key)
            seen = self.last_seen.setdefault(cursor, self.clock())
            query = api.StateQuery(lease_id, a.attempt_id, a.generation)
            try:
                state = self.call(
                    lease_id, lambda c: c.get_state(query), target_id=t.target_id
                )
                state.fence.require_current(fence)
            except (
                OSError,
                MlOrchError,
                RuntimeError,
                ValueError,
                HTTPException,
            ) as exc:
                if isinstance(exc, (StorageAuthExpiredError, StorageRateLimitError)):
                    self.emit(key, E.STORAGE_WARNING, str(exc))
                if (
                    self.clock() - seen >= t.policy.heartbeat_timeout_s
                    and lease.state is L.OCCUPIED
                ):
                    self.store.save(
                        attempt=replace(a, state=A.UNKNOWN),
                        lease=lease.transition(L.UNKNOWN),
                    )
                    self.emit(key, E.HEARTBEAT_TIMEOUT, "runtime unreachable")
                    self.changes(before)
                if isinstance(exc, GenerationConflictError):
                    raise
                return None
            with self.store.lock:
                self.store.validate_operation()
            self.last_seen[cursor] = self.clock()
            # A node exit is evidence to reconcile, never proof of publication.
            observed = state.state
            if AttemptStateMachine.is_terminal(observed):
                observed = A.UNKNOWN
            if observed is A.UNKNOWN and lease.state is L.OCCUPIED:
                lease = lease.transition(L.UNKNOWN)
            elif observed is not A.UNKNOWN and lease.state is L.UNKNOWN:
                lease = lease.transition(L.OCCUPIED)
            confirmed = False
            if a.pending_policy:
                if (
                    state.policy_rev == a.pending_policy.body.policy.policy_rev
                    and a.pending_reservation is not None
                ):
                    t = replace(t, policy=a.pending_policy.body.policy)
                    committed = a.pending_reservation
                    target = (
                        self.resolver.resolve(t.target_id) if self.resolver else None
                    )
                    provider = target.provider if target else self.provider
                    if (
                        provider is not None
                        and provider.capabilities().billing_unit is not B.NONE
                    ):
                        start = (
                            lease.segment_started_at_s
                            if lease.segment_started_at_s is not None
                            else lease.acquired_at_s
                        )
                        elapsed = (
                            max(0.0, time.time() - start) if start is not None else 0.0
                        )
                        ceiling = max(
                            a.reserved_budget,
                            a.previous_reservation or 0.0,
                            a.pending_reservation,
                        )
                        accrued = min(
                            ceiling,
                            lease.estimated_rate_per_hour * (elapsed + 60.0) / 3600.0,
                        )
                        committed = max(committed, accrued)
                    lease = lease.with_cap(committed)
                    if target is not None:
                        lease = BudgetLedger._configure(lease, t, target)
                    a = replace(a, reserved_budget=committed)
                    confirmed = True
                elif (
                    state.policy_rev == t.policy.policy_rev
                    and a.previous_reservation is not None
                    and (
                        state.state is A.DRAINING
                        or AttemptStateMachine.is_terminal(state.state)
                    )
                ):
                    # An old revision is conclusive only once mutations are frozen.
                    lease = lease.with_cap(a.previous_reservation)
                    a = replace(a, reserved_budget=a.previous_reservation)
                    confirmed = True
                if confirmed:
                    a = a.clear_pending_policy()
            with self.store.lock:
                self.store.validate_operation()
                _, current, owner = self.store.current(key)
                current.require_active_on(owner)
                sample = state.telemetry
                warn = (
                    t.spec.hardware.gpu_count > 0
                    and state.state is A.RUNNING
                    and not current.low_util_warned
                    and sample.sample_age_ms is not None
                    and sample.sample_age_ms <= 15000
                    and sample.low_util_s is not None
                    and sample.low_util_s >= 300
                )
                updated = replace(
                    _accumulate(a, state),
                    state=observed,
                    start_accepted=True,
                    low_util_warned=current.low_util_warned or warn,
                )
                if confirmed or updated != current or lease != owner:
                    self.store.save(track=t, attempt=updated, lease=lease)
                    if warn:
                        self.events.append(
                            SemanticEvent(
                                key,
                                E.LOW_UTILIZATION_WARNING,
                                time.time(),
                                f"Low GPU utilization for {sample.low_util_s} seconds",
                                current.attempt_id,
                                current.generation,
                            )
                        )
                    if (
                        observed != current.state
                        or lease.state != owner.state
                        or confirmed
                    ):
                        self.changes(before)
            prev = self._observed.get(cursor)
            if (
                state.latest_object_ref
                and (not prev or prev.latest_object_ref != state.latest_object_ref)
                and not AttemptStateMachine.is_terminal(state.state)
            ):
                self.emit(
                    key, E.CHECKPOINT_COMMITTED, state.latest_object_ref.object_id
                )
            if (
                prev
                and prev.policy_rev != state.policy_rev
                and t.policy.policy_rev != state.policy_rev
            ):
                self.emit(key, E.POLICY_UPDATED, str(state.policy_rev))
            if (
                state.error_signature
                and (not prev or state.error_signature != prev.error_signature)
                and "storage" in state.error_signature.lower()
            ):
                self.emit(key, E.STORAGE_WARNING, state.error_signature)
            self._observed[cursor] = state
            if log_offset is not None:
                logs = api.LogsQuery(
                    lease_id,
                    a.attempt_id,
                    a.generation,
                    log_offset,
                    65536,
                    self.log_cursors.get(cursor),
                )
                try:
                    result = self.call(
                        lease_id, lambda c: c.get_logs(logs), target_id=t.target_id
                    )
                    with self.store.lock:
                        self.store.validate_operation()
                    self.logs[t.target_id, lease_id] = result
                    self.log_cursors[cursor] = result.stream_id
                except GenerationConflictError:
                    raise
                except (OSError, MlOrchError, RuntimeError, ValueError):
                    pass  # Optional logs do not invalidate a successful heartbeat.
            return state
