"""Short polling over a single authenticated provider tunnel per lease."""

from __future__ import annotations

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
from ml_orch.contracts.enums import EventKind as E
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.errors import (
    ErrorResponse,
    GenerationConflictError,
    MlOrchError,
    StorageAuthExpiredError,
    StorageRateLimitError,
    error_from_dict,
)
from ml_orch.contracts.spec_policy import SemanticEvent, TrackState

from .ledger import ControlStateStore
from .state_machines import AttemptStateMachine

T = TypeVar("T", bound=Message)
R = TypeVar("R")


class HttpRuntimeClient(api.RuntimeServiceClient):
    def __init__(self, base_url: str, timeout_s: float = 10) -> None:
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
        req = Request(self.base_url + path, data, headers, method=method)
        try:
            with build_opener(ProxyHandler({})).open(
                req, timeout=self.timeout_s
            ) as reply:
                raw = reply.read(api.MAX_HTTP_PAYLOAD_BYTES + 1)
        except HTTPError as exc:
            with exc:
                try:
                    error = ErrorResponse.from_json(
                        exc.read(api.MAX_HTTP_PAYLOAD_BYTES + 1)
                    )
                except ValueError:
                    if 400 <= exc.code < 500:
                        rejection = MlOrchError(f"HTTP {exc.code}")
                        rejection.http_status = exc.code
                        raise rejection from exc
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


class HttpBroker:
    def __init__(
        self,
        provider: ComputeProvider,
        store: ControlStateStore,
        *,
        remote_port: int = 8080,
        clock: Callable[[], float] = time.monotonic,
        client_factory: Callable[[str], api.RuntimeServiceClient] = HttpRuntimeClient,
    ) -> None:
        self.provider = provider
        self.store = store
        self.remote_port = remote_port
        self.clock = clock
        self.client_factory = client_factory
        self.clients: dict[str, api.RuntimeServiceClient] = {}
        self.last_seen: dict[api.GenerationFence, float] = {}
        self.events: list[SemanticEvent] = []
        self.logs: dict[str, api.LogsResponse] = {}
        self._observed: dict[api.GenerationFence, api.RuntimeStateResponse] = {}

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

    def disconnect(self, lease_id: str) -> None:
        self.clients.pop(lease_id, None)
        self.provider.disconnect(lease_id)

    def call(
        self, lease_id: str, operation: Callable[[api.RuntimeServiceClient], R]
    ) -> R:
        with self.store.lock:
            for force in (False, True):
                try:
                    if force or lease_id not in self.clients:
                        url = self.provider.connect(
                            lease_id, self.remote_port, force=force
                        )
                        self.clients[lease_id] = self.client_factory(url)
                    return operation(self.clients[lease_id])
                except Exception as exc:
                    if force:
                        try:
                            self.disconnect(lease_id)
                        except (OSError, MlOrchError, RuntimeError):
                            pass
                    if not (
                        isinstance(exc, (OSError, HTTPException))
                        or (isinstance(exc, RuntimeError) and "429" in str(exc))
                    ):
                        raise
                    self.clients.pop(lease_id, None)
                    if force:
                        raise ConnectionError("runtime transport unavailable") from exc
            raise AssertionError("unreachable")

    def poll_once(
        self, lease_id: str, fence: api.GenerationFence, *, log_offset: int | None = 0
    ) -> api.RuntimeStateResponse | None:
        with self.store.lock:
            track = next(
                (
                    t
                    for t in self.store.data.tracks.values()
                    if t.attempt_id == fence.attempt_id
                ),
                None,
            )
            if not track or lease_id != fence.lease_id:
                raise GenerationConflictError()
            key = track.track_id
            t, a, lease = self.store.current(key)
            fence.require_current(a.fence(lease))
            if AttemptStateMachine.is_terminal(a.state):
                return None
            before = self.store.state(key)
            seen = self.last_seen.setdefault(fence, self.clock())
            query = api.StateQuery(lease_id, a.attempt_id, a.generation)
            try:
                state = self.call(lease_id, lambda c: c.get_state(query))
            except GenerationConflictError:
                raise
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
                return None
            state.fence.require_current(fence)
            self.last_seen[fence] = self.clock()
            # A node exit is evidence to reconcile, never proof of publication.
            observed = state.state
            if AttemptStateMachine.is_terminal(observed):
                observed = A.UNKNOWN
            if observed is A.UNKNOWN and lease.state is L.OCCUPIED:
                lease = lease.transition(L.UNKNOWN)
            elif observed is not A.UNKNOWN and lease.state is L.UNKNOWN:
                lease = lease.transition(L.OCCUPIED)
            if (
                observed != a.state
                or lease.state != before.lease_state
                or not a.start_accepted
            ):
                self.store.save(
                    attempt=replace(a, state=observed, start_accepted=True), lease=lease
                )
                self.changes(before)
            prev = self._observed.get(fence)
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
            self._observed[fence] = state
            if log_offset is not None:
                previous = self.logs.get(lease_id) if prev else None
                logs = api.LogsQuery(
                    lease_id,
                    a.attempt_id,
                    a.generation,
                    log_offset,
                    65536,
                    previous.stream_id if previous else None,
                )
                try:
                    self.logs[lease_id] = self.call(
                        lease_id, lambda c: c.get_logs(logs)
                    )
                except GenerationConflictError:
                    raise
                except (OSError, MlOrchError, RuntimeError, ValueError):
                    pass  # Optional logs do not invalidate a successful heartbeat.
            return state
