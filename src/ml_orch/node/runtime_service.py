"""One active attempt per node. The atomic WAL doubles as watchdog control."""

from __future__ import annotations

import argparse
import codecs
import ctypes
import errno
import hashlib
import hmac
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

from ml_orch.bootstrap.pyz import current_runtime_bundle_sha256
from ml_orch.contracts import Message, canonical_json, truncate_error_signature
from ml_orch.contracts.compute import GPUInfo
from ml_orch.contracts.enums import AttemptState as State
from ml_orch.contracts.enums import (
    IsolationMode,
    ManifestKind,
    ObjectPackaging,
    TrustLevel,
)
from ml_orch.contracts.errors import (
    AttemptNotFoundError,
    ErrorResponse,
    GenerationConflictError,
    IdempotencyConflictError,
    MlOrchError,
    PathSecurityError,
    PolicyFrozenError,
    PolicyRevConflictError,
    StorageAuthExpiredError,
    StorageIntegrityError,
    UnsupportedCapabilityError,
)
from ml_orch.contracts.runtime_api import (
    MAX_HTTP_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    GenerationFence,
    HealthzResponse,
    LogsQuery,
    LogsResponse,
    RuntimeStateResponse,
    StartJobBody,
    StartJobRequest,
    StartJobResponse,
    StateQuery,
    StopJobBody,
    StopJobRequest,
    StopJobResponse,
    SupervisorStateSnapshot,
    Telemetry,
    UpdatePolicyBody,
    UpdatePolicyRequest,
    UpdatePolicyResponse,
)
from ml_orch.contracts.spec_policy import ExperimentPolicy
from ml_orch.contracts.storage import (
    CommitManifestRequest,
    DownloadRequest,
    ManifestDocument,
    ObjectRef,
    StorageProxyClient,
    UploadRequest,
)
from ml_orch.contracts.workload import (
    ProgressReport,
    WorkloadEnv,
    WorkloadResult,
    validate_checkpoint_path,
)

from .idle_guard import IdleGuard
from .job_supervisor import acquire_lock, atomic_write, read_state
from .resources import discover_resources, probe_gpus
from .storage_proxy import StorageProxyCore, bind_policy
from .telemetry import (
    Probe,
    TelemetrySampler,
    counter,
    current_group,
    launch_oom_baseline,
)

TERMINAL = {State.SUCCEEDED, State.FAILED, State.STOPPED}


class _ControlDiskFull(OSError):
    pass


class RingLogBuffer:
    def __init__(self, capacity: int = 1048576, stream_id: str | None = None):
        if capacity < 1:
            raise ValueError("capacity")
        self.capacity = capacity
        self.stream_id = stream_id or uuid4().hex
        self._lock = threading.RLock()
        self._data = bytearray()
        self.next_offset = 0

    @property
    def earliest_offset(self) -> int:
        with self._lock:
            return self.next_offset - len(self._data)

    @property
    def truncated(self) -> bool:
        return self.earliest_offset > 0

    def append(self, data: bytes) -> None:
        with self._lock:
            self.next_offset += len(data)
            self._data.extend(data[-self.capacity :])
            del self._data[: -self.capacity]

    def read(
        self, offset: int, limit: int, stream_id: str | None = None
    ) -> LogsResponse:
        with self._lock:
            first = self.earliest_offset
            reset = (
                stream_id not in (None, self.stream_id)
                or offset < first
                or offset > self.next_offset
            )
            start = first if reset else offset
            pos = start - first
            raw = bytes(self._data[pos : pos + min(limit, MAX_HTTP_PAYLOAD_BYTES)])

        def boundary(n: int) -> int:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            decoder.decode(raw[max(0, n - 4) : n], final=False)
            pending, _ = decoder.getstate()
            return n - len(pending) or n

        def pack(n: int) -> LogsResponse:
            return LogsResponse(
                self.stream_id,
                first,
                start + n,
                reset,
                raw[:n].decode("utf-8", "replace"),
            )

        lo, hi = 0, len(raw)
        try:
            return pack(boundary(hi))
        except ValueError:
            pass
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                pack(mid)
                lo = mid
            except ValueError:
                hi = mid - 1
        return pack(boundary(lo))


def _signature(exc: Exception) -> str:
    return truncate_error_signature(str(exc), max_bytes=256) or type(exc).__name__


T = TypeVar("T")


def _boot_id() -> str:
    with suppress(OSError):
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return str(round(time.time() - time.monotonic()))


def _ids(visible: str | None) -> tuple[str, ...] | None:
    if visible is None:
        return None
    return tuple(i.strip() for i in visible.split(",") if i.strip())


def _gpu_probe(assigned: str | None = None) -> tuple[GPUInfo, ...]:
    if assigned is None:
        assigned = os.getenv("ML_ORCH_GPU_IDS", os.getenv("CUDA_VISIBLE_DEVICES"))
    devices = probe_gpus(_ids(assigned))
    return tuple(
        GPUInfo(d.device_id, d.model, d.free_bytes, d.healthy, d.total_bytes)
        for d in devices or ()
        if d.free_bytes is not None
    )


def _pack_state(data: dict[str, Any]) -> RuntimeStateResponse:
    # Message.__post_init__ checks the length of canonical to_json() on each attempt.
    def pack() -> RuntimeStateResponse | None:
        try:
            return RuntimeStateResponse.from_dict(data)
        except ValueError as exc:
            if not str(exc).startswith("RuntimeStateResponse exceeds "):
                raise
            return None

    if result := pack():
        return result
    data["latest_object_ref"] = None
    if result := pack():
        return result
    sample: Telemetry = data["telemetry"]
    data["telemetry"] = Telemetry(
        sample_seq=sample.sample_seq,
        sample_age_ms=sample.sample_age_ms,
        low_util_s=sample.low_util_s,
        gpu_utilization_pct=sample.gpu_utilization_pct,
        global_step=sample.global_step,
    )
    if result := pack():
        return result
    # Search character prefixes. Escaping can change their encoded byte cost.
    signature = data["error_signature"] or ""
    lo, hi = 1, len(signature)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        data["error_signature"] = signature[:mid].rstrip()
        if result := pack():
            best = result
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best
    data["error_signature"] = None
    if result := pack():
        return result
    for key in (
        "latest_manifest_id",
        "latest_manifest_sha256",
        "last_committed_checkpoint_age_s",
    ):
        data[key] = None
    if result := pack():
        return result
    data["telemetry"] = Telemetry()
    return RuntimeStateResponse.from_dict(data)


def _isolation() -> IsolationMode:
    if sys.platform == "linux":
        if Path("/sys/fs/cgroup/cgroup.controllers").exists() and os.access(
            "/sys/fs/cgroup", os.W_OK
        ):
            return IsolationMode.CGROUP_V2
        with suppress(AttributeError, OSError):
            if ctypes.CDLL(None).prctl(37, ctypes.byref(ctypes.c_int()), 0, 0, 0) == 0:
                return IsolationMode.SUBREAPER_PGID
    return IsolationMode.PGID if os.name == "posix" else IsolationMode.NONE


class _Detached(Exception):
    pass


class RuntimeService:
    """Own one state directory. close() detaches without stopping the watchdog."""

    def __init__(
        self,
        state_dir: Path,
        storage_proxy: StorageProxyClient,
        *,
        lease_id: str | None = None,
        lease_epoch: int = 0,
        expected_lease_id: str | None = None,
        expected_track_id: str | None = None,
        expected_attempt_id: str | None = None,
        expected_generation: int | None = None,
        gpu_ids: tuple[str, ...] | None = None,
        prepare_timeout_s: float = 300.0,
        lease_expires_at_s: float | None = None,
        remote_prefix: str | None = None,
        log_capacity: int = 1048576,
        storage_failure_tolerance_s: float = 60,
        storage_drain_timeout_s: int = 30,
        poll_interval_s: float = 0.1,
        supports_self_release: bool = False,
        gpu_probe: Callable[[], tuple[GPUInfo, ...]] | None = None,
        telemetry_probe: Probe = probe_gpus,
        telemetry_interval_s: float = 5.0,
        isolation_mode: IsolationMode | None = None,
        on_terminal: Callable[[State], None] | None = None,
        idle_guard: IdleGuard | None = None,
        idle_watchdog_timeout_s: float | None = None,
        handoff_token: str | None = None,
        max_disk_log_bytes: int = 16 * 1048576,
    ):
        if max_disk_log_bytes <= 0:
            raise ValueError("max_disk_log_bytes")
        self.root = Path(state_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.wal_path = self.root / "runtime_wal.json"
        self.lock_path = self.root / "job.lock"
        self.proxy = storage_proxy
        self.lease_epoch = lease_epoch
        self.idle_guard = idle_guard
        self.idle_watchdog_timeout_s = (
            idle_watchdog_timeout_s
            if idle_watchdog_timeout_s is not None
            else float(os.getenv("ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S", "0"))
        )
        boot_ttl = float(os.getenv("ML_ORCH_IDLE_TTL_S", "0"))
        self._idle_watchdog_margin_s = (
            max(0.0, self.idle_watchdog_timeout_s - boot_ttl)
            if self.idle_watchdog_timeout_s > 0 and boot_ttl > 0
            else 0.0
        )
        self.handoff_token = handoff_token or os.getenv("ML_ORCH_HANDOFF_TOKEN") or None
        self.lease_id = expected_lease_id or lease_id or os.getenv("ML_ORCH_LEASE_ID")
        self.track_id = expected_track_id or os.getenv("ML_ORCH_TRACK_ID")
        self.attempt_id = expected_attempt_id or os.getenv("ML_ORCH_ATTEMPT_ID")
        self.generation = expected_generation
        if self.generation is None and "ML_ORCH_GENERATION" in os.environ:
            self.generation = int(os.environ["ML_ORCH_GENERATION"])
        self.expiry = lease_expires_at_s
        if self.expiry is None and "ML_ORCH_LEASE_EXPIRES_AT_S" in os.environ:
            self.expiry = float(os.environ["ML_ORCH_LEASE_EXPIRES_AT_S"])
        if self.expiry is not None and not math.isfinite(self.expiry):
            raise ValueError("invalid lease expiry")
        if not math.isfinite(prepare_timeout_s) or prepare_timeout_s <= 0:
            raise ValueError("prepare_timeout_s")
        self.prepare_timeout_s = prepare_timeout_s
        self.remote_prefix = remote_prefix
        self.capacity = log_capacity
        self.tolerance = storage_failure_tolerance_s
        self.grace = storage_drain_timeout_s
        self.poll = poll_interval_s
        self.release = supports_self_release
        self.visible = (
            ",".join(gpu_ids)
            if gpu_ids is not None
            else os.getenv("ML_ORCH_GPU_IDS", os.getenv("CUDA_VISIBLE_DEVICES"))
        )
        self.gpu_probe = gpu_probe or partial(_gpu_probe, self.visible)
        self._sampler: TelemetrySampler | None = None
        self._telemetry_probe = telemetry_probe
        self._telemetry_interval = telemetry_interval_s
        mode = os.getenv("ML_ORCH_ISOLATION_MODE")
        self.isolation = isolation_mode or (
            IsolationMode(mode) if mode else _isolation()
        )
        self.on_terminal = on_terminal
        self.disk_cap = max_disk_log_bytes
        self.oldest_pending_upload_mono_s: float | None = None
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.wal: dict[str, Any] = {}
        self.logs = RingLogBuffer(log_capacity)
        self.ready = True
        self._owner = acquire_lock(self.root / "runtime.lock")
        try:
            self._restore()
        except BaseException:
            self._owner.close()
            raise

    def _check_binding(self, body: StartJobBody) -> None:
        f = body.fence
        for expected, actual in (
            (self.lease_epoch, body.lease_epoch),
            (self.lease_id, f.lease_id),
            (self.track_id, body.track_id),
            (self.attempt_id, f.attempt_id),
            (self.generation, f.generation),
        ):
            if expected is not None and expected != actual:
                raise GenerationConflictError()

    def _restore(self) -> None:
        if self.wal_path.exists():
            self.wal = json.loads(self.wal_path.read_bytes())
            self._bind()
            self._tail()
            if self.state in TERMINAL:
                self._release_pending()
            if self.state not in TERMINAL and self.state != State.UNKNOWN:
                if self.wal.get("boot_id") != _boot_id():
                    self._save(
                        state=State.UNKNOWN,
                        error="boot_changed",
                        authorized_deadline_mono_s=0,
                        hard_deadline_mono_s=0,
                    )
                else:
                    if self.expiry is not None:
                        remaining = self.expiry - time.time()
                        if remaining <= 0:
                            self._drain("lease_expired", 0)
                        else:
                            ceiling = time.monotonic() + remaining
                            hard = min(ceiling, self.wal["hard_deadline_mono_s"])
                            self._save(
                                expiry=min(ceiling, self.wal.get("expiry") or ceiling),
                                hard_deadline_mono_s=hard,
                                authorized_deadline_mono_s=min(
                                    self.wal["authorized_deadline_mono_s"],
                                    math.nextafter(hard, 0),
                                ),
                            )
                    if self.state == State.RUNNING:
                        self._start_sampling()
                    self._start_runner()

    def _start_sampling(self) -> None:
        group = self.wal.get("resource_group")
        self._sampler = TelemetrySampler(
            self.body.fence,
            _ids(self.visible),
            gpu_count=self.body.spec.hardware.gpu_count,
            workload_pid=self.wal.get("workload_pid"),
            group=Path(group) if group else None,
            oom_baseline=self.wal.get("oom_baseline"),
            interval_s=self._telemetry_interval,
            probe_fn=self._telemetry_probe,
            # A new runtime on the same boot must exceed the controller's durable last_seq.
            initial_seq=time.monotonic_ns(),
            previous=Telemetry.from_dict(self.wal.get("usage", {})),
        )
        self._sampler.start()

    def _bind(self) -> None:
        if self._sampler:
            self._sampler.stop()
            self._sampler = None
        self.body = StartJobBody.from_dict(self.wal["body"])
        self._check_binding(self.body)
        self._attached = time.monotonic()
        self.work = self.root / self.wal["stream"]
        self.work.mkdir(exist_ok=True)
        self.snapshot = self.work / "supervisor_state.json"
        self.log_path = self.work / "workload.log"
        self.logs = RingLogBuffer(self.capacity, self.wal["stream"])
        self.prefix = self.wal["prefix"]
        if isinstance(self.proxy, StorageProxyCore):
            self.proxy.bind_attempt(self.body, self.work)
        self.last_heartbeat = time.monotonic()

    @property
    def state(self) -> State:
        return State(self.wal["state"])

    def _save(self, **changes: Any) -> None:
        if self._sampler and changes.get("state") in TERMINAL | {State.UNKNOWN}:
            self._sampler.stop(timeout_s=0)
            changes["usage"] = self._sampler.snapshot(
                time.monotonic(), terminal=True
            ).to_dict()
        updated = {**self.wal, **changes}
        try:
            atomic_write(self.wal_path, canonical_json(updated))
        except OSError as exc:
            if exc.errno == errno.ENOSPC and self.state not in TERMINAL:
                self._emergency_stop()
                raise _ControlDiskFull(exc.errno, str(exc)) from exc
            raise
        self.wal = updated

    def _emergency_stop(self) -> None:
        self.ready = False
        # Both files are allocated before launch. Rename exposes JOB_STOP_FILE
        # without allocating an inode. The watchdog also polls the reserved byte.
        with (
            suppress(OSError),
            (self.work / "emergency").open("r+b", buffering=0) as signal,
        ):
            signal.write(b"1")
            os.fsync(signal.fileno())
        try:
            os.replace(self.work / "stop.reserve", self.work / "stop")
        except OSError:
            with suppress(OSError):
                (self.work / "stop").touch()

    def _start_runner(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        if self._thread:
            self._thread.join()
        if self._sampler:
            self._sampler.stop(timeout_s=2.1)
            if self.state in (State.RUNNING, State.DRAINING):
                # Optional telemetry must never trigger _save's disk-full stop.
                usage = self._sampler.snapshot(time.monotonic(), terminal=True)
                with suppress(OSError):
                    atomic_write(
                        self.wal_path,
                        canonical_json({**self.wal, "usage": usage.to_dict()}),
                    )
        self._owner.close()

    def healthz(self) -> HealthzResponse:
        resources = discover_resources()
        ready, remaining = (
            self.idle_guard.status() if self.idle_guard else (False, None)
        )
        return HealthzResponse(
            self.gpu_probe(),
            self.isolation,
            TrustLevel.L0,
            self.ready,
            resources.shm_free_bytes or 0,
            shutil.disk_usage(self.root).free,
            resources.ram_available_bytes or 0,
            time.time(),
            self.release,
            PROTOCOL_VERSION,
            self.lease_epoch,
            self.body.fence if self.wal else None,
            self.handoff_token,
            ready,
            remaining,
            resources.cpu_millicores,
            resources.ram_limit_bytes,
            resources.shm_total_bytes,
        )

    def _current(self, fence: GenerationFence) -> None:
        if self._closed.is_set() or not self.wal:
            raise AttemptNotFoundError()
        fence.require_current(self.body.fence)
        self.last_heartbeat = time.monotonic()

    def _receipt(
        self,
        op: str,
        key: str,
        body: StartJobBody | StopJobBody | UpdatePolicyBody,
        receipt: Message,
    ) -> tuple[dict[str, Any], bool]:
        records = self.wal.get("receipts", {}).copy()
        index = canonical_json([op, body.fence.lease_id, key]).decode()
        digest = hashlib.sha256(body.to_json()).hexdigest()
        if index in records:
            if records[index][0] != digest:
                raise IdempotencyConflictError()
            return records[index][1], True
        records[index] = [digest, receipt.to_dict()]
        return records, False

    @staticmethod
    def _deadlines(
        policy: ExperimentPolicy, start: float, expiry: float | None
    ) -> dict[str, Any]:
        hard = start + policy.hard_deadline_s
        if expiry is not None:
            hard = min(hard, expiry)
        auth = min(start + policy.authorized_duration_s, math.nextafter(hard, 0))
        return {
            "policy_rev": policy.policy_rev,
            "heartbeat": policy.heartbeat_timeout_s,
            "authorized_deadline_mono_s": auth,
            "hard_deadline_mono_s": hard,
        }

    def start_job(self, request: StartJobRequest) -> StartJobResponse:
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("service closed")
            body = request.body
            f = body.fence
            self._check_binding(body)
            if self.expiry is not None and time.time() >= self.expiry:
                raise GenerationConflictError("expired lease")
            receipt = StartJobResponse(f)
            records, replay = self._receipt(
                "start", request.idempotency_key, body, receipt
            )
            if self.wal:
                old = self.body.fence
                if replay and old == f:
                    return StartJobResponse.from_dict(records)
                if (
                    replay
                    or self.wal.get("release_pending")
                    or self.state not in TERMINAL
                    or f.generation <= old.generation
                ):
                    raise GenerationConflictError()
            now = time.monotonic()
            expiry = None if self.expiry is None else now + (self.expiry - time.time())
            if expiry is not None and expiry <= now:
                raise GenerationConflictError("expired lease")
            prefix = (
                self.remote_prefix or f"tracks/{body.track_id}/attempts/{f.attempt_id}"
            )
            if any(
                "/" in s or "\\" in s or s in (".", "..")
                for s in (body.track_id, f.attempt_id)
            ):
                raise ValueError("invalid attempt path")
            if len(f.to_json()) + len(str(body.policy.policy_rev)) > 1250:
                raise ValueError("fence too large for state")
            if isinstance(self.proxy, StorageProxyCore) and self.proxy.template:
                prefix = bind_policy(
                    self.proxy.template, body.track_id, f.attempt_id
                ).remote_write_prefix
            with acquire_lock(self.lock_path):
                initial = dict(
                    body=body.to_dict(),
                    receipts=records,
                    state=State.PREPARING,
                    stream=uuid4().hex,
                    attempt_start_mono_s=now,
                    expiry=expiry,
                    prefix=prefix.rstrip("/"),
                    launched=False,
                    allow_warm_reuse=body.policy.allow_warm_reuse,
                    idle_ttl_s=body.policy.idle_ttl_s,
                    launch_token=uuid4().hex,
                    boot_id=_boot_id(),
                    stop_requested=False,
                    stop_reason=None,
                    kill_deadline_mono_s=None,
                    committed=[],
                    seq=0,
                    **self._deadlines(body.policy, now, expiry),
                )
                if self.idle_guard:
                    self.idle_guard.claim(
                        self.lease_epoch,
                        f,
                        backstop_s=body.policy.hard_deadline_s + 300.0,
                    )
                atomic_write(self.wal_path, canonical_json(initial))
                self.wal = initial
                self._proc = None
                self._bind()
            self._start_runner()
            return receipt

    def _read_snapshot(self) -> SupervisorStateSnapshot | None:
        try:
            snap = SupervisorStateSnapshot.from_json(read_state(self.snapshot))
            snap.fence.require_current(self.body.fence)
            return snap
        except FileNotFoundError:
            return None

    def update_policy(self, request: UpdatePolicyRequest) -> UpdatePolicyResponse:
        with self._lock:
            b = request.body
            self._current(b.fence)
            snap = self._read_snapshot()
            if (
                self.state not in (State.PREPARING, State.STARTING, State.RUNNING)
                or (snap and snap.state != State.RUNNING)
                or time.monotonic() >= self.wal["authorized_deadline_mono_s"]
            ):
                raise PolicyFrozenError()
            response = UpdatePolicyResponse(b.fence, b.policy.policy_rev)
            records, replay = self._receipt(
                "policy", request.idempotency_key, b, response
            )
            if replay:
                return UpdatePolicyResponse.from_dict(records)
            if b.if_policy_rev != self.wal["policy_rev"]:
                raise PolicyRevConflictError()
            if len(b.fence.to_json()) + len(str(b.policy.policy_rev)) > 1250:
                raise ValueError("revision too large for state")
            self._save(
                allow_warm_reuse=b.policy.allow_warm_reuse,
                idle_ttl_s=b.policy.idle_ttl_s,
                receipts=records,
                **self._deadlines(
                    b.policy, self.wal["attempt_start_mono_s"], self.wal["expiry"]
                ),
            )
            if self.idle_guard:
                self.idle_guard.update_backstop(
                    self.lease_epoch,
                    backstop_s=self.wal["hard_deadline_mono_s"]
                    - time.monotonic()
                    + 300.0,
                )
            return response

    def _drain(self, reason: str, timeout: float, **changes: Any) -> None:
        now = time.monotonic()
        first = self.wal.get("first_stop_mono", now)
        hard = self.wal["hard_deadline_mono_s"]
        kill = min(hard, first + timeout, self.wal["kill_deadline_mono_s"] or hard)
        self._save(
            state=State.DRAINING,
            first_stop_mono=first,
            stop_requested=True,
            stop_reason=self.wal["stop_reason"] or reason,
            kill_deadline_mono_s=kill,
            **changes,
        )

    def stop_job(self, request: StopJobRequest) -> StopJobResponse:
        with self._lock:
            b = request.body
            self._current(b.fence)
            if self.state == State.UNKNOWN:
                raise PolicyFrozenError()
            terminal = self.state in TERMINAL
            result = StopJobResponse(
                b.fence, self.state if terminal else State.DRAINING
            )
            records, replay = self._receipt("stop", request.idempotency_key, b, result)
            if not replay:
                if terminal:
                    self._save(receipts=records)
                else:
                    with acquire_lock(self.work / "claim.lock", wait=True):
                        claimed = (self.work / "launch_claim.json").exists()
                        self._drain(
                            b.stop_reason,
                            b.drain_timeout_s,
                            receipts=records,
                            stop_before_claim=not claimed,
                        )
            return result

    def get_logs(self, query: LogsQuery) -> LogsResponse:
        with self._lock:
            self._current(query.to_fence())
            return self.logs.read(query.offset, query.limit, query.stream_id)

    def get_state(self, query: StateQuery) -> RuntimeStateResponse:
        with self._lock:
            self._current(query.to_fence())
            w = self.wal
            now = time.monotonic()
            step = counter(w.get("step"))
            if self._sampler:
                sample = self._sampler.snapshot(
                    now, global_step=step, terminal=self.state in TERMINAL
                )
                if self.state != State.RUNNING:
                    sample = replace(sample, low_util_s=None)
            else:
                sample = replace(
                    Telemetry.from_dict(w.get("usage", {})), global_step=step
                )
            data = {
                "fence": self.body.fence,
                "state": self.state,
                "policy_rev": w["policy_rev"],
                "heartbeat_remaining_s": max(
                    0, self.last_heartbeat + w["heartbeat"] - now
                ),
                "authorized_remaining_s": max(0, w["authorized_deadline_mono_s"] - now),
                "hard_deadline_remaining_s": max(0, w["hard_deadline_mono_s"] - now),
                "last_committed_checkpoint_age_s": max(0, now - w["committed_at"])
                if "committed_at" in w
                else None,
                "latest_object_ref": w.get("anchor"),
                "latest_manifest_id": w.get("manifest_id"),
                "latest_manifest_sha256": w.get("manifest_hash"),
                "telemetry": sample,
                "error_signature": truncate_error_signature(
                    (w.get("error") or "")[:256], max_bytes=1024
                ),
                "exit_code": w.get("exit_code"),
                "exit_signal": w.get("exit_signal"),
                "stopped_before_launch": w.get("early", False),
            }
            return _pack_state(data)

    def _prepare(self) -> None:
        b = self.body
        f = b.fence
        root = self.work
        for name in ("out", "ckpt", "scratch", "code", "datasets"):
            (root / name).mkdir(exist_ok=True)

        def fetch(ref: ObjectRef, path: Path) -> None:
            if self.wal["stop_requested"]:
                return
            key = path.relative_to(root).as_posix()
            marker = {"sha256": ref.sha256, "size": ref.size}
            verified = self.wal.get("verified_inputs", {})

            def matches() -> bool:
                if (
                    not path.is_file()
                    or path.is_symlink()
                    or path.stat().st_size != ref.size
                ):
                    return False
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    while chunk := source.read(1048576):
                        digest.update(chunk)
                return digest.hexdigest() == ref.sha256

            archive = ref.packaging == ObjectPackaging.TAR
            if not archive and verified.get(key) == marker and matches():
                return
            # Extracted trees cannot be checked against the archive hash.
            # Re-fetch through the verifying proxy on recovery.
            if path.is_symlink():
                raise PathSecurityError("input symlink")
            if path.is_dir():
                shutil.rmtree(path)
            response = self._transfer(
                lambda: self.proxy.download(DownloadRequest(ref, str(path))),
                preparing=True,
            )
            if response.sha256 != ref.sha256 or not (
                path.is_dir() if archive else matches()
            ):
                raise StorageIntegrityError("input verification failed")
            with self._lock:
                self._save(verified_inputs={**verified, key: marker})

        cwd = root / "code"
        if b.code_ref.packaging == ObjectPackaging.TAR:
            cwd = root / "bundle"
            fetch(b.code_ref, cwd)
        else:
            name = b.code_ref.uri.split("/")[-1]
            if not name or name in (".", "..") or "\\" in name or ":" in name:
                raise ValueError("invalid code name")
            fetch(b.code_ref, cwd / name)
        for index, ref in enumerate(b.dataset_refs):
            fetch(ref, root / "datasets" / str(index))
        if b.initial_weights_ref:
            fetch(b.initial_weights_ref, root / "weights")
        if b.resume_from:
            fetch(b.resume_from, root / "resume")
        env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "LANG",
                "LD_LIBRARY_PATH",
                "CUDA_VISIBLE_DEVICES",
            )
            if k in os.environ
        }
        if self.visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.visible
        resources = discover_resources()
        ids = _ids(self.visible)
        devices: tuple[GPUInfo, ...] = ()
        if ids != () and b.spec.hardware.gpu_count:
            with suppress(OSError, ValueError, subprocess.SubprocessError):
                devices = self.gpu_probe()
        complete = (
            bool(devices)
            and len(devices)
            == (len(ids) if ids is not None else b.spec.hardware.gpu_count)
            and all(d.healthy for d in devices)
        )
        totals = [
            d.total_memory_bytes for d in devices if d.total_memory_bytes is not None
        ]
        group = current_group()
        baseline = (
            launch_oom_baseline(group)
            if self.isolation == IsolationMode.CGROUP_V2
            else None
        )
        env.update(
            WorkloadEnv(
                str(root / "out"),
                str(root / "ckpt"),
                str(root / "scratch"),
                str(root / "stop"),
                str(root / "progress.json"),
                str(root / "resume") if b.resume_from else None,
                f.attempt_id,
                f.generation,
                b.spec.compute_spec_sha256(),
                str(root / "out" / "result.json"),
                cpu_millicores=resources.cpu_millicores,
                ram_limit_bytes=resources.ram_limit_bytes,
                ram_available_bytes=resources.ram_available_bytes,
                gpu_count=len(devices)
                if complete
                else (0 if ids == () or not b.spec.hardware.gpu_count else None),
                gpu_vram_total_bytes=min(totals)
                if complete and len(totals) == len(devices)
                else None,
                gpu_vram_free_bytes=min(d.free_memory_bytes for d in devices)
                if complete
                else None,
                shm_free_bytes=resources.shm_free_bytes,
            ).to_env()
        )
        env.update(
            JOB_DATASETS=str(root / "datasets"),
            JOB_INITIAL_WEIGHTS=str(root / "weights") if b.initial_weights_ref else "",
            PYTHONUNBUFFERED="1",
        )
        config = {
            "grace": self.grace,
            "fence": f.to_dict(),
            "argv": b.spec.entrypoint,
            "launch_token": self.wal["launch_token"],
            "cwd": str(cwd),
            "env": env,
            "control_path": str(self.wal_path),
            "state_path": str(self.snapshot),
            "lock_path": str(self.lock_path),
            "stdout_path": str(self.log_path),
            "stderr_path": str(self.log_path),
        }
        # Opening the claim gate must also work on a full control disk.
        (root / "claim.lock").touch(exist_ok=True)
        for reserved in ("emergency", "stop.reserve"):
            if not (root / reserved).exists():
                atomic_write(root / reserved, b"0")
        path = root / "config.json"
        atomic_write(path, canonical_json(config))
        with self._lock:
            if self._closed.is_set():
                return
            if (
                self.wal["stop_requested"]
                or time.monotonic() >= self.wal["authorized_deadline_mono_s"]
            ):
                self._save(early_pending=True)
                return
            self._save(
                state=State.STARTING,
                launched=True,
                failure_since=None,
                resource_group=str(group) if group else None,
                oom_baseline=baseline,
            )
            self._launch()

    def _launch(self) -> None:
        path = self.work / "config.json"
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "ml_orch.node.job_supervisor", str(path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name == "posix",
            )
        except (OSError, ValueError) as exc:
            self._save(prepare_error=_signature(exc))
            return
        with suppress(OSError):
            self._save(pid=self._proc.pid)

    def _tail(self) -> None:
        if self.log_path.exists() and not self.log_path.is_symlink():
            base = self.wal.get("log_base", 0)
            with self.log_path.open("r+b") as source:
                end = source.seek(0, os.SEEK_END)
                start = max(
                    self.logs.next_offset - base,
                    end - min(self.capacity, self.disk_cap),
                    0,
                )
                source.seek(start)
                data = source.read(max(0, end - start))
                if end > self.disk_cap:
                    source.truncate(0)
                    with self._lock:
                        self._save(log_base=base + end)
                start += base
            if start > self.logs.next_offset:
                with self.logs._lock:
                    self.logs._data.clear()
                    self.logs.next_offset = start
            self.logs.append(data)

    @property
    def _pending(self) -> dict[str, float]:
        pending: dict[str, float] = self.wal.get("pending_since", {})
        return pending

    @property
    def oldest_uncommitted_mono_s(self) -> float | None:
        return min(self._pending.values(), default=None)

    def _check_backlog(self, start: float) -> None:
        oldest = self.oldest_uncommitted_mono_s
        since = min(start, oldest) if oldest is not None else start
        if time.monotonic() - since >= self.tolerance:
            with self._lock:
                if not self.wal["stop_requested"]:
                    self.ready = False
                    self._drain("storage_drain", self.grace, failure_since=since)
                    with suppress(OSError):
                        (self.work / "stop").touch()

    def _transfer(self, call: Callable[[], T], *, preparing: bool = False) -> T:
        # A blocked client must not own the watchdog or delay service shutdown.
        result: Future[T] = Future()
        done = threading.Event()
        start = time.monotonic()

        def check_timeout() -> None:
            if preparing:
                if (
                    time.monotonic() - self.wal["attempt_start_mono_s"]
                    >= self.prepare_timeout_s
                ):
                    raise ValueError("input preparation timed out")
            else:
                self._check_backlog(start)

        if not preparing:
            self.oldest_pending_upload_mono_s = start

        def invoke() -> None:
            try:
                result.set_result(call())
            except Exception as exc:  # noqa: BLE001 - propagate to waiting thread
                result.set_exception(exc)
            finally:
                done.set()

        threading.Thread(target=invoke, daemon=True).start()
        try:
            while not done.wait(min(0.05, self.poll)):
                if self._closed.is_set():
                    raise _Detached()
                if result.done():
                    break
                if (
                    self.wal.get("stop_reason") == "storage_drain"
                    and time.monotonic() >= self.wal["kill_deadline_mono_s"]
                ):
                    raise TimeoutError("persistence grace expired")
                with suppress(OSError):
                    self._tail()
                check_timeout()
            check_timeout()
            return result.result()
        finally:
            self.oldest_pending_upload_mono_s = None

    def _begin(
        self,
        kind: ManifestKind,
        files: list[tuple[Path, str, ObjectPackaging]],
        **fields: Any,
    ) -> None:
        def allocate() -> list[str | None]:
            try:
                supported = self.proxy.capabilities().supports_pregenerated_id
            except UnsupportedCapabilityError:
                supported = False
            if supported:
                return [self.proxy.pregenerate_id() for _ in range(len(files) + 1)]
            return [None] * (len(files) + 1)

        ids = self._transfer(allocate)
        uploads = [
            UploadRequest(str(path), uri, key, packaging).to_dict()
            for (path, uri, packaging), key in zip(files, ids)
        ]
        with self._lock:
            self._save(
                intent={
                    "kind": kind.value,
                    "uploads": uploads,
                    "refs": [],
                    "fields": fields,
                    "seq": self.wal["seq"],
                    "created_at_s": time.time(),
                    "object_id": ids[-1],
                }
            )

    def _publish(self) -> None:
        intent = self.wal["intent"]
        kind = ManifestKind(intent["kind"])
        refs = [ObjectRef.from_dict(r) for r in intent["refs"]]
        for data in intent["uploads"][len(refs) :]:
            request = UploadRequest.from_dict(data)
            try:
                response = self._transfer(partial(self.proxy.upload, request))
            except StorageIntegrityError as exc:
                if kind == ManifestKind.CHECKPOINT and str(exc).startswith(
                    "local mutation:"
                ):
                    with self._lock:
                        self._save(
                            intent=None,
                            pending_since={
                                k: v
                                for k, v in self._pending.items()
                                if k != Path(request.local_path).name
                            },
                            rejected_checkpoints=[
                                *self.wal.get("rejected_checkpoints", []),
                                Path(request.local_path).name,
                            ],
                        )
                    return
                raise
            refs.append(response.ref)
            intent = dict(intent, refs=[r.to_dict() for r in refs])
            with self._lock:
                self._save(intent=intent)
        f = self.body.fence
        fields = intent["fields"].copy()
        if kind == ManifestKind.CHECKPOINT:
            fields["checkpoint_ref"] = refs[0]
        else:
            fields["artifacts"] = tuple(refs)
            anchor = self.wal.get("anchor")
            fields["resume_anchor"] = (
                ObjectRef.from_dict(anchor) if anchor else self.body.resume_from
            )
        doc = ManifestDocument(
            self.body.track_id,
            f.attempt_id,
            f.generation,
            f.lease_id,
            intent["seq"],
            kind,
            self.body.spec.compute_spec_sha256(),
            intent["created_at_s"],
            **fields,
        )
        commit = CommitManifestRequest(self.prefix, doc, object_id=intent["object_id"])
        manifest = self._transfer(
            lambda: self.proxy.commit_manifest(commit)
        ).manifest_ref
        with self._lock:
            self.ready = True
            changes = {
                "intent": None,
                "seq": doc.seq + 1,
                "failure_since": None,
                "error": doc.error_signature,
                "manifest_id": manifest.object_id,
                "manifest_hash": manifest.sha256,
            }
            if kind == ManifestKind.CHECKPOINT:
                name = Path(intent["uploads"][0]["local_path"]).name
                self._save(
                    **changes,
                    pending_since={k: v for k, v in self._pending.items() if k != name},
                    committed=[*self.wal["committed"], name],
                    committed_at=time.monotonic(),
                    anchor=refs[0].to_dict(),
                )
                return
            state = State(kind.value.removeprefix("TERMINAL_"))
            pending = self.release and self.on_terminal is not None
            if self.idle_guard:
                allow_reuse = state in (State.SUCCEEDED, State.STOPPED) and bool(
                    self.wal.get("allow_warm_reuse", self.body.policy.allow_warm_reuse)
                )
                policy_ttl = self.wal.get("idle_ttl_s", self.body.policy.idle_ttl_s)
                eff_timeout: float | None = self.idle_watchdog_timeout_s
                if policy_ttl is not None:
                    if policy_ttl <= 0 or not self.idle_watchdog_timeout_s:
                        allow_reuse = False
                        eff_timeout = 0.0
                    else:
                        eff_timeout = min(
                            float(policy_ttl) + self._idle_watchdog_margin_s,
                            self.idle_watchdog_timeout_s,
                        )
                elif not self.idle_watchdog_timeout_s:
                    allow_reuse = False
                    eff_timeout = 0.0
                releasing = self.idle_guard.terminal(
                    self.lease_epoch,
                    retain=allow_reuse,
                    idle_timeout_s=eff_timeout,
                )
                pending = pending and releasing
            self._save(
                **changes,
                release_pending=pending,
                release_done=False,
                state=state,
                exit_code=doc.exit_code,
                exit_signal=doc.exit_signal,
                early=doc.stopped_before_launch,
            )
        self._release_pending()

    def _release_pending(self) -> None:
        if not (
            self.release
            and self.on_terminal
            and self.wal.get("release_pending")
            and not self.wal.get("release_done")
        ):
            return
        for attempt in range(3):
            try:
                self.on_terminal(self.state)
            except Exception:  # noqa: BLE001 - Callback failure leaves the durable obligation intact.
                if attempt < 2 and self._closed.wait(0.1 * (attempt + 1)):
                    return
            else:
                with self._lock:
                    self._save(release_pending=False, release_done=True)
                return

    def _storage_error(self, exc: Exception) -> None:
        with self._lock:
            self.ready = False
            now = time.monotonic()
            since = self.wal.get("failure_since") or now
            if (
                self.wal.get("stop_reason") == "storage_drain"
                and now >= self.wal["kill_deadline_mono_s"]
            ):
                # An ambiguous commit cannot be superseded with a different
                # manifest at this sequence. Preserve its intent for reconciliation.
                self._save(state=State.UNKNOWN, error=_signature(exc))
                return
            if isinstance(exc, StorageAuthExpiredError) or now - since >= (
                self.prepare_timeout_s
                if self.state == State.PREPARING
                else self.tolerance
            ):
                self._drain(
                    "storage_drain",
                    self.grace,
                    error=_signature(exc),
                    failure_since=since,
                )
                with suppress(OSError):
                    (self.work / "stop").touch()
            else:
                self._save(error=_signature(exc), failure_since=since)

    def _checkpoints(self) -> None:
        candidates = []
        for path in (self.work / "ckpt").iterdir():
            with suppress(FileNotFoundError):
                candidates.append((path.lstat().st_mtime_ns, path))
        published: dict[str, float] = {}
        for _, path in sorted(candidates):
            if path.name in self.wal["committed"] or path.name in self.wal.get(
                "rejected_checkpoints", []
            ):
                continue
            try:
                validate_checkpoint_path(path)
            except (ValueError, PathSecurityError, FileNotFoundError):
                continue
            published[path.name] = self._pending.get(path.name, time.monotonic())
        if published != self._pending:
            with self._lock:
                self._save(pending_since=published)
        for name in published:
            path = self.work / "ckpt" / name
            packaging = ObjectPackaging.TAR if path.is_dir() else ObjectPackaging.FILE
            uri = f"{self.prefix}/checkpoints/{path.name}"
            self._begin(ManifestKind.CHECKPOINT, [(path, uri, packaging)])
            self._publish()

    def _observe(self) -> None:
        with suppress(OSError, ValueError):
            report = ProgressReport.from_json(
                (self.work / "progress.json").read_bytes()
            )
            with self._lock:
                if report.global_step != self.wal.get("step"):
                    self._save(step=report.global_step)
        self._checkpoints()

    def _artifacts(self) -> list[tuple[Path, str, ObjectPackaging]]:
        out = self.work / "out"
        result = out / "result.json"
        if not result.is_file() or result.is_symlink() or out.is_symlink():
            raise ValueError("missing_result")
        report = WorkloadResult.from_json(result.read_bytes())
        files = []
        for name in dict.fromkeys(("result.json", *report.artifacts)):
            path = out / name
            if (
                path.resolve() != path
                or not path.is_relative_to(out)
                or not path.is_file()
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError("invalid or missing artifact")
            relative = path.relative_to(out).as_posix()
            uri = (
                f"{self.prefix}/result.json"
                if relative == "result.json"
                else f"{self.prefix}/artifacts/{relative}"
            )
            files.append((path, uri, ObjectPackaging.FILE))
        return files

    def _finish(
        self,
        state: State,
        *,
        code: int | None = None,
        signal: int | None = None,
        early: bool = False,
        error: str | None = None,
        reason: str | None = None,
    ) -> None:
        files = []
        if state == State.SUCCEEDED:
            try:
                files = self._artifacts()
            except (ValueError, PathSecurityError, FileNotFoundError) as exc:
                state, error = State.FAILED, _signature(exc)
        self._begin(
            ManifestKind["TERMINAL_" + state.value],
            files,
            exit_code=code,
            exit_signal=signal,
            stopped_before_launch=early,
            error_signature=error,
            stop_reason=(reason or self.wal["stop_reason"])
            if state != State.SUCCEEDED
            else None,
        )
        self._publish()

    def _alive(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            with acquire_lock(self.lock_path):
                return False
        except OSError:
            return True

    def _recover_launch(self) -> None:
        # A delayed original supervisor can still race this reissue. Both must
        # take the same lock and consume the same single-use durable claim.
        try:
            lock = acquire_lock(self.lock_path)
        except OSError:
            return
        with self._lock:
            with lock:
                if self.snapshot.exists():
                    return
                if (
                    self.work / "launch_claim.json"
                ).exists() or self.state == State.RUNNING:
                    self._save(state=State.UNKNOWN, error="missing_exit_evidence")
                    return
                if (
                    self.wal["stop_requested"]
                    or time.monotonic() >= self.wal["authorized_deadline_mono_s"]
                ):
                    self._save(early_pending=True, stop_requested=True)
                    return
            self._launch()

    def _step(self) -> None:
        intent = self.wal.get("intent")
        with suppress(OSError):
            self._tail()
        if intent:
            self._publish()
            return
        if self.wal.get("artifact_error"):
            self._finish(State.FAILED, code=0, error=self.wal["artifact_error"])
            return
        if self.wal.get("prepare_error"):
            self._finish(State.FAILED, error=self.wal["prepare_error"])
            return
        if self.wal.get("early_pending"):
            self._finish(State.STOPPED, early=True)
            return
        if not self.wal["launched"]:
            try:
                self._prepare()
            except (ValueError, PathSecurityError, tarfile.TarError) as exc:
                with self._lock:
                    if not self.wal["launched"]:
                        self._save(prepare_error=_signature(exc))
            return
        if (
            self._proc is None
            and self.wal.get("pid")
            and not self.snapshot.exists()
            and time.monotonic() - self._attached < 1
        ):
            return
        alive = self._alive()
        snap = self._read_snapshot()
        if snap and snap.state in TERMINAL:
            if self._proc:
                self._proc.wait()
            with suppress(OSError):
                self._tail()
            self._observe()
            self._finish(
                snap.state,
                code=snap.exit_code,
                signal=snap.exit_signal,
                early=snap.stopped_before_launch,
                error=snap.error_signature,
                reason=snap.stop_reason,
            )
        elif not alive:
            if snap:
                with self._lock:
                    self._save(state=State.UNKNOWN, error="missing_exit_evidence")
            else:
                self._recover_launch()
        elif snap:
            with self._lock:
                if snap.state == State.DRAINING and not self.wal["stop_requested"]:
                    self._drain(
                        snap.stop_reason or "authorization_expired",
                        self.wal["hard_deadline_mono_s"],
                    )
                elif self.state == State.STARTING and snap.state == State.RUNNING:
                    self._save(
                        state=State.RUNNING,
                        pid=self.wal.get("pid", snap.supervisor_pid),
                        workload_pid=snap.workload_pid,
                    )
                    self._start_sampling()
            self._observe()

    def _run(self) -> None:
        while not self._closed.is_set() and self._thread is threading.current_thread():
            try:
                self._run_step()
            except _Detached:
                return
            except _ControlDiskFull:
                self._emergency_stop()
            if self.state in TERMINAL or self.state == State.UNKNOWN:
                # Join outside the service lock. A rebind may already own a new sampler.
                with self._lock:
                    sampler = (
                        self._sampler
                        if self._thread is threading.current_thread()
                        else None
                    )
                if sampler:
                    sampler.stop(timeout_s=2.1)
                return
            self._closed.wait(self.poll)

    def _run_step(self) -> None:
        try:
            self._step()
        except (OSError, MlOrchError, ValueError) as exc:
            if isinstance(exc, _ControlDiskFull):
                raise
            with self._lock:
                if self.state in TERMINAL:
                    return
                pending = self.wal.get("intent")
                if (
                    pending
                    and pending["kind"] == ManifestKind.TERMINAL_SUCCEEDED
                    and len(pending["refs"]) < len(pending["uploads"])
                    and isinstance(
                        exc, (ValueError, PathSecurityError, FileNotFoundError)
                    )
                ):
                    self._save(intent=None, artifact_error=_signature(exc))
                else:
                    self._storage_error(exc)

    def http_server(
        self, host: str = "127.0.0.1", port: int = 0
    ) -> ThreadingHTTPServer:
        service = self
        runtime_token = os.getenv("ML_ORCH_RUNTIME_TOKEN")
        bundle_sha = current_runtime_bundle_sha256()

        class Unauthorized(Exception):
            pass

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _route(self) -> Message:
                url = urlsplit(self.path)
                route = self.command + " " + url.path
                if route == "GET /healthz":
                    return service.healthz()
                if route in ("GET /state", "GET /logs"):
                    values: dict[str, object] = {}
                    for k, v in parse_qsl(
                        url.query, keep_blank_values=True, strict_parsing=True
                    ):
                        if k in values:
                            raise ValueError("duplicate query key")
                        values[k] = (
                            int(v) if k in ("generation", "offset", "limit") else v
                        )
                    if route == "GET /state":
                        return service.get_state(StateQuery.from_dict(values))
                    return service.get_logs(LogsQuery.from_dict(values))
                keys = self.headers.get_all("Idempotency-Key") or []
                if len(keys) != 1 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("expected one idempotency key and fixed length")
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_HTTP_PAYLOAD_BYTES:
                    raise ValueError("invalid body length")
                raw = self.rfile.read(length)
                if route == "POST /jobs":
                    return service.start_job(
                        StartJobRequest(keys[0], StartJobBody.from_json(raw))
                    )
                if route == "PATCH /policy":
                    return service.update_policy(
                        UpdatePolicyRequest(keys[0], UpdatePolicyBody.from_json(raw))
                    )
                if route == "POST /stop":
                    return service.stop_job(
                        StopJobRequest(keys[0], StopJobBody.from_json(raw))
                    )
                raise AttemptNotFoundError()

            def _handle(self) -> None:
                try:
                    if runtime_token and not hmac.compare_digest(
                        self.headers.get("Authorization", "").encode(),
                        ("Bearer " + runtime_token).encode(),
                    ):
                        raise Unauthorized
                    result = self._route()
                    status = 202 if isinstance(result, StartJobResponse) else 200
                    raw = result.to_json()
                except MlOrchError as exc:
                    status = exc.http_status or 500
                    raw = ErrorResponse.from_error(exc).to_json()
                except (ValueError, TypeError, OverflowError) as bad:
                    status = 400
                    raw = canonical_json({"message": str(bad)[:1024]})
                except Unauthorized:
                    status = 401
                    raw = canonical_json({"message": "unauthorized"})
                except OSError:
                    status = 503
                    raw = canonical_json({"message": "runtime unavailable"})
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if status == 200 and isinstance(result, HealthzResponse) and bundle_sha:
                    self.send_header("X-ML-Orch-Runtime-SHA256", bundle_sha)
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PATCH = _handle

        return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    from ml_orch.contracts.storage import StorageProxyPolicy
    from ml_orch.providers.storage.local_dir import LocalDirBackend

    from .storage_proxy import UnixSocketStorageProxyClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("ML_ORCH_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.getenv("ML_ORCH_PORT", "8080"))
    parser.add_argument(
        "--state-dir", type=Path, default=os.getenv("ML_ORCH_STATE_DIR", ".node")
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=os.getenv("ML_ORCH_STORAGE_ROOT", ".objects"),
    )
    parser.add_argument("--socket", "--uds", default=os.getenv("ML_ORCH_SOCKET"))
    parser.add_argument("--socket-timeout", type=float, default=120.0)
    parser.add_argument("--prepare-timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.socket:
        service = RuntimeService(
            args.state_dir,
            UnixSocketStorageProxyClient(args.socket, timeout_s=args.socket_timeout),
            lease_epoch=int(os.getenv("ML_ORCH_LEASE_EPOCH", "0")),
            prepare_timeout_s=args.prepare_timeout,
        )
    else:
        from .input_cache import InputCache

        backend = LocalDirBackend(args.storage_root)
        cache = InputCache.from_env()

        initial = StorageProxyPolicy(
            "local_dir",
            "{attempt_id}",
            (str(args.state_dir.resolve() / ".idle"),),
            "tracks/{track_id}/attempts/{attempt_id}",
            ("inputs", "tracks"),
        )
        service = RuntimeService(
            args.state_dir,
            StorageProxyCore(backend, initial, input_cache=cache),
            lease_epoch=int(os.getenv("ML_ORCH_LEASE_EPOCH", "0")),
            prepare_timeout_s=args.prepare_timeout,
        )
    try:
        with service.http_server(args.host, args.port) as server:
            print(f"Listening on {args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    finally:
        service.close()


if __name__ == "__main__":
    main()
