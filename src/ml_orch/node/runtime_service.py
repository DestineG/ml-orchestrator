"""One active attempt per node. The atomic WAL doubles as watchdog control."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

from ml_orch.contracts import Message, canonical_json, truncate_error_signature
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
    PolicyFrozenError,
    PolicyRevConflictError,
    StorageAuthExpiredError,
    StorageIntegrityError,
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

from .job_supervisor import acquire_lock, atomic_write, read_state

TERMINAL = {State.SUCCEEDED, State.FAILED, State.STOPPED}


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
            return pack(hi)
        except ValueError:
            pass
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                pack(mid)
                lo = mid
            except ValueError:
                hi = mid - 1
        return pack(lo)


def _ram() -> int:
    if sys.platform == "win32":
        buf = (ctypes.c_ulonglong * 8)()
        buf[0] = ctypes.sizeof(buf)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
            return int(buf[2])
    else:
        with suppress(OSError):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        with suppress(ValueError, OSError):
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    return 0


def _signature(exc: Exception) -> str:
    return truncate_error_signature(str(exc), max_bytes=256) or type(exc).__name__


class RuntimeService:
    """Own one state directory. close() detaches without stopping the watchdog."""

    def __init__(
        self,
        state_dir: Path,
        storage_proxy: StorageProxyClient,
        *,
        lease_id: str | None = None,
        lease_expires_at_s: float | None = None,
        remote_prefix: str | None = None,
        log_capacity: int = 1048576,
        storage_failure_tolerance_s: float = 60,
        storage_drain_timeout_s: int = 30,
        poll_interval_s: float = 0.1,
        supports_self_release: bool = False,
    ):
        self.root = Path(state_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._owner = acquire_lock(self.root / "runtime.lock")
        self.wal_path = self.root / "runtime_wal.json"
        self.lock_path = self.root / "job.lock"
        self.proxy = storage_proxy
        self.lease_id = lease_id
        self.expiry = lease_expires_at_s
        self.remote_prefix = remote_prefix
        self.capacity = log_capacity
        self.tolerance = storage_failure_tolerance_s
        self.grace = storage_drain_timeout_s
        self.poll = poll_interval_s
        self.release = supports_self_release
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.wal: dict[str, Any] = {}
        self.logs = RingLogBuffer(log_capacity)
        self.ready = True
        if self.wal_path.exists():
            self.wal = json.loads(self.wal_path.read_bytes())
            self._bind()
            self._tail()
            if self.state not in TERMINAL:
                self._start_runner()

    def _bind(self) -> None:
        self.body = StartJobBody.from_dict(self.wal["body"])
        self.work = self.root / self.wal["stream"]
        self.work.mkdir(exist_ok=True)
        self.snapshot = self.work / "supervisor_state.json"
        self.log_path = self.work / "workload.log"
        self.logs = RingLogBuffer(self.capacity, self.wal["stream"])
        self.prefix = self.wal["prefix"]
        self.last_heartbeat = time.monotonic()

    @property
    def state(self) -> State:
        return State(self.wal["state"])

    def _save(self, **changes: Any) -> None:
        updated = {**self.wal, **changes}
        atomic_write(self.wal_path, canonical_json(updated))
        self.wal = updated

    def _start_runner(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._closed.set()
        if self._thread:
            self._thread.join()
        self._owner.close()

    def healthz(self) -> HealthzResponse:
        shm = Path("/dev/shm")
        return HealthzResponse(
            (),
            IsolationMode.PGID if os.name == "posix" else IsolationMode.NONE,
            TrustLevel.L0,
            self.ready,
            shutil.disk_usage(shm).free if shm.exists() else 0,
            shutil.disk_usage(self.root).free,
            _ram(),
            time.time(),
            self.release,
            PROTOCOL_VERSION,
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
            if self.lease_id is not None and self.lease_id != f.lease_id:
                raise GenerationConflictError()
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
                    stop_requested=False,
                    stop_reason=None,
                    kill_deadline_mono_s=None,
                    committed=[],
                    seq=0,
                    **self._deadlines(body.policy, now, expiry),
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
                receipts=records,
                **self._deadlines(
                    b.policy, self.wal["attempt_start_mono_s"], self.wal["expiry"]
                ),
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
            terminal = self.state in TERMINAL
            result = StopJobResponse(
                b.fence, self.state if terminal else State.DRAINING
            )
            records, replay = self._receipt("stop", request.idempotency_key, b, result)
            if not replay:
                if terminal:
                    self._save(receipts=records)
                else:
                    self._drain(b.stop_reason, b.drain_timeout_s, receipts=records)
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
                "telemetry": Telemetry(global_step=w.get("step")),
                "error_signature": truncate_error_signature(
                    w.get("error") or "", max_bytes=256
                ),
                "exit_code": w.get("exit_code"),
                "exit_signal": w.get("exit_signal"),
                "stopped_before_launch": w.get("early", False),
            }
            for optional in (
                "latest_object_ref",
                "telemetry",
                "error_signature",
                "latest_manifest_id",
                "latest_manifest_sha256",
            ):
                try:
                    return RuntimeStateResponse.from_dict(data)
                except ValueError:
                    data.pop(optional, None)
            return RuntimeStateResponse.from_dict(data)

    def _prepare(self) -> None:
        b = self.body
        f = b.fence
        root = self.work
        for name in ("out", "ckpt", "scratch", "code", "datasets"):
            (root / name).mkdir(exist_ok=True)

        def fetch(ref: ObjectRef, path: Path) -> None:
            if not path.exists() and not self.wal["stop_requested"]:
                self.proxy.download(DownloadRequest(ref, str(path)))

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
                "CUDA_VISIBLE_DEVICES",
            )
            if k in os.environ
        }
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
            ).to_env()
        )
        env.update(
            JOB_DATASETS=str(root / "datasets"),
            JOB_INITIAL_WEIGHTS=str(root / "weights") if b.initial_weights_ref else "",
            PYTHONUNBUFFERED="1",
        )
        config = {
            "fence": f.to_dict(),
            "argv": b.spec.entrypoint,
            "cwd": str(cwd),
            "env": env,
            "control_path": str(self.wal_path),
            "state_path": str(self.snapshot),
            "lock_path": str(self.lock_path),
            "stdout_path": str(self.log_path),
            "stderr_path": str(self.log_path),
        }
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
            self._save(state=State.STARTING, launched=True)
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "ml_orch.node.job_supervisor", str(path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name == "posix",
            )
            self._save(pid=self._proc.pid)

    def _tail(self) -> None:
        if self.log_path.exists():
            with self.log_path.open("rb") as source:
                end = source.seek(0, os.SEEK_END)
                start = max(self.logs.next_offset, end - self.capacity)
                source.seek(start)
                data = source.read(self.capacity)
            if start > self.logs.next_offset:
                with self.logs._lock:
                    self.logs._data.clear()
                    self.logs.next_offset = start
            self.logs.append(data)

    def _publish(self, kind: ManifestKind, **fields: Any) -> ObjectRef:
        f = self.body.fence
        doc = ManifestDocument(
            self.body.track_id,
            f.attempt_id,
            f.generation,
            f.lease_id,
            self.wal["seq"],
            kind,
            self.body.spec.compute_spec_sha256(),
            time.time(),
            **fields,
        )
        return self.proxy.commit_manifest(
            CommitManifestRequest(self.prefix, doc)
        ).manifest_ref

    def _storage_error(self, exc: Exception) -> None:
        with self._lock:
            self.ready = False
            now = time.monotonic()
            since = self.wal.get("failure_since") or now
            if (
                isinstance(exc, StorageAuthExpiredError)
                or now - since >= self.tolerance
            ):
                self._drain(
                    "storage_drain",
                    self.grace,
                    error=_signature(exc),
                    failure_since=since,
                )
            else:
                self._save(error=_signature(exc), failure_since=since)

    def _checkpoints(self) -> None:
        for path in sorted(
            (self.work / "ckpt").iterdir(), key=lambda p: p.lstat().st_mtime_ns
        ):
            rejected = self.wal.get("rejected_checkpoints", [])
            if path.name in self.wal["committed"] or path.name in rejected:
                continue
            try:
                validate_checkpoint_path(path)
            except ValueError:
                continue
            packaging = ObjectPackaging.TAR if path.is_dir() else ObjectPackaging.FILE
            uri = f"{self.prefix}/checkpoints/{path.name}"
            try:
                ref = self.proxy.upload(
                    UploadRequest(str(path), uri, packaging=packaging)
                ).ref
            except StorageIntegrityError:
                # Published versions are immutable. A later scan (including
                # after restart) must never bless a different copy of this name.
                with self._lock:
                    self._save(rejected_checkpoints=[*rejected, path.name])
                raise
            manifest = self._publish(ManifestKind.CHECKPOINT, checkpoint_ref=ref)
            with self._lock:
                self.ready = True
                self._save(
                    committed=[*self.wal["committed"], path.name],
                    committed_at=time.monotonic(),
                    anchor=ref.to_dict(),
                    seq=self.wal["seq"] + 1,
                    manifest_id=manifest.object_id,
                    manifest_hash=manifest.sha256,
                    failure_since=None,
                    error=None,
                )

    def _observe(self) -> None:
        self._tail()
        with suppress(OSError, ValueError):
            report = ProgressReport.from_json(
                (self.work / "progress.json").read_bytes()
            )
            with self._lock:
                if report.global_step != self.wal.get("step"):
                    self._save(step=report.global_step)
        try:
            self._checkpoints()
        except (OSError, MlOrchError, ValueError) as exc:
            self._storage_error(exc)

    def _artifacts(self) -> tuple[ObjectRef, ...]:
        out = self.work / "out"
        result = out / "result.json"
        if not result.is_file() or result.is_symlink():
            raise StorageIntegrityError("missing_result")
        report = WorkloadResult.from_json(result.read_bytes())
        refs = []
        for name in dict.fromkeys(("result.json", *report.artifacts)):
            path = out / name
            if not path.resolve().is_relative_to(out) or path.is_symlink():
                raise StorageIntegrityError("artifact outside output")
            uri = (
                f"{self.prefix}/artifacts/{path.resolve().relative_to(out).as_posix()}"
            )
            refs.append(self.proxy.upload(UploadRequest(str(path), uri)).ref)
        return tuple(refs)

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
        artifacts: tuple[ObjectRef, ...] = ()
        if state == State.SUCCEEDED:
            try:
                artifacts = self._artifacts()
            except (ValueError, OSError, MlOrchError) as exc:
                state, error = State.FAILED, _signature(exc)
        anchor = self.wal.get("anchor")
        try:
            manifest = self._publish(
                ManifestKind["TERMINAL_" + state.value],
                exit_code=code,
                exit_signal=signal,
                stopped_before_launch=early,
                artifacts=artifacts,
                error_signature=error,
                stop_reason=(reason or self.wal["stop_reason"])
                if state != State.SUCCEEDED
                else None,
                resume_anchor=ObjectRef.from_dict(anchor)
                if anchor
                else self.body.resume_from,
            )
        except (MlOrchError, OSError, ValueError) as exc:
            self._storage_error(exc)
            return
        with self._lock:
            self.ready = True
            self._save(
                state=state,
                exit_code=code,
                exit_signal=signal,
                early=early,
                error=error,
                manifest_id=manifest.object_id,
                manifest_hash=manifest.sha256,
            )

    def _alive(self) -> bool:
        if self._proc is not None:
            return self._proc.poll() is None
        try:
            with acquire_lock(self.lock_path):
                return False
        except OSError:
            return True

    def _run(self) -> None:
        try:
            if (
                not self.wal["launched"]
                and not self.wal.get("early_pending")
                and not self.wal.get("prepare_error")
            ):
                self._prepare()
        except (OSError, ValueError, MlOrchError, tarfile.TarError) as exc:
            if isinstance(exc, StorageAuthExpiredError):
                self._storage_error(exc)
            with self._lock:
                self._save(prepare_error=_signature(exc))
        missing_since = time.monotonic()
        while not self._closed.is_set():
            if self.wal.get("early_pending") or self.wal.get("prepare_error"):
                if self.wal.get("early_pending") or self.wal["stop_requested"]:
                    self._finish(State.STOPPED, early=True)
                else:
                    self._finish(State.FAILED, error=self.wal["prepare_error"])
            else:
                # Probing the job lock before a recovering watchdog acquires
                # it can itself cause the non-blocking launch to fail.
                pending = (
                    self._proc is None
                    and not self.snapshot.exists()
                    and time.monotonic() - missing_since < 2
                )
                alive = pending or self._alive()
                snap = self._read_snapshot()
                if snap and snap.state in TERMINAL:
                    if self._proc:
                        self._proc.wait()
                    self._observe()
                    self._finish(
                        snap.state,
                        code=snap.exit_code,
                        signal=snap.exit_signal,
                        early=snap.stopped_before_launch,
                        error=snap.error_signature,
                        reason=snap.stop_reason,
                    )
                elif not alive and (snap or time.monotonic() - missing_since > 2):
                    with self._lock:
                        self._save(state=State.UNKNOWN, error="missing_exit_evidence")
                    return
                elif snap:
                    with self._lock:
                        if (
                            snap.state == State.DRAINING
                            and not self.wal["stop_requested"]
                        ):
                            self._drain(
                                snap.stop_reason or "authorization_expired",
                                self.wal["hard_deadline_mono_s"],
                            )
                        elif (
                            self.state == State.STARTING and snap.state == State.RUNNING
                        ):
                            self._save(state=State.RUNNING)
                    self._observe()
            if self.state in TERMINAL or threading.current_thread() is not self._thread:
                return
            self._closed.wait(self.poll)

    def http_server(
        self, host: str = "127.0.0.1", port: int = 0
    ) -> ThreadingHTTPServer:
        service = self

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
                    result = self._route()
                    status = 202 if isinstance(result, StartJobResponse) else 200
                    raw = result.to_json()
                except MlOrchError as exc:
                    status = exc.http_status or 500
                    raw = ErrorResponse.from_error(exc).to_json()
                except (ValueError, TypeError, OverflowError) as bad:
                    status = 400
                    raw = canonical_json({"message": str(bad)[:1024]})
                except OSError:
                    status = 503
                    raw = canonical_json({"message": "runtime unavailable"})
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PATCH = _handle

        return ThreadingHTTPServer((host, port), Handler)
