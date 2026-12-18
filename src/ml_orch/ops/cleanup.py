"""Operator cleanup without scheduling, allocation or relay dispatch."""

import shutil
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import BillingUnit, TargetState
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.enums import ProviderInstanceState as P
from ml_orch.contracts.errors import TargetUnavailableError
from ml_orch.core._locks import exclusive_file_lock
from ml_orch.core.local_service import LocalControlService
from ml_orch.core.state_machines import AttemptStateMachine

from .redact import SecretRedactor


class CleanupStatus(str, Enum):
    ACTIVE_WORK_REMAINING = "ACTIVE_WORK_REMAINING"
    CLEAN = "CLEAN"
    UNKNOWN_NEEDS_CHECK = "UNKNOWN_NEEDS_CHECK"
    FAILED = "FAILED"


@dataclass
class CleanupReport:
    status: CleanupStatus = CleanupStatus.CLEAN
    exit_code: int = 0
    released_leases: list[str] = field(default_factory=list)
    stopped_tracks: list[str] = field(default_factory=list)
    still_running_tracks: list[str] = field(default_factory=list)
    unknown_items: list[str] = field(default_factory=list)
    failed_items: list[str] = field(default_factory=list)
    unattributed_remote_leases: list[str] = field(default_factory=list)
    billing_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    preserved_summary: list[str] = field(
        default_factory=lambda: [
            "Committed artifacts, checkpoints, control.wal and workflow.wal preserved"
        ]
    )
    next_actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "status": self.status.value}


def _stop(service: LocalControlService, report: CleanupReport) -> None:
    # Dequeue successors first so a completing predecessor cannot request reuse for them.
    tracks = sorted(
        service.list_tracks(),
        key=lambda t: service.store.state(t.track_id).attempt_state != A.PENDING,
    )
    for track in tracks:
        key = track.track_id
        try:
            service.resolve(track.target_id)
        except TargetUnavailableError:
            report.unknown_items.append(f"unavailable target {track.target_id}")
            continue
        state = service.store.state(key)
        if AttemptStateMachine.is_terminal(
            state.attempt_state
        ) or state.lease_state in (L.ALLOCATION_UNKNOWN, L.UNKNOWN):
            continue
        try:
            if state.lease_state == L.OCCUPIED:
                # A committed terminal manifest can precede its WAL observation.
                state = service.reconciler.reconcile_track(key, channel_reachable=True)
            if not AttemptStateMachine.is_terminal(state.attempt_state):
                state = service.stop_experiment(key)
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.failed_items.append(f"stop {key}")
            report.next_actions.append(f"ml-orch stop {key}")
            continue
        try:
            for _ in range(5):
                if AttemptStateMachine.is_terminal(state.attempt_state):
                    break
                time.sleep(0.1)
                state = service.reconciler.reconcile_track(key, channel_reachable=True)
            if AttemptStateMachine.is_terminal(state.attempt_state):
                report.stopped_tracks.append(key)
            else:
                report.unknown_items.append(f"stop pending {key}")
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.unknown_items.append(f"verify stop {key}")


def _release(service: LocalControlService, report: CleanupReport) -> None:
    for lease in service.list_leases():
        request = lease.request_id
        if lease.state not in (L.IDLE, L.RECYCLING, L.RELEASE_PENDING):
            continue
        try:
            service.resolve(lease.target_id)
        except TargetUnavailableError:
            report.unknown_items.append(f"unavailable target {lease.target_id}")
            continue
        try:
            with service.store.lock:
                current = service.store.data.leases[request]
                if current.state in (L.IDLE, L.RECYCLING):
                    service.store.save(lease=current.transition(L.RELEASE_PENDING))
                elif current.state != L.RELEASE_PENDING:
                    continue
            result = service.reconciler.release(request)
            if result.state == L.RELEASED:
                report.released_leases.append(result.lease_id or request)
            elif result.lease_id:
                try:
                    observed = (
                        service.resolve(result.target_id)
                        .provider.inspect(result.lease_id)
                        .state
                    )
                except Exception:  # noqa: BLE001 - isolate opaque provider failures
                    observed = P.UNKNOWN
                if observed not in (P.UNKNOWN, P.ABSENT):
                    report.failed_items.append(
                        f"release {result.target_id} {result.lease_id}"
                    )
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.failed_items.append(
                f"release {lease.target_id} {lease.lease_id or request}"
            )


def _live(value: Any) -> bool:
    if isinstance(value, (list, tuple, set)):
        return any(map(_live, value))
    proc = getattr(value, "process", value)
    return proc.poll() is None if hasattr(proc, "poll") else bool(proc)


def _verify(
    service: LocalControlService,
    report: CleanupReport,
    stop_running: bool,
    verify_billing: bool,
) -> None:
    active: set[tuple[str, str]] = set()
    tunnels = set(service.broker.clients)
    for track in service.list_tracks():
        try:
            service.resolve(track.target_id)
        except TargetUnavailableError:
            report.unknown_items.append(f"unavailable target {track.target_id}")
        state = service.store.state(track.track_id)
        if state.attempt_state in (A.UNKNOWN, A.FROZEN_CONFLICT):
            report.unknown_items.append(f"{state.attempt_state.value} {track.track_id}")
        elif (
            not AttemptStateMachine.is_terminal(state.attempt_state)
            and state.lease_state == L.OCCUPIED
            and state.lease_id
        ):
            report.still_running_tracks.append(track.track_id)
            active.add((track.target_id, state.lease_id))
        if state.lease_state == L.ALLOCATION_UNKNOWN:
            report.next_actions.append(
                f"After manual verification use ml-orch cleanup --abandon-unknown {track.track_id}"
            )
    for lease in service.list_leases():
        if lease.lease_id:
            tunnels.add((lease.target_id, lease.lease_id))
        if lease.state != L.RELEASED and (
            stop_running or (lease.target_id, lease.lease_id or "") not in active
        ):
            report.unknown_items.append(f"{lease.state.value} {lease.request_id}")
    for target_id, key in sorted(tunnels):
        try:
            service.broker.disconnect(key, target_id=target_id)
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.unknown_items.append(f"broker disconnect {target_id} {key}")
        try:
            service.resolve(target_id).provider.disconnect(key)
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.unknown_items.append(f"provider disconnect {target_id} {key}")
    if service.broker.clients:
        report.unknown_items.append("remaining broker tunnels")

    for record in service.list_targets():
        if record.state == TargetState.REMOVED:
            report.unknown_items.append(f"removed target {record.target_id}")
            continue
        name = record.target_id
        expected = {key for target, key in active if target == name}
        try:
            provider = service.resolve(name).provider
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.unknown_items.append(f"unavailable target {name}")
            continue
        try:
            remote = {item.lease_id for item in provider.list()}
            for key in sorted(remote - expected):
                report.unattributed_remote_leases.append(f"{name}/{key}")
                # Only detach local forwarding. Ownership is insufficient to release.
                if (name, key) not in tunnels:
                    service.broker.disconnect(key, target_id=name)
                    provider.disconnect(key)
            if any(
                _live(v)
                for attr in ("tunnels", "_tunnels")
                for v in (getattr(provider, attr, None) or {}).values()
            ):
                report.unknown_items.append(f"remaining tunnels {name}")
            if expected - remote:
                report.unknown_items.append(f"incomplete inventory {name}")
            for key in expected:
                if provider.inspect(key).state != P.RUNNING:
                    report.unknown_items.append(f"verify {name}/{key}")
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.unknown_items.append(f"inventory {name}")
        if not verify_billing and record.billing_unit != BillingUnit.NONE:
            report.unknown_items.append(f"billing skipped {name}")
        if verify_billing and record.billing_unit != BillingUnit.NONE:
            try:
                bill = provider.get_billing()
                if bill is None or bill.billing_unit != record.billing_unit:
                    raise ValueError
                report.billing_checks[name] = {
                    "active_assignments": bill.active_assignments,
                    "rate_per_hour": bill.rate_per_hour,
                }
                if bill.active_assignments != len(expected) or (
                    not expected and bill.rate_per_hour != 0
                ):
                    report.unknown_items.append(f"unexpected billing {name}")
            except Exception:  # noqa: BLE001 - isolate opaque provider failures
                report.unknown_items.append(f"billing unavailable {name}")


def run_cleanup(
    service: LocalControlService,
    *,
    stop_running: bool = False,
    purge_cache: bool = False,
    abandon_unknown_track: str | None = None,
    verify_billing: bool = True,
    redactor: SecretRedactor | None = None,
) -> CleanupReport:
    report = CleanupReport()
    if abandon_unknown_track is not None:
        try:
            service.reconciler.abandon_allocation(abandon_unknown_track)
            report.preserved_summary.append(
                f"Manually abandoned allocation {abandon_unknown_track}"
            )
        except Exception:  # noqa: BLE001 - isolate opaque provider failures
            report.failed_items.append(f"abandon allocation {abandon_unknown_track}")
    if stop_running:
        _stop(service, report)
    _release(service, report)
    _verify(service, report, stop_running, verify_billing)
    if purge_cache:
        root = service.store.path.parent
        try:
            with (
                (root / "input_upload_index.lock").open("a+b") as handle,
                exclusive_file_lock(handle),
            ):
                (root / "input_upload_index.json").unlink(missing_ok=True)
                staging = root / "input_staging"
                if staging.exists():
                    shutil.rmtree(staging)
        except OSError:
            report.failed_items.append("purge local input cache")
    else:
        report.preserved_summary.append("Input cache preserved")
    if report.failed_items:
        report.status = CleanupStatus.FAILED
        report.exit_code = 1
    elif report.unknown_items or report.unattributed_remote_leases:
        report.status = CleanupStatus.UNKNOWN_NEEDS_CHECK
        report.exit_code = 2
    elif report.still_running_tracks:
        report.status = CleanupStatus.ACTIVE_WORK_REMAINING
        report.exit_code = 2
    if report.still_running_tracks:
        report.next_actions.append(
            "Wait for active tracks or stop them in a human terminal"
        )
    if report.exit_code:
        report.next_actions.extend(
            [
                "colab sessions",
                "colab usage",
                "ml-orch cleanup" + (" --stop-running" if stop_running else ""),
            ]
        )
    scrub = redactor or SecretRedactor()
    data = {k: scrub.redact_data(v) for k, v in report.to_dict().items()}
    data["status"] = report.status
    return CleanupReport(**data)
