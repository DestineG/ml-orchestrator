"""Foreground orchestration. Planning never opens a journal or binds storage."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from functools import cached_property
from graphlib import TopologicalSorter
from itertools import count
from pathlib import Path
from typing import Any

from ml_orch.bootstrap.pyz import build_runtime_bundle
from ml_orch.config.loader import (
    build_execution_targets,
    load_targets_config,
    loads_strict_json,
)
from ml_orch.config.schema import (
    JobConfig,
    TargetsConfig,
    WorkflowConfig,
    WorkflowNodeConfig,
)
from ml_orch.contracts import canonical_json
from ml_orch.contracts import runtime_api as api
from ml_orch.contracts.compute import ComputeProvider, GPUInfo
from ml_orch.contracts.enums import (
    AttemptState,
    BillingUnit,
    IsolationMode,
    LeaseState,
    ManifestKind,
    TrustLevel,
)
from ml_orch.contracts.errors import (
    BudgetExceededError,
    MlOrchError,
    TargetUnavailableError,
)
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import ManifestDocument, ObjectRef
from ml_orch.core.advisor import RightSizingAdvisor
from ml_orch.core.broker import HttpRuntimeClient
from ml_orch.core.grants import (
    BudgetGrant,
    GrantExceededError,
    check_grant_admission,
    grant_available,
)
from ml_orch.core.local_service import LocalControlService
from ml_orch.core.state_machines import AttemptStateMachine
from ml_orch.core.targets import ExecutionTarget
from ml_orch.core.workflow import (
    NodeState,
    WorkflowEngine,
    WorkflowNode,
    WorkflowSpec,
    WorkflowState,
    WorkflowStatus,
    _ordered,
)
from ml_orch.ops.redact import SecretRedactor, detect_suspicious_secrets
from ml_orch.packaging.inputs import InputPackager
from ml_orch.providers.compute.colab import ColabProvider
from ml_orch.providers.compute.lab_ssh import LabHostConfig, LabSSHProvider
from ml_orch.providers.compute.mock import DEFAULT_CAPABILITIES, MockComputeProvider

Config = JobConfig | WorkflowConfig
CACHE_LIMIT = 1024 * 1024


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class _MockRuntime:
    """Offline protocol simulator. Publish real manifests without executing user code."""

    def __init__(self, service: LocalControlService, url: str) -> None:
        self.service = service
        self.target, self.lease = url.removeprefix("mock://").rsplit("/", 1)

    def healthz(self) -> api.HealthzResponse:
        lease = next(
            item
            for item in self.service.list_leases(self.target)
            if item.lease_id == self.lease
        )
        return api.HealthzResponse(
            (GPUInfo("0", "mock", 2**34, True),),
            IsolationMode.PGID,
            TrustLevel.L0,
            True,
            2**35,
            2**36,
            2**33,
            0,
            False,
            api.PROTOCOL_VERSION,
            lease_epoch=lease.lease_epoch,
            handoff_token=lease.handoff.token if lease.handoff else None,
        )

    def start_job(self, request: api.StartJobRequest) -> api.StartJobResponse:
        return api.StartJobResponse(request.body.fence)

    def update_policy(
        self, request: api.UpdatePolicyRequest
    ) -> api.UpdatePolicyResponse:
        return api.UpdatePolicyResponse(
            request.body.fence, request.body.policy.policy_rev
        )

    def stop_job(self, request: api.StopJobRequest) -> api.StopJobResponse:
        return api.StopJobResponse(request.body.fence)

    def get_logs(self, query: api.LogsQuery) -> api.LogsResponse:
        raw = b"mock: inputs verified\nmock: simulated execution\nmock: publishing result.json\n"
        start = min(query.offset, len(raw))
        chunk = raw[start : start + query.limit]
        return api.LogsResponse(
            query.attempt_id, 0, start + len(chunk), False, chunk.decode()
        )

    def get_state(self, query: api.StateQuery) -> api.RuntimeStateResponse:
        store = self.service.store
        with store.lock:
            a = store.data.attempts[query.attempt_id]
            t = store.data.tracks[a.track_id or ""]
        storage = self.service.resolve(t.target_id).storage
        prefix = f"tracks/{t.track_id}/attempts/{a.attempt_id}"
        artifacts: tuple[ObjectRef, ...] = ()
        if not a.stop:
            with tempfile.TemporaryDirectory() as folder:
                result = Path(folder) / "result.json"
                result.write_bytes(b'{"metrics":{},"artifacts":[]}')
                artifacts = (storage.put_file(str(result), prefix + "/result.json"),)
        doc = ManifestDocument(
            t.track_id,
            a.attempt_id,
            a.generation,
            query.lease_id,
            1,
            ManifestKind.TERMINAL_STOPPED
            if a.stop
            else ManifestKind.TERMINAL_SUCCEEDED,
            t.spec.compute_spec_sha256(),
            time.time(),
            artifacts=artifacts,
            stopped_before_launch=bool(a.stop),
            exit_code=None if a.stop else 0,
        )
        storage.commit_manifest(prefix, doc)
        return api.RuntimeStateResponse(
            query.to_fence(),
            AttemptState.STOPPED if a.stop else AttemptState.SUCCEEDED,
            0,
            0,
            0,
            t.policy.policy_rev,
            exit_code=doc.exit_code,
            stopped_before_launch=doc.stopped_before_launch,
        )


class _ForegroundEngine(WorkflowEngine):
    """Capture logs before the engine releases a terminal attempt."""

    def __init__(self, app: OrchestratorApp) -> None:
        self.app = app
        self.auto_resume = False
        super().__init__(app.service, advisor=app.advisor)

    def _poll(self, state: NodeState, stopping: bool) -> NodeState:
        if not stopping and state.track_id:
            current = self.service.get_experiment_state(state.track_id)
            if current.attempt_id == state.attempt_id:
                self.app.capture(current)
            if self.auto_resume and current.attempt_state is AttemptState.LOST:
                current = self.app.try_resume(current)
            if current.attempt_id != state.attempt_id:
                state = replace(
                    state, attempt_id=current.attempt_id, target_id=current.target_id
                )
        result = super()._poll(state, stopping)
        if self.auto_resume and not stopping and state.track_id:
            current = self.service.get_experiment_state(state.track_id)
            if current.attempt_state is AttemptState.LOST:
                resumed = self.app.try_resume(current)
                if resumed.attempt_id != current.attempt_id:
                    return replace(state, attempt_id=resumed.attempt_id)
        return result


class OrchestratorApp:
    def __init__(
        self,
        config: TargetsConfig | str | Path = "targets.json",
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.config = (
            config if isinstance(config, TargetsConfig) else load_targets_config(config)
        )
        self.root = Path(self.config.state_dir)
        self.redactor = redactor or SecretRedactor()
        self.redactor.register(
            *(v for k, v in os.environ.items() if detect_suspicious_secrets({k: v}))
        )
        for storage in self.config.storages.values():
            ref = storage.credential_ref or ""
            if ref.startswith("env:"):
                self.redactor.register(os.getenv(ref[4:], ""))
        self.cursors: dict[str, tuple[str, int]] = {}

    def compute(self, key: str) -> ComputeProvider:
        t = self.config.targets[key]
        if t.compute_type == "mock":
            rates = t.rates or {}
            if len(rates) > 1:
                raise ValueError("mock requires one billing unit")
            unit = BillingUnit(next(iter(rates), "CU"))
            return MockComputeProvider(
                replace(DEFAULT_CAPABILITIES, billing_unit=unit),
                rate_per_hour=rates.get(unit.value, 1),
                connect_url_factory=lambda lease, port: "mock://" + key + "/" + lease,
            )
        if t.compute_type == "colab":
            return ColabProvider(
                account_id=t.account_id,
                rates=t.rates,
                colab_bin=t.colab_bin,
                key_path=Path(t.key_path) if t.key_path else None,
                timeout_s=t.timeout_s,
            )
        return LabSSHProvider(
            LabHostConfig(
                key,
                t.host or "",
                t.user or "",
                port=t.port,
                identity_file=t.identity_file,
                slot_dir=t.slot_dir,
                allowed_gpu_ids=t.allowed_gpu_ids,
            )
        )

    @cached_property
    def targets(self) -> list[ExecutionTarget]:
        targets, _, secrets = build_execution_targets(self.config)
        self.redactor.register(*secrets)
        return [
            replace(t, provider=self.compute(t.target_id), billing_scope="")
            if isinstance(t.provider, MockComputeProvider)
            else t
            for t in targets
        ]

    @cached_property
    def packager(self) -> InputPackager:
        return InputPackager(self.root)

    @cached_property
    def service(self) -> LocalControlService:
        service = LocalControlService(
            state_dir=self.root,
            targets=self.targets,
            target_input_resolver=self.packager.target_input_resolver,
        )
        service.broker.client_factory = lambda url: (
            _MockRuntime(service, url)
            if url.startswith("mock://")
            else HttpRuntimeClient(url)
        )
        for target in self.targets:
            p = target.provider
            if isinstance(p, MockComputeProvider):
                leases = service.list_leases(target.target_id)
                p._ids = count(1 + len(leases))
                for lease in leases:
                    if lease.descriptor and lease.state != LeaseState.RELEASED:
                        key = lease.descriptor.lease_id
                        p._leases[key] = lease.descriptor
                        p._hidden[key] = 0
                        if lease.hardware_profile:
                            p._hardware[key] = lease.hardware_profile
        return service

    @cached_property
    def advisor(self) -> RightSizingAdvisor:
        return RightSizingAdvisor(
            self.service,
            {k: t.profile for k, t in self.config.targets.items() if t.profile},
        )

    @cached_property
    def engine(self) -> _ForegroundEngine:
        return _ForegroundEngine(self)

    def doctor(self) -> dict[str, Any]:
        checks: dict[str, Any] = {}
        for key, t in self.config.targets.items():
            try:
                p = self.compute(key)
                if isinstance(p, ColabProvider):
                    p._key()
                if t.identity_file and not Path(t.identity_file).is_file():
                    raise ValueError("missing SSH key")
                if isinstance(p, LabSSHProvider):
                    # The lab slot-list RPC can initialize remote metadata.
                    with p._ssh(p.host.hostname, p.host.port) as ssh:
                        subprocess.run(
                            [
                                *ssh,
                                "-o",
                                "StrictHostKeyChecking=yes",
                                "lab-target",
                                "true",
                            ],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=t.timeout_s,
                            check=True,
                        )
                    billing = None
                else:
                    billing = p.get_billing()
                s = self.config.storages[t.storage]
                if s.type == "local_dir":
                    root = Path(s.root or s.folder or "").resolve()
                    while not root.exists():
                        root = root.parent
                    if not root.is_dir() or not os.access(root, os.R_OK | os.W_OK):
                        raise ValueError("unavailable storage directory")
                else:
                    bindings, _, secrets = build_execution_targets(
                        replace(self.config, targets={key: t})
                    )
                    self.redactor.register(*secrets)
                    bindings[0].storage.list("inputs/").require_complete()
                checks[key] = {
                    "ok": True,
                    "billing": billing.to_dict() if billing else None,
                }
            except Exception as exc:  # noqa: BLE001 - isolate adapter diagnostics
                checks[key] = {"ok": False, "error": type(exc).__name__}
        return {
            "python": sys.version.split()[0],
            "bundle_sha256": build_runtime_bundle().sha256,
            "targets": checks,
            "ok": bool(checks) and all(row["ok"] for row in checks.values()),
        }

    def nodes(self, cfg: Config) -> tuple[WorkflowNodeConfig, ...]:
        return (
            cfg.nodes
            if isinstance(cfg, WorkflowConfig)
            else (WorkflowNodeConfig("job", cfg),)
        )

    def routes(self, n: WorkflowNodeConfig) -> tuple[str, ...]:
        j = n.job
        ids = (
            n.candidate_targets
            or j.candidate_targets
            or ((j.target_id,) if j.target_id else tuple(self.config.targets))
        )
        if not ids or any(k not in self.config.targets for k in ids):
            raise ValueError("unknown or missing target")
        return ids

    def plan_job(self, job_cfg: JobConfig) -> dict[str, Any]:
        return self.plan(job_cfg)

    def plan_workflow(self, wf_cfg: WorkflowConfig) -> dict[str, Any]:
        return self.plan(wf_cfg)

    def plan(self, cfg: Config) -> dict[str, Any]:
        nodes = []
        graph = {n.node_id: n.depends_on for n in self.nodes(cfg)}
        TopologicalSorter(graph).prepare()
        for node in self.nodes(cfg):
            if (
                not set(node.depends_on).issubset(graph)
                or len(set(node.depends_on)) != len(node.depends_on)
                or (node.relay_after and node.relay_after not in node.depends_on)
                or any(b.from_node not in node.depends_on for b in node.bindings)
            ):
                raise ValueError("invalid workflow dependencies")
        totals = {"CU": 0.0, "USD": 0.0}
        warnings = []
        parents = {n.relay_after for n in self.nodes(cfg)}
        for n in self.nodes(cfg):
            j = n.job
            if (
                detect_suspicious_secrets((j.hyperparameters, j.entrypoint))
                or self.redactor.data(j.entrypoint) != list(j.entrypoint)
                or self.redactor.data(j.to_dict()["hyperparameters"])
                != j.to_dict()["hyperparameters"]
            ):
                raise ValueError("suspected secret in job")
            options: list[dict[str, Any]] = []
            for key in self.routes(n):
                t = self.config.targets[key]
                p = self.compute(key)
                caps = p.capabilities()
                unit = caps.billing_unit
                rate = p.estimate_rate_per_hour(j.hardware)
                cost = rate * ((j.policy.hard_deadline_s + t.startup_margin_s) / 3600)
                cap = j.policy.max_cu if unit == BillingUnit.CU else j.policy.max_usd
                if unit == BillingUnit.NONE:
                    cost = 0
                    cap = None
                if not caps.supports_native_deadline:
                    warnings.append(f"{key}: best-effort stop only, no native deadline")
                acct = (
                    f":{t.account_id}"
                    if t.account_id and t.compute_type == "colab"
                    else ""
                )
                hold = 0.0
                if n.node_id in parents and unit != BillingUnit.NONE:
                    ttl = min(
                        t.idle_ttl_s,
                        j.policy.idle_ttl_s
                        if j.policy.idle_ttl_s is not None
                        else t.idle_ttl_s,
                    )
                    hold = (
                        rate
                        * (
                            ttl
                            + ExecutionTarget.recycle_timeout_s
                            + ExecutionTarget.idle_watchdog_margin_s
                            + 30
                        )
                        / 3600
                    )
                options.append(
                    {
                        "relay_hold": hold,
                        "target_id": key,
                        "billing_scope": f"{caps.provider_name}:{unit.value}{acct}",
                        "billing_unit": unit.value,
                        "rate_per_hour": rate,
                        "worst_case": cost,
                        "cap": cap,
                        "reservation": max(cost, cap or 0),
                        "supports_native_deadline": caps.supports_native_deadline,
                    }
                )
            costs = {
                u: max(
                    (
                        o["reservation"] + o["relay_hold"]
                        for o in options
                        if o["billing_unit"] == u
                    ),
                    default=0,
                )
                for u in totals
            }
            for u, amount in costs.items():
                totals[u] += amount
            nodes.append(
                {
                    "node_id": n.node_id,
                    "hardware": j.hardware.to_dict(),
                    "targets": options,
                    "hard_deadline_s": j.policy.hard_deadline_s,
                    "relay_after": n.relay_after,
                    "depends_on": n.depends_on,
                    "worst_case": costs,
                }
            )
        payload: dict[str, Any] = {
            "nodes": nodes,
            "total": totals,
            "warnings": sorted(set(warnings)),
            "config_digest": hashlib.sha256(
                canonical_json(
                    [replace(cfg, grant_id=None).to_dict(), self.config.to_dict()]
                )
            ).hexdigest(),
        }
        payload["plan_digest"] = hashlib.sha256(canonical_json(payload)).hexdigest()
        return payload

    def grant(self, key: str) -> BudgetGrant:
        try:
            return self.service.get_grant(key)
        except KeyError:
            raise GrantExceededError("unknown grant") from None

    def mint(
        self,
        plan: dict[str, Any],
        limit: float | None,
        ttl: float,
        warm: bool,
        resume: bool,
    ) -> BudgetGrant:
        paid = [
            o
            for node in plan["nodes"]
            for o in node["targets"]
            if o["billing_unit"] != "NONE"
        ]
        scopes = {o["billing_scope"] for o in paid}
        if len(scopes) != 1:
            raise ValueError("a grant must cover exactly one paid billing scope")
        return self.service.create_grant(
            billing_scope=scopes.pop(),
            max_spend=limit if limit is not None else sum(plan["total"].values()),
            expires_at_s=time.time() + ttl,
            allowed_targets=tuple(sorted({o["target_id"] for o in paid})),
            allow_warm_reuse=warm,
            allow_resume=resume,
            acknowledged_best_effort_stop=True,
            note="plan:" + plan["plan_digest"],
        )

    def validate(self, plan: dict[str, Any], grant: BudgetGrant | None) -> None:
        if (
            grant
            and grant.note
            and grant.note.startswith("plan:")
            and grant.note != "plan:" + plan["plan_digest"]
        ):
            raise GrantExceededError("grant belongs to another plan")
        leases = self.service.list_leases()
        for node in plan["nodes"]:
            for o in node["targets"]:
                if o["billing_unit"] == "NONE":
                    continue
                if o["cap"] is not None and (
                    o["cap"] <= 0 or o["cap"] < o["worst_case"]
                ):
                    raise BudgetExceededError("budget cannot fund deadline")
                check_grant_admission(
                    grant,
                    leases,
                    billing_scope=o["billing_scope"],
                    target_id=o["target_id"],
                    supports_native_deadline=o["supports_native_deadline"],
                    needed_amount=o["reservation"],
                    duration_s=node["hard_deadline_s"],
                    requires_warm_reuse=bool(node["relay_after"]),
                )
        if grant and sum(plan["total"].values()) > grant_available(grant, leases):
            raise GrantExceededError("insufficient available grant balance")

    def submit(
        self, cfg: Config, grant: BudgetGrant | None, key: str | None
    ) -> WorkflowState:
        plan = self.plan(cfg)
        # The engine compares the complete canonical spec before replaying a receipt.
        # A replay must not reserve the same budget twice.
        replay = False
        if key:
            with self.engine._locked():
                replay = key in self.engine._journal.receipts
        if not replay:
            self.validate(plan, grant)
        elif (
            grant
            and grant.note
            and grant.note.startswith("plan:")
            and grant.note != "plan:" + plan["plan_digest"]
        ):
            raise GrantExceededError("grant belongs to another plan")
        nodes = self.nodes(cfg)
        parents = {n.relay_after for n in nodes}
        specs = []
        recipes: dict[str, Any] = {}
        for n in nodes:
            spec, _ = self.packager.prepare_spec_and_inputs(n.job, self.targets)
            digest = spec.compute_spec_sha256()
            recipe = n.job.to_dict()
            if digest in recipes and recipes[digest]["datasets"] != recipe["datasets"]:
                raise ValueError("distinct datasets require distinct dataset_version")
            recipes[digest] = recipe
            warm = bool(n.relay_after or n.node_id in parents) and (
                not grant or grant.allow_warm_reuse
            )
            ids = self.routes(n)
            specs.append(
                WorkflowNode(
                    n.node_id,
                    spec,
                    replace(n.job.policy, allow_warm_reuse=warm),
                    n.depends_on,
                    ids[0] if len(ids) == 1 else None,
                    ids if len(ids) > 1 else (),
                    n.relay_after,
                    n.allow_cold_fallback,
                    n.bindings,
                )
            )
        wf = WorkflowSpec(
            tuple(specs),
            cfg.name if isinstance(cfg, WorkflowConfig) else "job",
            grant.grant_id if grant else None,
        )
        _ordered(wf)
        state = self.engine.submit_workflow(wf, idempotency_key=key)
        if replay and state.status != WorkflowStatus.PENDING:
            return state
        atomic(
            self.root / "recipes" / (state.workflow_id + ".json"),
            canonical_json(recipes),
        )
        return self.tick(state.workflow_id)

    def tick(self, key: str) -> WorkflowState:
        state = self.engine.get_workflow_state(key)
        path = self.root / "recipes" / (state.workflow_id + ".json")
        if path.exists():
            recipes = loads_strict_json(path.read_bytes())
            for n in state.spec.nodes:
                if state.nodes[n.node_id].status.value != "PENDING":
                    continue
                digest = n.spec.compute_spec_sha256()
                if digest not in self.packager._prepared:
                    spec, _ = self.packager.prepare_spec_and_inputs(
                        JobConfig.from_dict(recipes[digest]), self.targets
                    )
                    if spec != n.spec:
                        raise ValueError("workflow inputs changed")
        state = self.engine.tick_workflow(key)
        if not any(n.status.value == "PENDING" for n in state.nodes.values()):
            path.unlink(missing_ok=True)
        if state.status in (
            WorkflowStatus.FAILED,
            WorkflowStatus.STOPPED,
            WorkflowStatus.SUCCEEDED,
        ):
            attempts = {n.attempt_id for n in state.nodes.values() if n.attempt_id}
            for lease in self.service.list_leases():
                if lease.state == LeaseState.IDLE and lease.last_attempt_id in attempts:
                    self.service._release_idle(lease)
        self.publish(state)
        return state

    def capture(self, state: TrackState) -> None:
        attempt = state.attempt_id
        if (
            not attempt
            or not state.lease_id
            or not state.generation
            or state.lease_state != LeaseState.OCCUPIED
        ):
            return
        path = self.root / "logs" / (attempt + ".log")
        meta = path.with_suffix(".cursor")
        if attempt not in self.cursors and meta.exists():
            cursor = loads_strict_json(meta.read_bytes())
            self.cursors[attempt] = (cursor["stream_id"], cursor["offset"])
        stream, offset = self.cursors.get(attempt, ("", 0))
        query = api.LogsQuery(
            state.lease_id, attempt, state.generation, offset, 65536, stream or None
        )
        try:
            result = self.service.broker.call(
                state.lease_id,
                lambda client: client.get_logs(query),
                target_id=state.target_id or "default",
            )
        except (OSError, RuntimeError, ValueError, MlOrchError):
            return
        data = b""
        if (
            path.exists()
            and stream == result.stream_id
            and offset >= result.earliest_offset
        ):
            data = path.read_bytes()
        raw = self.redactor.text(data.decode(errors="replace") + result.data).encode()
        atomic(path, raw[-CACHE_LIMIT:])
        self.cursors[attempt] = (result.stream_id, result.next_offset)
        atomic(
            meta,
            canonical_json(
                self.redactor.data(
                    {"stream_id": result.stream_id, "offset": result.next_offset}
                )
            ),
        )

    def publish(self, state: WorkflowState | TrackState) -> None:
        broker = self.service.broker
        row = state.to_dict()
        row.pop("spec", None)
        safe = canonical_json(self.redactor.data(row))
        with (self.root / "events.jsonl").open("ab") as stream:
            for event in broker.events:
                stream.write(
                    canonical_json(self.redactor.data(event.to_dict())) + b"\n"
                )
            stream.write(safe + b"\n")
        broker.events.clear()
        atomic(self.root / "live_snapshot.json", safe)

    def try_resume(self, state: TrackState) -> TrackState:
        if state.attempt_state != AttemptState.LOST or not state.resume_anchor:
            return state
        track = self.service.store.snapshot(state.track_id)[0]
        if not track.grant_id:
            return state
        grant = self.grant(track.grant_id)
        if (
            not grant.allow_resume
            or grant.expires_at_s < time.time() + track.policy.hard_deadline_s
            or grant_available(grant, self.service.list_leases()) <= 0
        ):
            return state
        return self.service.resume_experiment(state.track_id, grant_id=track.grant_id)

    def watch_track(
        self, key: str, interval_s: float = 5.0, auto_resume: bool = False
    ) -> TrackState:
        while True:
            self.capture(self.service.get_experiment_state(key))
            state = self.service.poll_track(key, log_offset=None)
            if auto_resume:
                state = self.try_resume(state)
            self.publish(state)
            if AttemptStateMachine.is_terminal(state.attempt_state):
                return state
            time.sleep(interval_s)

    def watch_workflow(
        self, key: str, interval_s: float = 5.0, auto_resume: bool = False
    ) -> WorkflowState:
        self.engine.auto_resume = auto_resume
        while True:
            state = self.tick(key)
            if state.status not in (WorkflowStatus.RUNNING, WorkflowStatus.PENDING):
                return state
            if state.status == WorkflowStatus.PENDING and not any(
                n.submitting for n in state.nodes.values()
            ):
                raise TargetUnavailableError(
                    "capacity unavailable, retry workflow tick " + key
                )
            time.sleep(interval_s)
