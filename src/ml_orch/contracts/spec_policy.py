from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from . import (
    Amount,
    Count,
    Digest,
    HeaderToken,
    Message,
    Name,
    Positive,
    canonical_json,
)
from .compute import HardwareRequirement
from .enums import AttemptState, EventKind, LeaseState
from .storage import ObjectRef


@dataclass(frozen=True)
class ExperimentSpec(Message):
    code_sha256: Digest
    dataset_version: Name
    split_version: Name
    hyperparameters: Mapping[str, object]
    seed: int
    dependency_lock_sha256: Digest
    precision: Name
    initial_weights_sha256: Digest | None
    entrypoint: tuple[Name, ...]
    hardware: HardwareRequirement = field(default_factory=HardwareRequirement)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.entrypoint:
            raise ValueError("empty entrypoint")

    def compute_spec_sha256(self) -> str:
        return compute_spec_sha256(self)


def compute_spec_sha256(spec: ExperimentSpec) -> str:
    """Hash only scientific inputs with sorted compact UTF-8 JSON, including nested keys.

    Hardware is excluded. Put world_size, global batch and other numerically
    relevant parallelism in hyperparameters.
    """
    data = spec.to_dict()
    scientific = {
        k: data[k]
        for k in (
            "code_sha256",
            "dataset_version",
            "split_version",
            "hyperparameters",
            "seed",
            "dependency_lock_sha256",
            "precision",
            "initial_weights_sha256",
            "entrypoint",
        )
    }
    return hashlib.sha256(canonical_json(scientific)).hexdigest()


@dataclass(frozen=True)
class RelayPlacement(Message):
    after_track_id: Name
    after_attempt_id: Name
    idempotency_key: HeaderToken
    allow_cold_fallback: bool = False


@dataclass(frozen=True)
class UsageSummary(Message):
    samples: Count = 0
    mean_gpu_pct: Amount | None = None
    peak_gpu_bytes: Count | None = None
    peak_ram_bytes: Count | None = None
    peak_cpu_millicores: Count | None = None
    oom_kills: Count | None = None
    last_seq: Count = 0


@dataclass(frozen=True)
class ExperimentPolicy(Message):
    """Durations are relative seconds. The node derives monotonic deadlines."""

    heartbeat_timeout_s: Positive
    authorized_duration_s: Positive
    hard_deadline_s: Positive
    policy_rev: Count = 0
    max_cu: Amount | None = None
    max_usd: Amount | None = None
    max_upload_gb: Amount | None = None
    latest: Positive = 3
    keep_best: bool = True
    allow_warm_reuse: bool = False
    idle_ttl_s: Count | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            not self.heartbeat_timeout_s
            < self.authorized_duration_s
            < self.hard_deadline_s
        ):
            raise ValueError(
                "expected heartbeat_timeout_s < authorized_duration_s < hard_deadline_s"
            )


@dataclass(frozen=True)
class TrackState(Message):
    track_id: Name
    spec_sha256: Digest
    policy_rev: Count
    attempt_state: AttemptState
    attempt_id: Name | None = None
    generation: Positive | None = None
    lease_id: Name | None = None
    lease_state: LeaseState | None = None
    resume_anchor: ObjectRef | None = None
    latest_manifest_ref: ObjectRef | None = None
    target_id: Name | None = None


@dataclass(frozen=True)
class SemanticEvent(Message):
    track_id: Name
    kind: EventKind
    created_at_s: Amount
    message: str
    attempt_id: Name | None = None
    generation: Positive | None = None


class ControlService(Protocol):
    def submit_experiment(
        self,
        spec: ExperimentSpec,
        policy: ExperimentPolicy,
        *,
        target_id: str | None = None,
        relay: RelayPlacement | None = None,
    ) -> TrackState: ...
    def get_experiment_state(self, track_id: str) -> TrackState: ...
    def update_policy(self, track_id: str, policy: ExperimentPolicy) -> TrackState: ...
    def stop_experiment(self, track_id: str) -> TrackState: ...
    def resume_experiment(
        self,
        track_id: str,
        *,
        allow_restart_from_scratch: bool = False,
        target_id: str | None = None,
        relay: RelayPlacement | None = None,
    ) -> TrackState:
        """Require a verified resume anchor unless a fresh start is explicitly allowed."""
        ...
