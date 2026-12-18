"""Versioned, closed JSON configuration schemas."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated

from ml_orch.contracts import Amount, Count, Message, Name, Positive
from ml_orch.contracts.compute import HardwareRequirement
from ml_orch.contracts.spec_policy import ExperimentPolicy
from ml_orch.contracts.storage import ObjectRef
from ml_orch.core.advisor import TargetProfile
from ml_orch.core.workflow import ArtifactBinding
from ml_orch.ops.redact import detect_suspicious_secrets

Version = Annotated[int, ("const", 1)]
Port = Annotated[int, ("minimum", 1), ("maximum", 65535)]


@dataclass(frozen=True)
class StorageConfig(Message):
    type: Name
    namespace: Name | None = None
    folder: Name | None = None
    base_url: Name | None = None
    proxy_url: Name | None = None
    credential_ref: Name | None = None
    root: Name | None = None
    namespace_id: Name | None = None
    root_folder_id: Name | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.type not in ("local_dir", "lan_http", "gdrive"):
            raise ValueError("unknown storage type")
        if self.namespace and self.namespace_id:
            raise ValueError("ambiguous namespace")
        if self.type == "local_dir":
            if not (self.root or self.folder) or self.credential_ref:
                raise ValueError("local storage requires a directory")
        elif not self.credential_ref or not re.fullmatch(
            r"env:[A-Za-z_]\w*|file:.+|rclone:.+:[^:]+", self.credential_ref
        ):
            raise ValueError("explicit credential reference required")
        elif self.type == "lan_http" and not self.base_url:
            raise ValueError("missing base_url")
        elif self.type == "gdrive" and not (self.folder or self.root_folder_id):
            raise ValueError("missing drive folder")


@dataclass(frozen=True)
class TargetConfig(Message):
    compute_type: Name
    storage: Name
    account_id: Name | None = None
    host: Name | None = None
    user: Name | None = None
    port: Port = 22
    identity_file: Name | None = None
    slot_dir: Name = "$HOME/.ml_orch/slots"
    allowed_gpu_ids: tuple[Name, ...] | None = None
    key_path: Name | None = None
    colab_bin: Name = "colab"
    timeout_s: Amount = 60
    rates: Mapping[Name, Amount] | None = None
    remote_port: Port | None = None
    idle_ttl_s: Count = 120
    drain_timeout_s: Count = 60
    safety_buffer: Amount = 0
    startup_margin_s: Amount = 0
    max_active_leases: Positive | None = None
    profile: TargetProfile | None = None
    bootstrap_mode: Name = "auto"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.compute_type not in (
            "lab_ssh",
            "colab",
            "mock",
        ) or self.bootstrap_mode not in ("auto", "always", "system_only"):
            raise ValueError("invalid compute type or bootstrap mode")
        if self.compute_type == "lab_ssh" and not (self.host and self.user):
            raise ValueError("lab SSH requires host and user")
        if self.timeout_s <= 0 or self.idle_ttl_s > 3600:
            raise ValueError("invalid target timeout")
        if self.remote_port is None:
            object.__setattr__(
                self, "remote_port", 18080 if self.compute_type == "colab" else 8080
            )


@dataclass(frozen=True)
class TargetsConfig(Message):
    state_dir: Name
    storages: Mapping[Name, StorageConfig]
    targets: Mapping[Name, TargetConfig]
    schema_version: Version = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        for key, t in self.targets.items():
            if t.storage not in self.storages or (
                t.profile and t.profile.target_id != key
            ):
                raise ValueError("unknown storage or mismatched profile")


def _input(item: object) -> str | ObjectRef:
    if isinstance(item, str) and item.strip():
        return item
    if isinstance(item, Mapping):
        return ObjectRef.from_dict(item)
    raise ValueError("invalid input")


@dataclass(frozen=True)
class JobConfig(Message):
    entrypoint: tuple[Name, ...]
    policy: ExperimentPolicy
    code_dir: Name | None = None
    code_file: Name | None = None
    datasets: tuple[object, ...] = ()
    initial_weights: object = None
    hardware: HardwareRequirement = field(default_factory=HardwareRequirement)
    hyperparameters: Mapping[str, object] = field(default_factory=dict)
    seed: int = 0
    precision: Name = "fp32"
    dataset_version: Name = "default"
    split_version: Name = "default"
    target_id: Name | None = None
    candidate_targets: tuple[Name, ...] = ()
    grant_id: Name | None = None
    ignore_file: Name | None = None
    lock_file: Name | None = None
    schema_version: Version = 1

    def __post_init__(self) -> None:
        # Normalize already constructed references before the JSON codec runs.
        if isinstance(self.datasets, (tuple, list)):
            object.__setattr__(
                self,
                "datasets",
                tuple(
                    x.to_dict() if isinstance(x, ObjectRef) else x
                    for x in self.datasets
                ),
            )
        if isinstance(self.initial_weights, ObjectRef):
            object.__setattr__(self, "initial_weights", self.initial_weights.to_dict())
        super().__post_init__()
        if (
            bool(self.code_dir) == bool(self.code_file)
            or not self.entrypoint
            or (self.target_id and self.candidate_targets)
        ):
            raise ValueError(
                "expected one code source, entrypoint and unambiguous routing"
            )
        if detect_suspicious_secrets((self.hyperparameters, self.entrypoint)):
            raise ValueError("suspected secret in job")
        object.__setattr__(self, "datasets", tuple(map(_input, self.datasets)))
        if self.initial_weights is not None:
            object.__setattr__(self, "initial_weights", _input(self.initial_weights))


@dataclass(frozen=True)
class WorkflowNodeConfig(Message):
    node_id: Name
    job: JobConfig
    depends_on: tuple[Name, ...] = ()
    relay_after: Name | None = None
    allow_cold_fallback: bool = False
    bindings: tuple[ArtifactBinding, ...] = ()
    candidate_targets: tuple[Name, ...] = ()


@dataclass(frozen=True)
class WorkflowConfig(Message):
    name: Name
    nodes: tuple[WorkflowNodeConfig, ...]
    grant_id: Name | None = None
    schema_version: Version = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        ids = {node.node_id for node in self.nodes}
        if not ids or len(ids) != len(self.nodes):
            raise ValueError("missing or duplicate workflow nodes")
