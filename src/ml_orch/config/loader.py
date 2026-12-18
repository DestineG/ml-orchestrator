"""Strict JSON loaders. Credentials are resolved only when binding live adapters."""

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any, cast

from ml_orch.bootstrap.pyz import BootstrapMode
from ml_orch.contracts.compute import ComputeProvider, NodeBootstrapConfig
from ml_orch.contracts.storage import StorageBackend, StorageProxyPolicy
from ml_orch.core.advisor import TargetProfile
from ml_orch.core.targets import ExecutionTarget
from ml_orch.ops.redact import detect_suspicious_secrets
from ml_orch.providers.compute.colab import ColabProvider, colab_node_bootstrap_config
from ml_orch.providers.compute.lab_ssh import LabHostConfig, LabSSHProvider
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.storage.gdrive import GoogleDriveBackend, GoogleDriveCredentials
from ml_orch.providers.storage.lan_http import (
    LanHttpStorageBackend,
    lan_node_bootstrap_config,
)
from ml_orch.providers.storage.local_dir import LocalDirBackend

from .schema import JobConfig, StorageConfig, TargetsConfig, WorkflowConfig


def loads_strict_json(raw: str | bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    def number(value: str) -> float:
        n = float(value)
        if not math.isfinite(n):
            raise ValueError("nonfinite JSON number")
        return n

    try:
        data = json.loads(
            raw, object_pairs_hook=pairs, parse_constant=number, parse_float=number
        )
    except (ValueError, RecursionError):
        raise ValueError("invalid JSON, duplicate key or nonfinite number") from None
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")  # noqa: TRY004 - JSON validation
    return data


def resolve_secret_ref(ref: str) -> str | GoogleDriveCredentials:
    kind, _, source = ref.partition(":")
    try:
        if kind == "env" and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", source):
            value = os.environ[source]
        elif kind == "file":
            path = Path(source)
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError
            fd = os.open(
                path,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
            with os.fdopen(fd, "rb") as stream:
                mode = os.fstat(fd).st_mode
                if not stat.S_ISREG(mode) or (
                    os.name == "posix" and stat.S_IMODE(mode) != 0o600
                ):
                    raise ValueError
                value = stream.read().decode().strip()
        elif kind == "rclone":
            filename, section = source.rsplit(":", 1)
            if not filename or not section:
                raise ValueError
            return GoogleDriveCredentials.from_rclone_conf(filename, section)
        else:
            raise ValueError
        if value.strip():
            return value
    except Exception:  # noqa: BLE001 - credential errors can include raw secrets
        raise ValueError(
            "invalid or unavailable credential reference (secret files require 0600)"
        ) from None
    raise ValueError(
        "invalid or unavailable credential reference (secret files require 0600)"
    )


def _read(path: str | Path) -> dict[str, Any]:
    data = loads_strict_json(Path(path).read_bytes())
    if "schema_version" not in data or detect_suspicious_secrets(data):
        raise ValueError("missing schema_version or suspected plaintext secret")
    return data


def load_targets_config(path: str | Path) -> TargetsConfig:
    data = _read(path)
    if isinstance(data.get("targets"), dict):
        for key, target in data["targets"].items():
            if isinstance(target, dict) and isinstance(target.get("profile"), dict):
                target["profile"].setdefault("target_id", key)
    cfg = TargetsConfig.from_dict(data)
    _validate_targets(cfg)
    return cfg


def _validate_targets(cfg: TargetsConfig) -> None:
    for t in cfg.targets.values():
        if (
            t.compute_type in ("lab_ssh", "colab")
            and cfg.storages[t.storage].type == "local_dir"
        ):
            raise ValueError("remote compute cannot use local_dir storage")
        if t.compute_type == "colab" and any(v <= 0 for v in (t.rates or {}).values()):
            raise ValueError("Colab rates must be positive")


def load_job_config(path: str | Path) -> JobConfig:
    return JobConfig.from_dict(_read(path))


def load_workflow_config(path: str | Path) -> WorkflowConfig:
    data = _read(path)
    if isinstance(data.get("nodes"), list):
        for node in data["nodes"]:
            if isinstance(node, dict) and isinstance(node.get("job"), str):
                node["job"] = load_job_config(Path(path).parent / node["job"])
    return WorkflowConfig.from_dict(data)


class _LiveBootstrap(NodeBootstrapConfig):
    """Keep credentials out of target diagnostics and template serialization."""

    def __repr__(self) -> str:
        return "NodeBootstrapConfig(<private environment>)"

    def to_dict(self) -> dict[str, object]:
        data = super().to_dict()
        # Only a bound request needs the original environment for the provider RPC.
        if "ML_ORCH_LEASE_ID" not in self.env:
            data["env"] = {
                k: v
                for k, v in self.env.items()
                if k not in {"ML_ORCH_STORAGE_TOKEN", "ML_ORCH_DRIVE_JSON"}
            }
        return data


def _storage(
    s: StorageConfig, secrets: list[str], port: int | None
) -> tuple[StorageBackend, NodeBootstrapConfig | None]:
    if s.type == "local_dir":
        return LocalDirBackend(Path(s.root or s.folder or "")), None
    raw = resolve_secret_ref(s.credential_ref or "")
    if isinstance(raw, str):
        secrets.append(raw)
    if s.type == "lan_http":
        if not isinstance(raw, str) or not s.base_url:
            raise ValueError
        ns = s.namespace or s.namespace_id
        return LanHttpStorageBackend(
            s.base_url, raw, namespace_id=ns
        ), lan_node_bootstrap_config(
            base_url=s.base_url, token=raw, namespace_id=ns, port=port
        )
    creds = (
        GoogleDriveCredentials(**loads_strict_json(raw))
        if isinstance(raw, str)
        else raw
    )
    payload = {
        key: getattr(creds, key)
        for key in (
            "client_id",
            "client_secret",
            "refresh_token",
            "access_token",
            "expires_at_s",
            "token_uri",
        )
    }
    secrets.extend(
        v for v in (creds.client_secret, creds.refresh_token, creds.access_token) if v
    )
    folder = s.folder or s.root_folder_id or ""
    policy = StorageProxyPolicy(
        "gdrive",
        "{attempt_id}",
        ("/content/ml-orch",),
        "tracks/{track_id}/attempts/{attempt_id}",
        ("inputs", "tracks"),
    )
    return GoogleDriveBackend(
        creds, folder, proxy_url=s.proxy_url
    ), colab_node_bootstrap_config(
        root_folder_id=folder,
        policy=policy,
        credentials_json=json.dumps(payload),
        port=port or 18080,
    )


def build_execution_targets(
    cfg: TargetsConfig,
) -> tuple[list[ExecutionTarget], dict[str, TargetProfile], list[str]]:
    _validate_targets(cfg)
    targets = []
    profiles = {}
    secrets: list[str] = []
    for key, t in cfg.targets.items():
        s = cfg.storages[t.storage]
        mode = cast(BootstrapMode, t.bootstrap_mode)
        provider: ComputeProvider
        if t.compute_type == "mock":
            provider = MockComputeProvider()
        elif t.compute_type == "lab_ssh":
            host = LabHostConfig(
                key,
                t.host or "",
                t.user or "",
                port=t.port,
                identity_file=t.identity_file,
                slot_dir=t.slot_dir,
                allowed_gpu_ids=t.allowed_gpu_ids,
                default_runtime_port=t.remote_port or 8080,
            )
            provider = LabSSHProvider(host, bootstrap_mode=mode)
        else:
            provider = ColabProvider(
                account_id=t.account_id,
                colab_bin=t.colab_bin,
                key_path=Path(t.key_path) if t.key_path else None,
                rates=t.rates,
                timeout_s=t.timeout_s,
                bootstrap_mode=mode,
            )
        try:
            storage, bootstrap = _storage(
                s, secrets, t.remote_port if t.compute_type == "colab" else None
            )
        except Exception:  # noqa: BLE001 - sanitize adapter errors
            raise ValueError(
                "unable to configure storage or resolve credentials"
            ) from None
        targets.append(
            ExecutionTarget(
                key,
                provider,
                storage,
                storage_namespace_id=s.namespace
                or s.namespace_id
                or (f"lan_http:{s.base_url}" if s.type == "lan_http" else ""),
                bootstrap_config=_LiveBootstrap(
                    bootstrap.command,
                    bootstrap.env,
                    bootstrap.working_dir,
                    bootstrap.startup_timeout_s,
                )
                if bootstrap
                else None,
                remote_port=t.remote_port or 8080,
                drain_timeout_s=t.drain_timeout_s,
                safety_buffer=t.safety_buffer,
                startup_margin_s=t.startup_margin_s,
                idle_ttl_s=t.idle_ttl_s,
                max_active_leases=t.max_active_leases,
            )
        )
        if t.profile:
            profiles[key] = t.profile
    return targets, profiles, secrets


load_targets = load_targets_config
load_job = load_job_config
load_workflow = load_workflow_config
