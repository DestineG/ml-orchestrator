from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import Count, Digest, Message, Name, Positive
from .enums import ObjectPackaging
from .errors import PathSecurityError, StorageIntegrityError

JOB_OUT = "JOB_OUT"
JOB_CKPT = "JOB_CKPT"
JOB_SCRATCH = "JOB_SCRATCH"
JOB_STOP_FILE = "JOB_STOP_FILE"
JOB_PROGRESS_FILE = "JOB_PROGRESS_FILE"
JOB_RESUME_FROM = "JOB_RESUME_FROM"
JOB_ATTEMPT_ID = "JOB_ATTEMPT_ID"
JOB_GENERATION = "JOB_GENERATION"
JOB_SPEC_SHA256 = "JOB_SPEC_SHA256"
JOB_RESULT_FILE = "JOB_RESULT_FILE"

JOB_CPU_MILLICORES = "JOB_CPU_MILLICORES"
JOB_RAM_LIMIT_BYTES = "JOB_RAM_LIMIT_BYTES"
JOB_RAM_AVAILABLE_BYTES = "JOB_RAM_AVAILABLE_BYTES"
JOB_GPU_COUNT = "JOB_GPU_COUNT"
JOB_GPU_VRAM_TOTAL_BYTES = "JOB_GPU_VRAM_TOTAL_BYTES"
JOB_GPU_VRAM_FREE_BYTES = "JOB_GPU_VRAM_FREE_BYTES"
JOB_SHM_FREE_BYTES = "JOB_SHM_FREE_BYTES"

EXIT_OK = 0
EXIT_GRACEFUL_STOP = 75
EXIT_HARDWARE_INCOMPATIBLE = 78


@dataclass(frozen=True)
class WorkloadEnv(Message):
    out: Name
    ckpt: Name
    scratch: Name
    stop_file: Name
    progress_file: Name
    resume_from: Name | None
    attempt_id: Name
    generation: Positive
    spec_sha256: Digest
    result_file: Name
    cpu_millicores: Count | None = None
    ram_limit_bytes: Count | None = None
    ram_available_bytes: Count | None = None
    gpu_count: Count | None = None
    gpu_vram_total_bytes: Count | None = None
    gpu_vram_free_bytes: Count | None = None
    shm_free_bytes: Count | None = None

    def to_env(self) -> dict[str, str]:
        return {
            "JOB_" + k.upper(): str(v) if v is not None else ""
            for k, v in self.to_dict().items()
            if v is not None or k == "resume_from"
        }


@dataclass(frozen=True)
class ProgressReport(Message):
    global_step: Count
    epoch: Count
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class WorkloadResult(Message):
    metrics: Mapping[str, float]
    artifacts: tuple[Name, ...]


def validate_checkpoint_name(name: str, *, is_directory: bool = False) -> None:
    """Require a numeric version in a single published basename."""
    stem, dot, suffix = name.rpartition(".")
    if (
        name.startswith(".")
        or re.search(r"[/\\\x00-\x1f\x7f]", name)
        or re.search(r"\.(tmp|part|partial|ready)(?:\.|$)", name, re.IGNORECASE)
        or (not is_directory and (not dot or not suffix.strip()))
        or not re.search(r"[0-9]", name if is_directory else stem)
    ):
        raise ValueError("expected an immutable versioned checkpoint name")


def validate_checkpoint_path(path: Path) -> None:
    if path.is_symlink():
        raise PathSecurityError("checkpoint symlink")
    directory = path.is_dir()
    validate_checkpoint_name(path.name, is_directory=directory)
    if directory:
        marker = path / ".READY"
        if marker.is_symlink():
            raise PathSecurityError("marker symlink")
        if not marker.is_file():
            raise ValueError("directory requires a regular .READY file")
    elif not path.is_file():
        raise ValueError("missing checkpoint file")


@dataclass(frozen=True)
class CheckpointArtifact(Message):
    local_path: Name
    global_step: Count
    packaging: ObjectPackaging = ObjectPackaging.FILE

    @property
    def is_directory(self) -> bool:
        return self.packaging is ObjectPackaging.TAR

    def __post_init__(self) -> None:
        super().__post_init__()
        parts = re.split(r"[/\\]", self.local_path)
        if ".." in parts:
            raise ValueError("checkpoint path traversal")
        validate_checkpoint_name(parts[-1], is_directory=self.is_directory)


@dataclass(frozen=True)
class FileMutationFence(Message):
    inode: Count
    ctime_ns: int
    mtime_ns: int
    size: Count

    @classmethod
    def _from_stat(cls, st: os.stat_result) -> FileMutationFence:
        if not stat.S_ISREG(st.st_mode):
            raise PathSecurityError("expected regular file")
        return cls(st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size)

    @classmethod
    def capture(cls, path: Path) -> FileMutationFence:
        return cls._from_stat(path.lstat())

    @classmethod
    def capture_fd(cls, fd: int) -> FileMutationFence:
        return cls._from_stat(os.fstat(fd))

    def assert_unchanged(self, path: Path) -> None:
        try:
            current = self.capture(path)
        except OSError as exc:
            raise StorageIntegrityError("checkpoint unavailable") from exc
        if self != current:
            raise StorageIntegrityError("checkpoint changed during transfer")

    def assert_unchanged_fd(self, fd: int) -> None:
        try:
            current = self.capture_fd(fd)
        except OSError as exc:
            raise StorageIntegrityError("checkpoint descriptor unavailable") from exc
        if self != current:
            raise StorageIntegrityError("checkpoint changed during transfer")


def validate_stop_exit(stopped_before_launch: bool, exit_code: int | None) -> None:
    if exit_code != (None if stopped_before_launch else EXIT_GRACEFUL_STOP):
        raise ValueError("stop requires no exit before launch or exit 75 after launch")


class WorkloadContract(Protocol):
    def run(self, env: WorkloadEnv) -> int: ...
