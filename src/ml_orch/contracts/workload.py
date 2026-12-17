from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import Count, Digest, Message, Name, Positive
from .errors import StorageIntegrityError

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

    def to_env(self) -> dict[str, str]:
        return {
            "JOB_" + k.upper(): str(v) if v is not None else ""
            for k, v in self.to_dict().items()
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
    if (
        not re.fullmatch(r"[^/\\\x00]+", name)
        or ".tmp" in name.lower()
        or name.endswith(".READY")
        or not re.search(r"(?:^|[._-])[0-9]+(?:[._-]|$)", name)
        or (not is_directory and not Path(name).suffix)
    ):
        raise ValueError("expected an immutable versioned checkpoint name")


def validate_checkpoint_path(path: Path) -> None:
    directory = path.is_dir()
    validate_checkpoint_name(path.name, is_directory=directory)
    if directory:
        if not (path / ".READY").is_file():
            raise ValueError("directory requires .READY")
    elif not path.is_file():
        raise ValueError("missing checkpoint file")


@dataclass(frozen=True)
class CheckpointArtifact(Message):
    local_path: Name
    global_step: Count
    is_directory: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        validate_checkpoint_name(
            Path(self.local_path).name, is_directory=self.is_directory
        )


@dataclass(frozen=True)
class FileMutationFence(Message):
    inode: Count
    ctime_ns: int
    size: Count

    @classmethod
    def capture(cls, path: Path) -> FileMutationFence:
        st = path.stat()
        return cls(st.st_ino, st.st_ctime_ns, st.st_size)

    def assert_unchanged(self, path: Path) -> None:
        if self != self.capture(path):
            raise StorageIntegrityError("checkpoint changed during transfer")


class WorkloadContract(Protocol):
    def run(self, env: WorkloadEnv) -> int: ...
