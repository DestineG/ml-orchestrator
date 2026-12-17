from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from . import Amount, Count, Digest, ErrorSignature, ExitCode, Message, Name, Positive
from .enums import ManifestKind, ObjectPackaging, StorageVisibility, TrustLevel
from .errors import StorageIncompleteListError
from .workload import EXIT_OK, validate_stop_exit


@dataclass(frozen=True)
class ObjectRef(Message):
    backend: Name
    object_id: Name
    uri: Name
    version: Name | None
    size: Count
    sha256: Digest
    packaging: ObjectPackaging = ObjectPackaging.FILE


@dataclass(frozen=True)
class ListedObject(Message):
    backend: Name
    object_id: Name
    uri: Name
    version: Name | None
    size: Count
    sha256: Digest | None = None
    packaging: ObjectPackaging = ObjectPackaging.FILE


@dataclass(frozen=True)
class StorageCapabilities(Message):
    backend_name: Name
    visibility: StorageVisibility
    supports_cas: bool
    supports_atomic_rename: bool
    allows_duplicate_names: bool
    supports_pregenerated_id: bool
    supports_resumable_upload: bool
    server_checksum_algo: Name | None
    daily_upload_limit_gb: Amount | None


@dataclass(frozen=True)
class ListResult(Message):
    items: tuple[ListedObject, ...]
    incomplete_search: bool

    def require_complete(self) -> tuple[ListedObject, ...]:
        if self.incomplete_search:
            raise StorageIncompleteListError()
        return self.items


@dataclass(frozen=True)
class ManifestDocument(Message):
    track_id: Name
    attempt_id: Name
    generation: Positive
    lease_id: Name
    seq: Count
    manifest_kind: ManifestKind
    spec_sha256: Digest
    created_at_s: Amount
    checkpoint_ref: ObjectRef | None = None
    artifacts: tuple[ObjectRef, ...] = ()
    resume_anchor: ObjectRef | None = None
    exit_code: ExitCode | None = None
    exit_signal: Positive | None = None
    stopped_before_launch: bool = False
    stop_reason: Name | None = None
    error_signature: ErrorSignature | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        kind = self.manifest_kind
        if self.exit_code is not None and self.exit_signal is not None:
            raise ValueError("exit code and signal are mutually exclusive")
        if (kind is ManifestKind.CHECKPOINT) != (self.checkpoint_ref is not None):
            raise ValueError("only checkpoints require a checkpoint ref")
        if kind is ManifestKind.TERMINAL_FAILED:
            if self.error_signature is None or self.stopped_before_launch:
                raise ValueError(
                    "failure requires an error signature and no pre-launch stop"
                )
            return
        if self.exit_signal is not None or self.error_signature is not None:
            raise ValueError("signal and error evidence require failure")
        if kind is ManifestKind.TERMINAL_STOPPED:
            validate_stop_exit(self.stopped_before_launch, self.exit_code)
            return
        if self.stopped_before_launch or self.stop_reason is not None:
            raise ValueError("unexpected stop evidence")
        if kind is ManifestKind.CHECKPOINT:
            if (
                self.artifacts
                or self.resume_anchor is not None
                or self.exit_code is not None
            ):
                raise ValueError("unexpected terminal evidence on checkpoint")
        elif self.exit_code != EXIT_OK or not self.artifacts:
            raise ValueError(
                "success requires exit 0 and artifacts including JOB_RESULT_FILE"
            )


class StorageBackend(Protocol):
    """NODE_LOCAL requires controller visibility for reconciliation.

    Without supports_pregenerated_id, pregenerate_id and non-None object_id
    on put_file or commit_manifest must raise UnsupportedCapabilityError.
    Without supports_cas, non-None expected_version must raise UnsupportedCapabilityError.
    """

    def head(self, object_id: str) -> ObjectRef | None: ...
    def capabilities(self) -> StorageCapabilities: ...
    def pregenerate_id(self) -> str: ...
    def put_file(
        self,
        local_path: str,
        uri: str,
        *,
        object_id: str | None = None,
        packaging: ObjectPackaging = ObjectPackaging.FILE,
    ) -> ObjectRef: ...
    def get_file(self, ref: ObjectRef, local_path: str) -> None: ...
    def list(self, prefix: str) -> ListResult: ...
    def delete(self, ref: ObjectRef) -> None: ...
    def commit_manifest(
        self,
        prefix: str,
        doc: ManifestDocument,
        *,
        expected_version: str | None = None,
        object_id: str | None = None,
    ) -> ObjectRef: ...


@dataclass(frozen=True)
class StorageProxyPolicy(Message):
    """Proxy must enforce resolved paths and a component-bounded prefix on each operation."""

    backend_name: Name
    active_attempt_id: Name
    local_path_allowlist: tuple[Name, ...]
    remote_write_prefix: Name
    remote_read_prefixes: tuple[Name, ...] = ()
    allowed_read_object_ids: tuple[Name, ...] = ()
    trust_level: TrustLevel = TrustLevel.L0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.local_path_allowlist:
            raise ValueError("empty path allowlist")
        for path in self.local_path_allowlist:
            if not re.match(r"^(?:/|[A-Za-z]:[/\\])", path) or ".." in re.split(
                r"[/\\]", path
            ):
                raise ValueError("expected absolute allowlist path without traversal")


@dataclass(frozen=True)
class UploadRequest(Message):
    local_path: Name
    uri: Name
    object_id: Name | None = None
    packaging: ObjectPackaging = ObjectPackaging.FILE


@dataclass(frozen=True)
class UploadResponse(Message):
    ref: ObjectRef


@dataclass(frozen=True)
class DownloadRequest(Message):
    ref: ObjectRef
    local_path: Name


@dataclass(frozen=True)
class DownloadResponse(Message):
    local_path: Name
    sha256: Digest


@dataclass(frozen=True)
class CommitManifestRequest(Message):
    prefix: Name
    doc: ManifestDocument
    expected_version: Name | None = None
    object_id: Name | None = None


@dataclass(frozen=True)
class CommitManifestResponse(Message):
    manifest_ref: ObjectRef


class StorageProxyClient(Protocol):
    def capabilities(self) -> StorageCapabilities: ...
    def pregenerate_id(self) -> str: ...
    def upload(self, request: UploadRequest) -> UploadResponse: ...
    def download(self, request: DownloadRequest) -> DownloadResponse: ...
    def commit_manifest(
        self, request: CommitManifestRequest
    ) -> CommitManifestResponse: ...
