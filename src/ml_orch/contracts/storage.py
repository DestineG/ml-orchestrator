from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from . import Amount, Count, Digest, Message, Name, Positive
from .enums import ManifestKind, StorageVisibility, TrustLevel
from .errors import StorageIncompleteListError
from .workload import EXIT_GRACEFUL_STOP, EXIT_OK


@dataclass(frozen=True)
class ObjectRef(Message):
    backend: Name
    object_id: Name
    uri: Name
    version: Name | None
    size: Count
    sha256: Digest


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
    items: tuple[ObjectRef, ...]
    incomplete_search: bool

    def require_complete(self) -> tuple[ObjectRef, ...]:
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
    exit_code: int | None = None
    error_signature: Name | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.manifest_kind is ManifestKind.CHECKPOINT:
            if self.checkpoint_ref is None or self.exit_code is not None:
                raise ValueError("checkpoint requires a ref and no exit code")
        elif self.manifest_kind is ManifestKind.TERMINAL_SUCCEEDED:
            if self.exit_code != EXIT_OK or not self.artifacts:
                raise ValueError("success requires exit 0 and result artifacts")
        elif self.manifest_kind is ManifestKind.TERMINAL_STOPPED:
            if self.exit_code != EXIT_GRACEFUL_STOP or self.resume_anchor is None:
                raise ValueError("stop requires exit 75 and a resume anchor")
        elif not self.error_signature:
            raise ValueError("failure requires an error signature")


class StorageBackend(Protocol):
    def capabilities(self) -> StorageCapabilities: ...
    def pregenerate_id(self) -> str: ...
    def put_file(
        self, local_path: str, uri: str, *, object_id: str | None = None
    ) -> ObjectRef: ...
    def get_file(self, ref: ObjectRef, local_path: str) -> None: ...
    def list(self, prefix: str) -> ListResult: ...
    def delete(self, ref: ObjectRef) -> None: ...
    def commit_manifest(
        self, prefix: str, doc: ManifestDocument, *, expected_version: str | None = None
    ) -> ObjectRef: ...


@dataclass(frozen=True)
class StorageProxyPolicy(Message):
    """Proxy must enforce resolved paths and a component-bounded prefix on each operation."""

    local_path_allowlist: tuple[Name, ...]
    remote_prefix: Name
    trust_level: TrustLevel = TrustLevel.L0


@dataclass(frozen=True)
class UploadRequest(Message):
    local_path: Name
    uri: Name
    object_id: Name | None = None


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


@dataclass(frozen=True)
class CommitManifestResponse(Message):
    manifest_ref: ObjectRef


class StorageProxyClient(Protocol):
    def upload(self, request: UploadRequest) -> UploadResponse: ...
    def download(self, request: DownloadRequest) -> DownloadResponse: ...
    def commit_manifest(
        self, request: CommitManifestRequest
    ) -> CommitManifestResponse: ...
