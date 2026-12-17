from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from . import Message


class ErrorCode(str, Enum):
    STORAGE_AUTH_EXPIRED = "STORAGE_AUTH_EXPIRED"
    ATTEMPT_NOT_FOUND = "ATTEMPT_NOT_FOUND"
    UNSUPPORTED_CAPABILITY = "UNSUPPORTED_CAPABILITY"
    GENERATION_CONFLICT = "GENERATION_CONFLICT"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    POLICY_FROZEN = "POLICY_FROZEN"
    POLICY_REV_CONFLICT = "POLICY_REV_CONFLICT"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    ALLOCATION_AMBIGUOUS = "ALLOCATION_AMBIGUOUS"
    STORAGE_CONFLICT = "STORAGE_CONFLICT"
    STORAGE_INTEGRITY = "STORAGE_INTEGRITY"
    STORAGE_INCOMPLETE_LIST = "STORAGE_INCOMPLETE_LIST"
    STORAGE_RATE_LIMIT = "STORAGE_RATE_LIMIT"
    PATH_SECURITY = "PATH_SECURITY"
    PROTOCOL_VERSION_MISMATCH = "PROTOCOL_VERSION_MISMATCH"
    HARDWARE_INCOMPATIBLE = "HARDWARE_INCOMPATIBLE"
    TARGET_UNAVAILABLE = "TARGET_UNAVAILABLE"


class MlOrchError(Exception):
    code: ErrorCode
    http_status: int | None = None
    retryable: bool = False

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code.value)

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "message": str(self),
            "http_status": self.http_status,
            "retryable": self.retryable,
        }


class UnsupportedCapabilityError(MlOrchError):
    code = ErrorCode.UNSUPPORTED_CAPABILITY
    http_status = 501


class GenerationConflictError(MlOrchError):
    code = ErrorCode.GENERATION_CONFLICT
    http_status = 409


class IdempotencyConflictError(MlOrchError):
    code = ErrorCode.IDEMPOTENCY_CONFLICT
    http_status = 409


class PolicyFrozenError(MlOrchError):
    code = ErrorCode.POLICY_FROZEN
    http_status = 409


class PolicyRevConflictError(MlOrchError):
    code = ErrorCode.POLICY_REV_CONFLICT
    http_status = 409


class BudgetExceededError(MlOrchError):
    code = ErrorCode.BUDGET_EXCEEDED
    http_status = 403


class AllocationAmbiguousError(MlOrchError):
    code = ErrorCode.ALLOCATION_AMBIGUOUS
    http_status = None


class StorageConflictError(MlOrchError):
    code = ErrorCode.STORAGE_CONFLICT
    http_status = 409


class StorageIntegrityError(MlOrchError):
    code = ErrorCode.STORAGE_INTEGRITY
    http_status = 422
    retryable = True


class StorageIncompleteListError(MlOrchError):
    code = ErrorCode.STORAGE_INCOMPLETE_LIST
    http_status = 503
    retryable = True


class StorageRateLimitError(MlOrchError):
    code = ErrorCode.STORAGE_RATE_LIMIT
    http_status = 429
    retryable = True


class PathSecurityError(MlOrchError):
    code = ErrorCode.PATH_SECURITY
    http_status = 403


class ProtocolVersionMismatchError(MlOrchError):
    code = ErrorCode.PROTOCOL_VERSION_MISMATCH
    http_status = 426


class HardwareIncompatibleError(MlOrchError):
    code = ErrorCode.HARDWARE_INCOMPATIBLE
    http_status = 422


class StorageAuthExpiredError(MlOrchError):
    code = ErrorCode.STORAGE_AUTH_EXPIRED
    http_status = 401


class AttemptNotFoundError(MlOrchError):
    code = ErrorCode.ATTEMPT_NOT_FOUND
    http_status = 404


class TargetUnavailableError(MlOrchError):
    code = ErrorCode.TARGET_UNAVAILABLE
    http_status = 503
    retryable = True


_ERROR_TYPES = {cls.code: cls for cls in MlOrchError.__subclasses__()}


@dataclass(frozen=True)
class ErrorResponse(Message):
    max_bytes = 65536
    code: ErrorCode
    message: str
    http_status: int | None = None
    retryable: bool = False

    @classmethod
    def from_error(cls, err: MlOrchError) -> ErrorResponse:
        return cls(err.code, str(err), err.http_status, err.retryable)

    def to_error(self) -> MlOrchError:
        return _ERROR_TYPES[self.code](self.message)


def error_from_dict(data: Mapping[str, object]) -> MlOrchError:
    return ErrorResponse.from_dict(data).to_error()
