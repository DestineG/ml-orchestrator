from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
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
