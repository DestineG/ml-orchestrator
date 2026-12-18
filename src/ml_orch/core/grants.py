"""Prepaid limits shared by paid attempts, independent of account balance."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ml_orch.contracts import Amount, Message, Name
from ml_orch.contracts.enums import LeaseState
from ml_orch.contracts.errors import BudgetExceededError

if TYPE_CHECKING:
    from .ledger import LeaseRecord


class GrantExceededError(BudgetExceededError):
    """The requested reservation is outside the grant."""


@dataclass(frozen=True)
class BudgetGrant(Message):
    grant_id: Name
    billing_scope: Name
    max_spend: Amount
    expires_at_s: Amount
    allowed_targets: tuple[Name, ...] = ()
    spent: Amount = 0
    allow_warm_reuse: bool = True
    allow_resume: bool = True
    max_single_job_spend: Amount | None = None
    bound_workflow_id: Name | None = None
    acknowledged_best_effort_stop: bool = False
    revoked: bool = False
    created_at_s: Amount = 0
    note: Name | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_spend <= 0 or self.expires_at_s <= 0:
            raise ValueError("grant amount and expiration must be positive")


def grant_reservation(lease: LeaseRecord) -> float:
    """Account settlement never releases a grant's open segment hold."""
    if lease.state is LeaseState.RELEASED:
        return 0.0
    return (
        lease.active_segment_cap
        if lease.active_segment_cap > 0
        else lease.initial_reservation
    )


def grant_available(
    grant: BudgetGrant,
    leases: Iterable[LeaseRecord],
    exclude_request_id: str | None = None,
) -> float:
    if grant.revoked:
        return 0.0
    return (
        grant.max_spend
        - grant.spent
        - sum(
            grant_reservation(lease)
            for lease in leases
            if lease.grant_id == grant.grant_id
            and lease.request_id != exclude_request_id
        )
    )


def check_grant_admission(
    grant: BudgetGrant | None,
    leases: Iterable[LeaseRecord],
    *,
    billing_scope: str,
    target_id: str,
    supports_native_deadline: bool,
    needed_amount: float,
    duration_s: float,
    workflow_id: str | None = None,
    requires_warm_reuse: bool = False,
    is_resume: bool = False,
    exclude_request_id: str | None = None,
    now: float | None = None,
) -> None:
    if grant is None or grant.revoked:
        raise GrantExceededError("grant: unknown or revoked grant")
    if billing_scope != grant.billing_scope:
        raise GrantExceededError("grant: wrong billing scope")
    if grant.allowed_targets and target_id not in grant.allowed_targets:
        raise GrantExceededError("grant: target outside grant")
    if grant.bound_workflow_id is not None and workflow_id != grant.bound_workflow_id:
        raise GrantExceededError("grant: wrong workflow")
    if not supports_native_deadline and not grant.acknowledged_best_effort_stop:
        raise GrantExceededError("grant: best effort stop requires acknowledgement")
    now = time.time() if now is None else now
    if not all(math.isfinite(v) and v >= 0 for v in (now, duration_s, needed_amount)):
        raise GrantExceededError("grant: invalid reservation")
    if now >= grant.expires_at_s or now + duration_s > grant.expires_at_s:
        raise GrantExceededError("grant: deadline outside grant")
    if requires_warm_reuse and not grant.allow_warm_reuse:
        raise GrantExceededError("grant: warm reuse forbidden")
    if is_resume and not grant.allow_resume:
        raise GrantExceededError("grant: resume forbidden")
    if (
        grant.max_single_job_spend is not None
        and needed_amount > grant.max_single_job_spend
    ):
        raise GrantExceededError("grant: single job limit exceeded")
    if needed_amount > grant_available(grant, leases, exclude_request_id):
        raise GrantExceededError("grant: grant balance exceeded")
