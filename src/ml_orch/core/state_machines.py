"""Local lifecycle edges. Remote observations may skip intermediate states."""

from typing import ClassVar

from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import LeaseState as L


class LeaseStateMachine:
    edges: ClassVar[dict[L, set[L]]] = {
        L.ALLOCATING: {L.BOOTSTRAPPING, L.ALLOCATION_UNKNOWN, L.RELEASE_PENDING},
        L.ALLOCATION_UNKNOWN: {L.BOOTSTRAPPING, L.ALLOCATING, L.RELEASE_PENDING},
        L.BOOTSTRAPPING: {L.IDLE, L.RELEASE_PENDING},
        L.IDLE: {L.OCCUPIED, L.RELEASE_PENDING},
        L.OCCUPIED: {L.RECYCLING, L.UNKNOWN, L.RELEASE_PENDING},
        L.RECYCLING: {L.IDLE, L.RELEASE_PENDING},
        L.UNKNOWN: {L.OCCUPIED, L.RECYCLING, L.RELEASE_PENDING},
        L.RELEASE_PENDING: {L.RELEASED},
        L.RELEASED: set(),
    }

    @classmethod
    def assert_transition(cls, old: L, new: L) -> None:
        if new not in cls.edges[old]:
            raise ValueError(f"illegal lease transition {old} -> {new}")

    @staticmethod
    def is_terminal(state: L) -> bool:
        return state is L.RELEASED


class AttemptStateMachine:
    edges: ClassVar[dict[A, set[A]]] = {
        A.PENDING: {A.PREPARING, A.STOPPED, A.FAILED},
        A.PREPARING: {A.STARTING, A.STOPPED, A.FAILED},
        A.STARTING: {A.RUNNING, A.DRAINING, A.FAILED, A.UNKNOWN},
        A.RUNNING: {A.DRAINING, A.UNKNOWN, A.SUCCEEDED, A.STOPPED, A.FAILED},
        A.DRAINING: {A.STOPPED, A.FAILED},
        A.UNKNOWN: {
            A.RUNNING,
            A.SUCCEEDED,
            A.STOPPED,
            A.FAILED,
            A.LOST,
            A.FROZEN_CONFLICT,
        },
        A.STOPPED: set(),
        A.SUCCEEDED: set(),
        A.FAILED: set(),
        A.LOST: set(),
        A.FROZEN_CONFLICT: set(),
    }

    @classmethod
    def assert_transition(cls, old: A, new: A) -> None:
        if new not in cls.edges[old]:
            raise ValueError(f"illegal attempt transition {old} -> {new}")

    @classmethod
    def is_terminal(cls, state: A) -> bool:
        return not cls.edges[state]
