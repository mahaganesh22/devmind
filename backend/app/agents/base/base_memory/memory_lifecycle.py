
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum

from pydantic import Field

from app.agents.base.agent_context import AgentContractBase
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryPromotionDecision,
)


class MemoryLifecycleStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    PENDING_VERIFICATION = "pending_verification"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    EXPIRED = "expired"
    PROMOTING = "promoting"


class MemoryGovernanceRecord(AgentContractBase):
    """
    Durable lifecycle information for a proposed memory.

    This is governance state, not a trusted MemoryRecord.
    """

    candidate: MemoryCandidate
    status: MemoryLifecycleStatus
    decision: MemoryPromotionDecision

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    expires_at: datetime
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None
    rejection_reason: str | None = None


class MemoryGovernanceRepository(ABC):
    """
    Persistence contract for pending and reviewed candidates.

    Implementations must enforce project scoping and atomic transitions.
    """

    @abstractmethod
    async def create(
        self,
        record: MemoryGovernanceRecord,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get(
        self,
        candidate_id: str,
        project_id: str,
    ) -> MemoryGovernanceRecord | None:
        raise NotImplementedError

    @abstractmethod
    async def update(
        self,
        record: MemoryGovernanceRecord,
        expected_status: MemoryLifecycleStatus,
    ) -> None:
        """
        Update only if the stored record still has expected_status.

        Must fail if another process has already transitioned it.
        """
        raise NotImplementedError

    @abstractmethod
    async def list_expired(
        self,
        now: datetime,
        limit: int = 100,
    ) -> tuple[MemoryGovernanceRecord, ...]:
        raise NotImplementedError


class MemoryGovernanceAuthorizer(ABC):
    """
    Checks whether an actor can perform a governance action.
    """

    @abstractmethod
    async def can_review(
        self,
        actor_id: str,
        project_id: str,
    ) -> bool:
        raise NotImplementedError


class PromotionEvidenceVerifier(ABC):
    """
    Verifies that supplied evidence is authentic and comes from
    the required trusted authority.
    """

    @abstractmethod
    async def verify(
        self,
        candidate: MemoryCandidate,
        evidence,
    ) -> bool:
        raise NotImplementedError
