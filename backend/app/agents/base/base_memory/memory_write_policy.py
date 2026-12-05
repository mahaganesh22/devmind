
from abc import ABC, abstractmethod
from enum import Enum

from pydantic import Field

from app.agents.base.agent_context import (
    AgentContractBase,
    ContextReference,
)
from app.agents.base.base_memory.memory_provider import MemoryLayer


class MemoryCandidateSource(str, Enum):
    USER_INPUT = "user_input"
    AGENT_OUTPUT = "agent_output"
    REPOSITORY_INGESTION = "repository_ingestion"
    TOOL_EXECUTION = "tool_execution"
    TEST_VERIFICATION = "test_verification"


class PromotionEvidenceType(str, Enum):
    HUMAN_APPROVAL = "human_approval"
    AUTOMATED_VERIFICATION = "automated_verification"
    TRUSTED_INGESTION = "trusted_ingestion"


class MemoryPromotionStatus(str, Enum):
    PROMOTED = "promoted"
    PENDING_APPROVAL = "pending_approval"
    PENDING_VERIFICATION = "pending_verification"
    REJECTED = "rejected"


class MemoryCandidate(AgentContractBase):
    """
    A proposed memory. It is not trusted or persisted yet.
    """

    candidate_id: str
    project_id: str
    layer: MemoryLayer
    content: str = Field(min_length=1)
    source: MemoryCandidateSource
    provenance: str = Field(min_length=1)

    source_refs: tuple[ContextReference, ...] = ()
    repository_revision: str | None = None
    tags: tuple[str, ...] = ()

    confidence: float = Field(ge=0.0, le=1.0)


class PromotionEvidence(AgentContractBase):
    """
    Evidence supplied by a trusted verification or approval workflow.

    Agents should not construct this object themselves.
    """

    evidence_type: PromotionEvidenceType
    evidence_ref: str = Field(min_length=1)
    authority: str = Field(min_length=1)


class MemoryPromotionDecision(AgentContractBase):
    candidate_id: str
    status: MemoryPromotionStatus
    reason: str
    evidence: PromotionEvidence | None = None


class SensitiveContentDetector(ABC):
    """
    Checks whether proposed memory contains sensitive information.

    Production implementations should use an appropriate secret and
    sensitive-data detection system.
    """

    @abstractmethod
    async def contains_sensitive_content(self, content: str) -> bool:
        raise NotImplementedError
