
from app.agents.base.agent_context import AgentContractBase
from app.agents.base.base_memory.memory_access_service import MemoryAccessService
from app.agents.base.base_memory.memory_provider import MemoryRecord
from app.agents.base.base_memory.memory_promotion_policy import (
    MemoryPromotionPolicy,
)
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryPromotionDecision,
    MemoryPromotionStatus,
    PromotionEvidence,
)


class MemoryWriteResult(AgentContractBase):
    """
    Result of attempting to write a memory candidate.

    A record is present only when persistence succeeds.
    """

    decision: MemoryPromotionDecision
    memory_record: MemoryRecord | None = None


class MemoryWriteService:
    """
    Controlled write path for agent-generated memory.

    Promotion policy determines whether a candidate is eligible.
    MemoryAccessService enforces the caller's write permissions.
    """

    def __init__(
        self,
        promotion_policy: MemoryPromotionPolicy,
        memory_access: MemoryAccessService,
    ) -> None:
        self._promotion_policy = promotion_policy
        self._memory_access = memory_access

    async def write(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None = None,
    ) -> MemoryWriteResult:

        decision = await self._promotion_policy.evaluate(
            candidate=candidate,
            evidence=evidence,
        )

        # Pending and rejected candidates must never reach persistence.
        if decision.status != MemoryPromotionStatus.PROMOTED:
            return MemoryWriteResult(
                decision=decision,
                memory_record=None,
            )

        # Keep the candidate's project scope consistent with the
        # MemoryAccessService's authorized project.
        self._memory_access.validate_project_scope(
            candidate.project_id
        )

        # Preserve promotion evidence in the record's metadata.
        tags = list(candidate.tags)

        if decision.evidence is not None:
            tags.extend([
                f"promotion_evidence_type:{decision.evidence.evidence_type.value}",
                f"promotion_evidence_ref:{decision.evidence.evidence_ref}",
            ])

        record = MemoryRecord(
            memory_id=candidate.candidate_id,
            project_id=candidate.project_id,
            layer=candidate.layer,
            content=candidate.content,
            provenance=candidate.provenance,
            source_refs=candidate.source_refs,
            verified=True,
            confidence=candidate.confidence,
            repository_revision=candidate.repository_revision,
            tags=tuple(tags),
        )

        # This performs the namespace and write-permission checks.
        await self._memory_access.store(record)

        return MemoryWriteResult(
            decision=decision,
            memory_record=record,
        )
