
from app.agents.base.base_memory.memory_provider import MemoryLayer
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryCandidateSource,
    MemoryPromotionDecision,
    MemoryPromotionStatus,
    PromotionEvidence,
    PromotionEvidenceType,
    SensitiveContentDetector,
)


class MemoryPromotionPolicy:
    """
    Deterministic rules for deciding whether a memory candidate
    can be promoted into trusted memory.
    """

    def __init__(
        self,
        sensitive_content_detector: SensitiveContentDetector,
    ) -> None:
        self._sensitive_detector = sensitive_content_detector

    async def evaluate(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None = None,
    ) -> MemoryPromotionDecision:

        # Fail closed: if the detector itself fails, do not promote.
        try:
            contains_sensitive_content = (
                await self._sensitive_detector
                .contains_sensitive_content(candidate.content)
            )
        except Exception:
            return self._decision(
                candidate,
                MemoryPromotionStatus.PENDING_VERIFICATION,
                "Sensitive-content screening could not be completed.",
            )

        if contains_sensitive_content:
            return self._decision(
                candidate,
                MemoryPromotionStatus.REJECTED,
                "Sensitive content must not be stored in memory.",
            )

        if candidate.layer == MemoryLayer.CONVERSATION:
            return self._evaluate_conversation(candidate)

        if candidate.layer == MemoryLayer.PROJECT:
            return self._evaluate_project(candidate, evidence)

        if candidate.layer == MemoryLayer.CODEBASE:
            return self._evaluate_codebase(candidate, evidence)

        if candidate.layer == MemoryLayer.EXECUTION:
            return self._evaluate_execution(candidate, evidence)

        return self._decision(
            candidate,
            MemoryPromotionStatus.REJECTED,
            "Unsupported memory layer.",
        )

    def _evaluate_conversation(
        self,
        candidate: MemoryCandidate,
    ) -> MemoryPromotionDecision:
        if candidate.source != MemoryCandidateSource.USER_INPUT:
            return self._decision(
                candidate,
                MemoryPromotionStatus.REJECTED,
                "Conversation memory must originate from user input.",
            )

        return self._decision(
            candidate,
            MemoryPromotionStatus.PROMOTED,
            "User-provided conversation information is eligible for storage.",
        )

    def _evaluate_project(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None,
    ) -> MemoryPromotionDecision:
        if (
            evidence is None
            or evidence.evidence_type
            != PromotionEvidenceType.HUMAN_APPROVAL
        ):
            return self._decision(
                candidate,
                MemoryPromotionStatus.PENDING_APPROVAL,
                "Project memory requires explicit human approval.",
            )

        return self._decision(
            candidate,
            MemoryPromotionStatus.PROMOTED,
            "Project memory has human approval.",
            evidence,
        )

    def _evaluate_codebase(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None,
    ) -> MemoryPromotionDecision:
        if (
            candidate.source
            != MemoryCandidateSource.REPOSITORY_INGESTION
        ):
            return self._decision(
                candidate,
                MemoryPromotionStatus.REJECTED,
                "Codebase memory must originate from repository ingestion.",
            )

        if not candidate.repository_revision:
            return self._decision(
                candidate,
                MemoryPromotionStatus.PENDING_VERIFICATION,
                "A repository revision is required.",
            )

        if (
            evidence is None
            or evidence.evidence_type
            != PromotionEvidenceType.TRUSTED_INGESTION
        ):
            return self._decision(
                candidate,
                MemoryPromotionStatus.PENDING_VERIFICATION,
                "Trusted repository-ingestion evidence is required.",
            )

        return self._decision(
            candidate,
            MemoryPromotionStatus.PROMOTED,
            "Codebase memory is tied to a trusted repository revision.",
            evidence,
        )

    def _evaluate_execution(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None,
    ) -> MemoryPromotionDecision:
        if (
            evidence is None
            or evidence.evidence_type
            != PromotionEvidenceType.AUTOMATED_VERIFICATION
        ):
            return self._decision(
                candidate,
                MemoryPromotionStatus.PENDING_VERIFICATION,
                "Execution memory requires automated verification.",
            )

        return self._decision(
            candidate,
            MemoryPromotionStatus.PROMOTED,
            "Execution memory has verification evidence.",
            evidence,
        )

    @staticmethod
    def _decision(
        candidate: MemoryCandidate,
        status: MemoryPromotionStatus,
        reason: str,
        evidence: PromotionEvidence | None = None,
    ) -> MemoryPromotionDecision:
        return MemoryPromotionDecision(
            candidate_id=candidate.candidate_id,
            status=status,
            reason=reason,
            evidence=evidence,
        )
