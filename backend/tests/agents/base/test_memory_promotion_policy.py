
import pytest

from app.agents.base.base_memory.memory_provider import MemoryLayer
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryCandidateSource,
    MemoryPromotionStatus,
    PromotionEvidence,
    PromotionEvidenceType,
    SensitiveContentDetector,
)
from app.agents.base.base_memory.memory_promotion_policy import (
    MemoryPromotionPolicy,
)


class FakeSensitiveContentDetector(SensitiveContentDetector):
    def __init__(
        self,
        contains_sensitive: bool = False,
        should_fail: bool = False,
    ) -> None:
        self.contains_sensitive = contains_sensitive
        self.should_fail = should_fail

    async def contains_sensitive_content(self, content: str) -> bool:
        if self.should_fail:
            raise RuntimeError("Detector unavailable")

        return self.contains_sensitive


def make_candidate(
    layer: MemoryLayer,
    source: MemoryCandidateSource,
    **overrides,
) -> MemoryCandidate:
    values = {
        "candidate_id": "candidate-001",
        "project_id": "project-001",
        "layer": layer,
        "content": "The application uses PostgreSQL.",
        "source": source,
        "provenance": "Test provenance",
        "confidence": 0.95,
    }
    values.update(overrides)
    return MemoryCandidate(**values)


def make_evidence(
    evidence_type: PromotionEvidenceType,
) -> PromotionEvidence:
    return PromotionEvidence(
        evidence_type=evidence_type,
        evidence_ref="evidence-001",
        authority="trusted-test-authority",
    )


@pytest.mark.asyncio
async def test_user_conversation_memory_can_be_promoted():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.CONVERSATION,
        MemoryCandidateSource.USER_INPUT,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.PROMOTED


@pytest.mark.asyncio
async def test_agent_output_cannot_be_promoted_as_conversation_memory():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.CONVERSATION,
        MemoryCandidateSource.AGENT_OUTPUT,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.REJECTED


@pytest.mark.asyncio
async def test_project_memory_requires_human_approval():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.PROJECT,
        MemoryCandidateSource.AGENT_OUTPUT,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.PENDING_APPROVAL


@pytest.mark.asyncio
async def test_approved_project_memory_can_be_promoted():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.PROJECT,
        MemoryCandidateSource.AGENT_OUTPUT,
    )
    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    decision = await policy.evaluate(candidate, evidence)

    assert decision.status == MemoryPromotionStatus.PROMOTED


@pytest.mark.asyncio
async def test_codebase_memory_requires_repository_revision():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.CODEBASE,
        MemoryCandidateSource.REPOSITORY_INGESTION,
    )
    evidence = make_evidence(
        PromotionEvidenceType.TRUSTED_INGESTION
    )

    decision = await policy.evaluate(candidate, evidence)

    assert decision.status == MemoryPromotionStatus.PENDING_VERIFICATION


@pytest.mark.asyncio
async def test_verified_codebase_memory_can_be_promoted():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.CODEBASE,
        MemoryCandidateSource.REPOSITORY_INGESTION,
        repository_revision="abc123",
    )
    evidence = make_evidence(
        PromotionEvidenceType.TRUSTED_INGESTION
    )

    decision = await policy.evaluate(candidate, evidence)

    assert decision.status == MemoryPromotionStatus.PROMOTED


@pytest.mark.asyncio
async def test_execution_memory_requires_verification():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.EXECUTION,
        MemoryCandidateSource.TOOL_EXECUTION,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.PENDING_VERIFICATION


@pytest.mark.asyncio
async def test_verified_execution_memory_can_be_promoted():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )
    candidate = make_candidate(
        MemoryLayer.EXECUTION,
        MemoryCandidateSource.TEST_VERIFICATION,
    )
    evidence = make_evidence(
        PromotionEvidenceType.AUTOMATED_VERIFICATION
    )

    decision = await policy.evaluate(candidate, evidence)

    assert decision.status == MemoryPromotionStatus.PROMOTED


@pytest.mark.asyncio
async def test_sensitive_content_is_rejected():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector(contains_sensitive=True)
    )
    candidate = make_candidate(
        MemoryLayer.CONVERSATION,
        MemoryCandidateSource.USER_INPUT,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.REJECTED


@pytest.mark.asyncio
async def test_detector_failure_does_not_promote_memory():
    policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector(should_fail=True)
    )
    candidate = make_candidate(
        MemoryLayer.CONVERSATION,
        MemoryCandidateSource.USER_INPUT,
    )

    decision = await policy.evaluate(candidate)

    assert decision.status == MemoryPromotionStatus.PENDING_VERIFICATION
