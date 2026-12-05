
import pytest

from app.agents.base.base_memory.memory_access_service import MemoryAccessService
from app.agents.base.base_memory.memory_provider import MemoryLayer
from app.agents.base.base_memory.memory_promotion_policy import (
    MemoryPromotionPolicy,
)
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryCandidateSource,
    MemoryPromotionStatus,
    PromotionEvidence,
    PromotionEvidenceType,
    SensitiveContentDetector,
)
from app.agents.base.base_memory.memory_write_service import (
    MemoryWriteService,
)


class FakeSensitiveContentDetector(SensitiveContentDetector):
    async def contains_sensitive_content(self, content: str) -> bool:
        return False


class FakeMemoryAccessService:
    def __init__(self, project_id = "project-001"):
        self.stored_records = []
        self._project_id = project_id

    def validate_project_scope(self, project_id: str) -> None:
        if project_id != self._project_id:
            raise PermissionError("Candidate project does not match authorized project.")

    async def store(self, record):
        self.stored_records.append(record)
        return record


def make_candidate(
    layer=MemoryLayer.CONVERSATION,
    source=MemoryCandidateSource.USER_INPUT,
):
    return MemoryCandidate(
        candidate_id="candidate-001",
        project_id="project-001",
        layer=layer,
        content="The user prefers PostgreSQL.",
        source=source,
        provenance="User-provided information",
        confidence=0.95,
    )


def make_evidence(evidence_type):
    return PromotionEvidence(
        evidence_type=evidence_type,
        evidence_ref="evidence-001",
        authority="trusted-test-authority",
    )


@pytest.fixture
def memory_access():
    return FakeMemoryAccessService()


@pytest.fixture
def write_service(memory_access):
    detector = FakeSensitiveContentDetector()
    policy = MemoryPromotionPolicy(detector)

    return MemoryWriteService(
        promotion_policy=policy,
        memory_access=memory_access,
    )


@pytest.mark.asyncio
async def test_promoted_candidate_is_persisted(
    write_service,
    memory_access,
):
    candidate = make_candidate()

    result = await write_service.write(candidate)

    assert result.decision.status == MemoryPromotionStatus.PROMOTED
    assert result.memory_record is not None
    assert len(memory_access.stored_records) == 1

    stored = memory_access.stored_records[0]
    assert stored.memory_id == candidate.candidate_id
    assert stored.project_id == candidate.project_id
    assert stored.layer == candidate.layer


@pytest.mark.asyncio
async def test_pending_candidate_is_not_persisted(
    write_service,
    memory_access,
):
    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    result = await write_service.write(candidate)

    assert result.decision.status == MemoryPromotionStatus.PENDING_APPROVAL
    assert result.memory_record is None
    assert memory_access.stored_records == []


@pytest.mark.asyncio
async def test_rejected_candidate_is_not_persisted(
    write_service,
    memory_access,
):
    candidate = make_candidate(
        layer=MemoryLayer.CONVERSATION,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    result = await write_service.write(candidate)

    assert result.decision.status == MemoryPromotionStatus.REJECTED
    assert result.memory_record is None
    assert memory_access.stored_records == []


@pytest.mark.asyncio
async def test_approved_project_candidate_is_persisted(
    write_service,
    memory_access,
):
    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )
    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    result = await write_service.write(candidate, evidence)

    assert result.decision.status == MemoryPromotionStatus.PROMOTED
    assert len(memory_access.stored_records) == 1

    stored = memory_access.stored_records[0]
    assert any(
        tag.startswith("promotion_evidence_ref:")
        for tag in stored.tags
    )


@pytest.mark.asyncio
async def test_execution_candidate_requires_verification(
    write_service,
    memory_access,
):
    candidate = make_candidate(
        layer=MemoryLayer.EXECUTION,
        source=MemoryCandidateSource.TOOL_EXECUTION,
    )

    result = await write_service.write(candidate)

    assert (
        result.decision.status
        == MemoryPromotionStatus.PENDING_VERIFICATION
    )
    assert memory_access.stored_records == []


@pytest.mark.asyncio
async def test_verified_execution_candidate_is_persisted(
    write_service,
    memory_access,
):
    candidate = make_candidate(
        layer=MemoryLayer.EXECUTION,
        source=MemoryCandidateSource.TEST_VERIFICATION,
    )
    evidence = make_evidence(
        PromotionEvidenceType.AUTOMATED_VERIFICATION
    )

    result = await write_service.write(candidate, evidence)

    assert result.decision.status == MemoryPromotionStatus.PROMOTED
    assert len(memory_access.stored_records) == 1


@pytest.mark.asyncio
async def test_storage_failure_is_not_reported_as_success(
    memory_access,
):
    class FailingMemoryAccessService:
        def __init__(self):
            self._project_id = "project-001"

        def validate_project_scope(self, project_id: str) -> None:
            if project_id != self._project_id:
                raise PermissionError("Unauthorized project")
            
        async def store(self, record):
            raise RuntimeError("Database unavailable")

    service = MemoryWriteService(
        promotion_policy=MemoryPromotionPolicy(
            FakeSensitiveContentDetector()
        ),
        memory_access=FailingMemoryAccessService(),
    )

    with pytest.raises(RuntimeError, match="Database unavailable"):
        await service.write(make_candidate())

    assert memory_access.stored_records == []
