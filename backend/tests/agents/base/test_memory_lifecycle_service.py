
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.agents.base.base_memory.memory_lifecycle import (
    MemoryGovernanceAuthorizer,
    MemoryGovernanceRecord,
    MemoryGovernanceRepository,
    MemoryLifecycleStatus,
    PromotionEvidenceVerifier,
)
from app.agents.base.base_memory.memory_promotion_policy import (
    MemoryPromotionPolicy,
)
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
from app.agents.base.base_memory.memory_write_service import (
    MemoryWriteResult,
)
from app.agents.base.base_memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)


# ---------------------------------------------------------
# Fake dependencies
# ---------------------------------------------------------


class FakeSensitiveContentDetector(SensitiveContentDetector):
    async def contains_sensitive_content(self, content: str) -> bool:
        return False


class FakeGovernanceRepository(MemoryGovernanceRepository):
    """
    In-memory repository that enforces expected-status transitions.

    The lock simulates an atomic compare-and-set operation.
    """

    def __init__(self):
        self.records: dict[str, MemoryGovernanceRecord] = {}
        self._lock = asyncio.Lock()

    async def create(self, record: MemoryGovernanceRecord) -> None:
        async with self._lock:
            candidate_id = record.candidate.candidate_id

            if candidate_id in self.records:
                raise ValueError("Candidate already exists.")

            self.records[candidate_id] = record

    async def get(
        self,
        candidate_id: str,
        project_id: str,
    ) -> MemoryGovernanceRecord | None:
        async with self._lock:
            record = self.records.get(candidate_id)

            if record is None:
                return None

            if record.candidate.project_id != project_id:
                return None

            return record

    async def update(
        self,
        record: MemoryGovernanceRecord,
        expected_status: MemoryLifecycleStatus,
    ) -> None:
        async with self._lock:
            candidate_id = record.candidate.candidate_id
            existing = self.records.get(candidate_id)

            if existing is None:
                raise LookupError("Candidate not found.")

            if existing.candidate.project_id != record.candidate.project_id:
                raise PermissionError("Project mismatch.")

            if existing.status != expected_status:
                raise ValueError(
                    "Candidate status changed; transition rejected."
                )

            self.records[candidate_id] = record

    async def list_expired(
        self,
        now: datetime,
        limit: int = 100,
    ) -> tuple[MemoryGovernanceRecord, ...]:
        async with self._lock:
            expired = [
                record
                for record in self.records.values()
                if record.expires_at <= now
                and record.status in {
                    MemoryLifecycleStatus.PENDING_APPROVAL,
                    MemoryLifecycleStatus.PENDING_VERIFICATION,
                }
            ]

            return tuple(expired[:limit])


class FakeAuthorizer(MemoryGovernanceAuthorizer):
    def __init__(self, allowed: bool = True):
        self.allowed = allowed

    async def can_review(
        self,
        actor_id: str,
        project_id: str,
    ) -> bool:
        return self.allowed


class FakeEvidenceVerifier(PromotionEvidenceVerifier):
    def __init__(self, valid: bool = True):
        self.valid = valid

    async def verify(self, candidate, evidence) -> bool:
        return self.valid


class FakeMemoryWriteService:
    """
    Fake write service that records successful persistence attempts.
    """

    def __init__(self):
        self.written_candidates = []

    async def write(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None = None,
    ) -> MemoryWriteResult:

        self.written_candidates.append(candidate)

        decision = MemoryPromotionDecision(
            candidate_id=candidate.candidate_id,
            status=MemoryPromotionStatus.PROMOTED,
            reason="Test memory persisted.",
            evidence=evidence,
        )

        return MemoryWriteResult(
            decision=decision,
            memory_record=None,
        )


class TwoReviewerAuthorizer(MemoryGovernanceAuthorizer):
    """
    Holds both reviewers until they have reached authorization.

    This helps reproduce two concurrent attempts to claim one candidate.
    """

    def __init__(self):
        self.count = 0
        self.both_ready = asyncio.Event()
        self.lock = asyncio.Lock()

    async def can_review(self, actor_id: str, project_id: str) -> bool:
        async with self.lock:
            self.count += 1

            if self.count == 2:
                self.both_ready.set()

        await self.both_ready.wait()
        return True


# ---------------------------------------------------------
# Test helpers
# ---------------------------------------------------------


def make_candidate(
    layer: MemoryLayer = MemoryLayer.CONVERSATION,
    source: MemoryCandidateSource = MemoryCandidateSource.USER_INPUT,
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


def make_service(
    repository=None,
    authorizer=None,
    evidence_verifier=None,
    write_service=None,
    pending_ttl=timedelta(days=7),
):
    repository = repository or FakeGovernanceRepository()
    authorizer = authorizer or FakeAuthorizer()
    evidence_verifier = evidence_verifier or FakeEvidenceVerifier()
    write_service = write_service or FakeMemoryWriteService()

    promotion_policy = MemoryPromotionPolicy(
        FakeSensitiveContentDetector()
    )

    service = MemoryLifecycleService(
        promotion_policy=promotion_policy,
        write_service=write_service,
        repository=repository,
        authorizer=authorizer,
        evidence_verifier=evidence_verifier,
        pending_ttl=pending_ttl,
    )

    return service, repository, write_service


# ---------------------------------------------------------
# Submission tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_project_candidate_is_saved_as_pending_approval():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    result = await service.submit(candidate)

    assert isinstance(result, MemoryGovernanceRecord)
    assert result.status == MemoryLifecycleStatus.PENDING_APPROVAL

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored is not None
    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL


@pytest.mark.asyncio
async def test_execution_candidate_is_saved_as_pending_verification():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.EXECUTION,
        source=MemoryCandidateSource.TOOL_EXECUTION,
    )

    result = await service.submit(candidate)

    assert isinstance(result, MemoryGovernanceRecord)
    assert result.status == MemoryLifecycleStatus.PENDING_VERIFICATION

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored is not None
    assert stored.status == MemoryLifecycleStatus.PENDING_VERIFICATION


@pytest.mark.asyncio
async def test_rejected_candidate_is_not_saved():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.CONVERSATION,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    result = await service.submit(candidate)

    assert isinstance(result, MemoryWriteResult)
    assert result.decision.status == MemoryPromotionStatus.REJECTED

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored is None


@pytest.mark.asyncio
async def test_eligible_conversation_candidate_is_written_immediately():
    service, repository, write_service = make_service()

    candidate = make_candidate()

    result = await service.submit(candidate)

    assert isinstance(result, MemoryWriteResult)
    assert result.decision.status == MemoryPromotionStatus.PROMOTED
    assert len(write_service.written_candidates) == 1

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored is None


# ---------------------------------------------------------
# Approval tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_authorized_reviewer_can_approve_candidate():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    result = await service.approve(
        candidate_id=candidate.candidate_id,
        project_id=candidate.project_id,
        actor_id="reviewer-001",
        evidence=evidence,
    )

    assert result.decision.status == MemoryPromotionStatus.PROMOTED
    assert len(write_service.written_candidates) == 1

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored is not None
    assert stored.status == MemoryLifecycleStatus.PROMOTED
    assert stored.reviewed_by == "reviewer-001"
    assert stored.reviewed_at is not None


@pytest.mark.asyncio
async def test_unauthorized_reviewer_cannot_approve():
    service, repository, write_service = make_service(
        authorizer=FakeAuthorizer(allowed=False),
    )

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    with pytest.raises(PermissionError):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="unauthorized-user",
            evidence=evidence,
        )

    assert write_service.written_candidates == []

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL


@pytest.mark.asyncio
async def test_invalid_evidence_cannot_approve_candidate():
    service, repository, write_service = make_service(
        evidence_verifier=FakeEvidenceVerifier(valid=False),
    )

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    with pytest.raises(PermissionError):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="reviewer-001",
            evidence=evidence,
        )

    assert write_service.written_candidates == []

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL


@pytest.mark.asyncio
async def test_approval_with_wrong_evidence_type_is_rejected():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.AUTOMATED_VERIFICATION
    )

    with pytest.raises(PermissionError):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="reviewer-001",
            evidence=evidence,
        )

    assert write_service.written_candidates == []

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL


# ---------------------------------------------------------
# Rejection tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_authorized_reviewer_can_reject_candidate():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    result = await service.reject(
        candidate_id=candidate.candidate_id,
        project_id=candidate.project_id,
        actor_id="reviewer-001",
        reason="This architecture decision is not appropriate.",
    )

    assert result.status == MemoryLifecycleStatus.REJECTED
    assert result.reviewed_by == "reviewer-001"
    assert result.rejection_reason is not None

    assert write_service.written_candidates == []


@pytest.mark.asyncio
async def test_rejection_requires_non_empty_reason():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    with pytest.raises(ValueError, match="rejection reason"):
        await service.reject(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="reviewer-001",
            reason="   ",
        )


@pytest.mark.asyncio
async def test_unauthorized_reviewer_cannot_reject_candidate():
    service, repository, write_service = make_service(
        authorizer=FakeAuthorizer(allowed=False),
    )

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    with pytest.raises(PermissionError):
        await service.reject(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="unauthorized-user",
            reason="Rejected",
        )

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL
    assert write_service.written_candidates == []


# ---------------------------------------------------------
# Expiration tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_expired_pending_candidate_is_marked_expired():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    expired_record = stored.model_copy(
        update={
            "expires_at": datetime.now(timezone.utc) - timedelta(minutes=1)
        }
    )

    await repository.update(
        expired_record,
        expected_status=stored.status,
    )

    expired_count = await service.expire_pending()

    assert expired_count == 1

    updated = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert updated.status == MemoryLifecycleStatus.EXPIRED


@pytest.mark.asyncio
async def test_non_expired_candidate_is_not_expired():
    service, repository, _ = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    expired_count = await service.expire_pending()

    assert expired_count == 0

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PENDING_APPROVAL


@pytest.mark.asyncio
async def test_expired_candidate_cannot_be_approved():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    expired_record = stored.model_copy(
        update={
            "expires_at": datetime.now(timezone.utc) - timedelta(minutes=1)
        }
    )

    await repository.update(
        expired_record,
        expected_status=stored.status,
    )

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    with pytest.raises(ValueError, match="expired"):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="reviewer-001",
            evidence=evidence,
        )

    assert write_service.written_candidates == []


# ---------------------------------------------------------
# Invalid transition tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_already_promoted_candidate_cannot_be_approved_again():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    await service.approve(
        candidate_id=candidate.candidate_id,
        project_id=candidate.project_id,
        actor_id="reviewer-001",
        evidence=evidence,
    )

    with pytest.raises(ValueError, match="cannot be reviewed"):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id=candidate.project_id,
            actor_id="reviewer-002",
            evidence=evidence,
        )

    assert len(write_service.written_candidates) == 1


@pytest.mark.asyncio
async def test_candidate_from_another_project_is_not_accessible():
    service, repository, write_service = make_service()

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    with pytest.raises(LookupError, match="not found"):
        await service.approve(
            candidate_id=candidate.candidate_id,
            project_id="another-project",
            actor_id="reviewer-001",
            evidence=evidence,
        )

    assert write_service.written_candidates == []


# ---------------------------------------------------------
# Concurrent approval test
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_only_one_concurrent_reviewer_can_claim_candidate():
    authorizer = TwoReviewerAuthorizer()

    service, repository, write_service = make_service(
        authorizer=authorizer,
    )

    candidate = make_candidate(
        layer=MemoryLayer.PROJECT,
        source=MemoryCandidateSource.AGENT_OUTPUT,
    )

    await service.submit(candidate)

    evidence = make_evidence(
        PromotionEvidenceType.HUMAN_APPROVAL
    )

    async def attempt_approval(actor_id: str):
        try:
            await service.approve(
                candidate_id=candidate.candidate_id,
                project_id=candidate.project_id,
                actor_id=actor_id,
                evidence=evidence,
            )
            return "success"
        except ValueError:
            return "conflict"

    results = await asyncio.gather(
        attempt_approval("reviewer-001"),
        attempt_approval("reviewer-002"),
    )

    assert results.count("success") == 1
    assert results.count("conflict") == 1
    assert len(write_service.written_candidates) == 1

    stored = await repository.get(
        candidate.candidate_id,
        candidate.project_id,
    )

    assert stored.status == MemoryLifecycleStatus.PROMOTED
