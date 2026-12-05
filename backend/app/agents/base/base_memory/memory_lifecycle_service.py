
from datetime import datetime, timedelta, timezone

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
from app.agents.base.base_memory.memory_write_policy import (
    MemoryCandidate,
    MemoryPromotionDecision,
    MemoryPromotionStatus,
    PromotionEvidence,
    PromotionEvidenceType,
)
from app.agents.base.base_memory.memory_write_service import (
    MemoryWriteService,
    MemoryWriteResult,
)


class MemoryLifecycleService:
    def __init__(
        self,
        promotion_policy: MemoryPromotionPolicy,
        write_service: MemoryWriteService,
        repository: MemoryGovernanceRepository,
        authorizer: MemoryGovernanceAuthorizer,
        evidence_verifier: PromotionEvidenceVerifier,
        pending_ttl: timedelta = timedelta(days=7),
    ) -> None:
        if pending_ttl.total_seconds() <= 0:
            raise ValueError("pending_ttl must be positive")

        self._promotion_policy = promotion_policy
        self._write_service = write_service
        self._repository = repository
        self._authorizer = authorizer
        self._evidence_verifier = evidence_verifier
        self._pending_ttl = pending_ttl

    async def submit(
        self,
        candidate: MemoryCandidate,
        evidence: PromotionEvidence | None = None,
    ) -> MemoryWriteResult | MemoryGovernanceRecord:

        decision = await self._promotion_policy.evaluate(
            candidate,
            evidence,
        )

        if decision.status == MemoryPromotionStatus.REJECTED:
            return MemoryWriteResult(
                decision=decision,
                memory_record=None,
            )

        if decision.status == MemoryPromotionStatus.PROMOTED:
            if evidence is not None:
                valid = await self._evidence_verifier.verify(
                    candidate,
                    evidence,
                )
                if not valid:
                    rejected = self._rejected_decision(
                        candidate,
                        "Promotion evidence could not be authenticated.",
                    )
                    return MemoryWriteResult(
                        decision=rejected,
                        memory_record=None,
                    )

            return await self._write_service.write(
                candidate,
                evidence,
            )

        lifecycle_status = (
            MemoryLifecycleStatus.PENDING_APPROVAL
            if decision.status == MemoryPromotionStatus.PENDING_APPROVAL
            else MemoryLifecycleStatus.PENDING_VERIFICATION
        )

        now = datetime.now(timezone.utc)

        record = MemoryGovernanceRecord(
            candidate=candidate,
            status=lifecycle_status,
            decision=decision,
            created_at=now,
            expires_at=now + self._pending_ttl,
        )

        await self._repository.create(record)
        return record

    
    async def approve(
        self,
        candidate_id: str,
        project_id: str,
        actor_id: str,
        evidence: PromotionEvidence,
    ) -> MemoryWriteResult:

        record = await self._get_pending(
            candidate_id,
            project_id,
        )

        await self._authorize(actor_id, project_id)

        # This endpoint is exclusively for human approval.
        if evidence.evidence_type != PromotionEvidenceType.HUMAN_APPROVAL:
            raise PermissionError(
                "Human approval endpoint requires HUMAN_APPROVAL evidence."
            )

        valid = await self._evidence_verifier.verify(
            record.candidate,
            evidence,
        )

        if not valid:
            raise PermissionError(
                "Promotion evidence could not be authenticated."
            )

        # Claim the candidate before attempting promotion.
        claimed = record.model_copy(
            update={
                "status": MemoryLifecycleStatus.PROMOTING,
                "reviewed_at": datetime.now(timezone.utc),
                "reviewed_by": actor_id,
            }
        )

        await self._repository.update(
            claimed,
            expected_status=record.status,
        )

        try:
            result = await self._write_service.write(
                record.candidate,
                evidence,
            )

            if result.decision.status != MemoryPromotionStatus.PROMOTED:
                raise RuntimeError(
                    "Approved candidate could not be promoted."
                )

            promoted = claimed.model_copy(
                update={
                    "status": MemoryLifecycleStatus.PROMOTED,
                    "decision": result.decision,
                }
            )

            await self._repository.update(
                promoted,
                expected_status=MemoryLifecycleStatus.PROMOTING,
            )

            return result

        except Exception:
            restored = claimed.model_copy(
                update={
                    "status": record.status,
                }
            )

            await self._repository.update(
                restored,
                expected_status=MemoryLifecycleStatus.PROMOTING,
            )

            raise


    async def reject(
        self,
        candidate_id: str,
        project_id: str,
        actor_id: str,
        reason: str,
    ) -> MemoryGovernanceRecord:

        if not reason.strip():
            raise ValueError("A rejection reason is required.")

        record = await self._get_pending(
            candidate_id,
            project_id,
        )

        await self._authorize(actor_id, project_id)

        decision = MemoryPromotionDecision(
            candidate_id=candidate_id,
            status=MemoryPromotionStatus.REJECTED,
            reason=reason,
        )

        updated = record.model_copy(
            update={
                "status": MemoryLifecycleStatus.REJECTED,
                "decision": decision,
                "reviewed_at": datetime.now(timezone.utc),
                "reviewed_by": actor_id,
                "rejection_reason": reason,
            }
        )

        await self._repository.update(
            updated,
            expected_status=record.status,
        )

        return updated

    async def expire_pending(
        self,
        limit: int = 100,
    ) -> int:
        now = datetime.now(timezone.utc)

        records = await self._repository.list_expired(
            now=now,
            limit=limit,
        )

        expired_count = 0

        for record in records:
            if record.status not in {
                MemoryLifecycleStatus.PENDING_APPROVAL,
                MemoryLifecycleStatus.PENDING_VERIFICATION,
            }:
                continue

            decision = MemoryPromotionDecision(
                candidate_id=record.candidate.candidate_id,
                status=MemoryPromotionStatus.REJECTED,
                reason="Memory candidate expired before promotion.",
            )

            updated = record.model_copy(
                update={
                    "status": MemoryLifecycleStatus.EXPIRED,
                    "decision": decision,
                }
            )

            await self._repository.update(
                updated,
                expected_status=record.status,
            )
            expired_count += 1

        return expired_count

    async def _get_pending(
        self,
        candidate_id: str,
        project_id: str,
    ) -> MemoryGovernanceRecord:

        record = await self._repository.get(
            candidate_id,
            project_id,
        )

        if record is None:
            raise LookupError("Memory candidate not found.")

        if record.status not in {
            MemoryLifecycleStatus.PENDING_APPROVAL,
            MemoryLifecycleStatus.PENDING_VERIFICATION,
        }:
            raise ValueError(
                f"Candidate cannot be reviewed from status {record.status}."
            )

        if record.expires_at <= datetime.now(timezone.utc):
            raise ValueError("Memory candidate has expired.")

        return record

    async def _authorize(
        self,
        actor_id: str,
        project_id: str,
    ) -> None:
        allowed = await self._authorizer.can_review(
            actor_id,
            project_id,
        )

        if not allowed:
            raise PermissionError(
                "Actor is not authorized to review project memories."
            )

    @staticmethod
    def _rejected_decision(
        candidate: MemoryCandidate,
        reason: str,
    ) -> MemoryPromotionDecision:
        return MemoryPromotionDecision(
            candidate_id=candidate.candidate_id,
            status=MemoryPromotionStatus.REJECTED,
            reason=reason,
        )
