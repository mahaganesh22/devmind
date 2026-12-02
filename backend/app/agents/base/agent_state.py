
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.base.agent_context import (
    AgentContractBase,
    ContextReference,
)


class AgentExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"
    AWAITING_APPROVAL = "awaiting_approval"
    FAILED = "failed"
    REJECTED = "rejected"


class AgentState(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    run_id: str = Field(min_length=1)

    status: AgentExecutionStatus = (
        AgentExecutionStatus.PENDING
    )

    current_stage: str | None = None

    attempt: int = Field(default=0, ge=0)

    intermediate_artifact_refs: tuple[
        ContextReference, ...
    ] = Field(default_factory=tuple)

    last_error: str | None = None

    started_at: datetime | None = None

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    completed_at: datetime | None = None

    @model_validator(mode="after")
    def validate_state(self):
        if self.started_at is not None:
            if (
                self.started_at.tzinfo is None
                or self.started_at.utcoffset() is None
            ):
                raise ValueError(
                    "started_at must be timezone-aware."
                )

        if (
            self.updated_at.tzinfo is None
            or self.updated_at.utcoffset() is None
        ):
            raise ValueError(
                "updated_at must be timezone-aware."
            )

        if self.completed_at is not None:
            if (
                self.completed_at.tzinfo is None
                or self.completed_at.utcoffset() is None
            ):
                raise ValueError(
                    "completed_at must be timezone-aware."
                )

            if self.started_at is None:
                raise ValueError(
                    "A completed execution must have started_at."
                )

            if self.completed_at < self.started_at:
                raise ValueError(
                    "completed_at cannot precede started_at."
                )

        if (
            self.status == AgentExecutionStatus.RUNNING
            and self.started_at is None
        ):
            raise ValueError(
                "A running execution must have started_at."
            )

        if (
            self.status == AgentExecutionStatus.COMPLETED
            and self.completed_at is None
        ):
            raise ValueError(
                "A completed execution must have completed_at."
            )

        if (
            self.status in {
                AgentExecutionStatus.FAILED,
                AgentExecutionStatus.REJECTED,
            }
            and not self.last_error
        ):
            raise ValueError(
                "Failed or rejected executions must include last_error."
            )

        return self
