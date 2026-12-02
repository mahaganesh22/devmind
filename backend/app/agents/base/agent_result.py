
from decimal import Decimal
from enum import Enum
from typing import Generic, TypeVar

from pydantic import Field, model_validator

from app.agents.base.agent_context import (
    AgentContractBase,
    ContextReference,
)
from app.agents.base.agent_errors import AgentError, AgentErrorDetails


T = TypeVar("T")


class AgentResultStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"
    AWAITING_APPROVAL = "awaiting_approval"
    FAILED = "failed"
    REJECTED = "rejected"


class ToolExecutionReference(AgentContractBase):
    execution_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    status: str = Field(min_length=1)


class AgentExecutionMetadata(AgentContractBase):
    model_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    estimated_cost_usd: Decimal | None = Field(
        default=None,
        ge=0,
    )


class AgentResult(AgentContractBase, Generic[T]):
    run_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    agent_role: str = Field(min_length=1)

    status: AgentResultStatus

    result: T | None = None

    evidence_refs: tuple[ContextReference, ...] = Field(
        default_factory=tuple
    )
    changed_artifact_refs: tuple[ContextReference, ...] = Field(
        default_factory=tuple
    )
    tool_execution_refs: tuple[ToolExecutionReference, ...] = Field(
        default_factory=tuple
    )

    assumptions: tuple[str, ...] = Field(default_factory=tuple)
    unresolved_questions: tuple[str, ...] = Field(
        default_factory=tuple
    )

    error: AgentErrorDetails | None = None

    metadata: AgentExecutionMetadata = Field(
        default_factory=AgentExecutionMetadata
    )

    recommended_next_action: str | None = None

    @model_validator(mode="after")
    def validate_result_consistency(self):
        if (
            self.status == AgentResultStatus.COMPLETED
            and self.result is None
        ):
            raise ValueError(
                "A completed result must contain structured output."
            )

        if (
            self.status == AgentResultStatus.NEEDS_CLARIFICATION
            and not self.unresolved_questions
        ):
            raise ValueError(
                "Clarification status requires unresolved questions."
            )

        if (
            self.status == AgentResultStatus.FAILED
            and self.error is None
        ):
            raise ValueError(
                "A failed result must contain error information."
            )

        return self
