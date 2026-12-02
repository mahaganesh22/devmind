
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentContractBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )


class ContextReference(AgentContractBase):
    artifact_id: str = Field(min_length=1)
    artifact_type: str = Field(min_length=1)
    version: int = Field(ge=1)


class ResourceBudget(AgentContractBase):
    max_model_calls: int = Field(default=5, ge=1)
    max_input_tokens: int = Field(default=20000, ge=1)
    max_output_tokens: int = Field(default=8000, ge=1)
    max_tool_calls: int = Field(default=10, ge=0)
    max_execution_seconds: int = Field(default=300, ge=1)


class AgentContext(AgentContractBase):
    project_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)

    agent_role: str = Field(min_length=1)
    task_description: str = Field(min_length=10)

    acceptance_criteria: tuple[str, ...] = Field(
        default_factory=tuple
    )

    context_refs: tuple[ContextReference, ...] = Field(
        default_factory=tuple
    )

    permitted_tools: tuple[str, ...] = Field(
        default_factory=tuple
    )

    resource_budget: ResourceBudget = Field(
        default_factory=ResourceBudget
    )

    deadline: datetime

    expected_output_schema: str = Field(min_length=1)

    @field_validator("deadline")
    @classmethod
    def validate_deadline(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Deadline must include timezone information."
            )

        if value <= datetime.now(timezone.utc):
            raise ValueError("Deadline must be in the future.")

        return value
