from enum import Enum

from pydantic import Field, model_validator

from app.agents.base.agent_context import (
    AgentContractBase,
    ResourceBudget,
)
from app.agents.base.agent_errors import AgentErrorCategory


class AgentStopCondition(str, Enum):
    COMPLETED = "completed"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"
    AWAITING_APPROVAL = "awaiting_approval"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    RESOURCE_EXHAUSTED = "resource_exhausted"


class AgentModelConfig(AgentContractBase):
    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_output_tokens: int = Field(default=8000, ge=1)


class AgentMemoryPolicy(AgentContractBase):
    read_enabled: bool = True
    write_enabled: bool = True

    readable_namespaces: tuple[str, ...] = Field(
        default_factory=tuple
    )
    writable_namespaces: tuple[str, ...] = Field(
        default_factory=tuple
    )

    max_retrieved_items: int = Field(default=10, ge=0)

    @model_validator(mode="after")
    def validate_memory_permissions(self):
        if not self.read_enabled and self.readable_namespaces:
            raise ValueError(
                "Readable namespaces cannot be configured when memory reading is disabled."
            )

        if not self.write_enabled and self.writable_namespaces:
            raise ValueError(
                "Writable namespaces cannot be configured when memory writing is disabled."
            )

        return self


class AgentRetryPolicy(AgentContractBase):
    max_attempts: int = Field(default=3, ge=1)
    initial_delay_seconds: float = Field(default=1, ge=0)
    max_delay_seconds: float = Field(default=10, ge=0)

    retryable_error_categories: tuple[AgentErrorCategory, ...] = (
        AgentErrorCategory.MODEL,
        AgentErrorCategory.TOOL,
        AgentErrorCategory.TIMEOUT,
    )

    @model_validator(mode="after")
    def validate_delays(self):
        if self.max_delay_seconds < self.initial_delay_seconds:
            raise ValueError(
                "Maximum retry delay cannot be less than initial retry delay."
            )

        return self


class AgentDefinition(AgentContractBase):
    role: str = Field(min_length=1)
    description: str = Field(min_length=10)

    input_schema_id: str = Field(min_length=1)
    output_schema_id: str = Field(min_length=1)

    system_prompt_ref: str = Field(min_length=1)

    model_settings: AgentModelConfig

    memory_policy: AgentMemoryPolicy = Field(
        default_factory=AgentMemoryPolicy
    )

    permitted_tools: tuple[str, ...] = Field(
        default_factory=tuple
    )

    resource_limits: ResourceBudget = Field(
        default_factory=ResourceBudget
    )

    retry_policy: AgentRetryPolicy = Field(
        default_factory=AgentRetryPolicy
    )

    stop_conditions: tuple[AgentStopCondition, ...] = (
        AgentStopCondition.COMPLETED,
        AgentStopCondition.NEEDS_CLARIFICATION,
        AgentStopCondition.BLOCKED,
        AgentStopCondition.AWAITING_APPROVAL,
        AgentStopCondition.DEADLINE_EXCEEDED,
        AgentStopCondition.RESOURCE_EXHAUSTED,
    )

    @model_validator(mode="after")
    def validate_definition(self):
        if len(set(self.permitted_tools)) != len(self.permitted_tools):
            raise ValueError("Permitted tools must be unique.")

        if len(set(self.stop_conditions)) != len(self.stop_conditions):
            raise ValueError("Stop conditions must be unique.")

        return self