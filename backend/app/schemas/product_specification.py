
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class SchemaBase(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )


class RequirementPriority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SpecificationStatus(str, Enum):
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    REJECTED = "rejected"


class FunctionalRequirement(SchemaBase):
    requirement_id: str = Field(min_length=1)
    description: str = Field(min_length=10)
    priority: RequirementPriority


class NonFunctionalRequirement(SchemaBase):
    requirement_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    description: str = Field(min_length=10)


class UserStory(SchemaBase):
    story_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    action: str = Field(min_length=1)
    benefit: str = Field(min_length=1)


class AcceptanceCriterion(SchemaBase):
    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=10)
    related_requirement_id: str | None = None


class ProductSpecification(SchemaBase):
    specification_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    version: int = Field(default=1, ge=1)

    project_name: str = Field(min_length=2)
    project_summary: str = Field(min_length=20)

    functional_requirements: list[FunctionalRequirement] = Field(
        min_length=1
    )

    non_functional_requirements: list[NonFunctionalRequirement] = Field(
        default_factory=list
    )

    user_stories: list[UserStory] = Field(
        default_factory=list
    )

    acceptance_criteria: list[AcceptanceCriterion] = Field(
        min_length=1
    )

    assumptions: list[str] = Field(default_factory=list)

    open_questions: list[str] = Field(default_factory=list)

    status: SpecificationStatus
