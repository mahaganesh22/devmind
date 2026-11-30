from enum import Enum
from pydantic import BaseModel, Field

class RequirementPriority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class FunctionalRequirement(BaseModel):
    requirement_id : str
    description : str
    priority : RequirementPriority

class NonFunctionalRequirement(BaseModel):
    requirement_id : str
    category : str
    description : str


class UserStory(BaseModel):
    story_id : str
    role : str
    action : str
    benefit : str

class AcceptanceCriterion(BaseModel):
    criterion_id : str
    description : str

class ProductSpecification(BaseModel):
    project_name : str
    project_summary : str

    functional_requirements : list[FunctionalRequirement]

    non_functional_requirements : list[NonFunctionalRequirement]

    user_stories : list[UserStory]

    acceptance_criteria : list[AcceptanceCriterion]

    assumptions : list[str]

    open_questions : list[str]

    clarification_required : bool