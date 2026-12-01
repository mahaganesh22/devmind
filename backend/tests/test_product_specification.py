
import pytest
from uuid import UUID
from pydantic import ValidationError

from app.schemas.product_specification import (
    ProductSpecification,
    FunctionalRequirement,
    NonFunctionalRequirement,
    UserStory,
    AcceptanceCriterion,
    RequirementPriority,
    SpecificationStatus,
)


@pytest.fixture
def valid_specification_data():
    return {
        "project_name": "Task Management System",
        "project_summary": "An application to manage and assign tasks.",
        "functional_requirements": [
            {
                "requirement_id": "FR-01",
                "description": "Users can create tasks.",
                "priority": RequirementPriority.HIGH,
            }
        ],
        "non_functional_requirements": [
            {
                "requirement_id": "NFR-01",
                "category": "Security",
                "description": "Users must authenticate before accessing tasks.",
            }
        ],
        "user_stories": [
            {
                "story_id": "US-01",
                "role": "Project Owner",
                "action": "assign tasks",
                "benefit": "distribute work among team members",
            }
        ],
        "acceptance_criteria": [
            {
                "criterion_id": "AC-01",
                "description": "Only authorized users can assign tasks.",
                "related_requirement_id": "FR-01",
            }
        ],
        "assumptions": ["Users have registered accounts."],
        "open_questions": [],
        "status": SpecificationStatus.READY,
    }


def test_product_specification_creation(valid_specification_data):
    specification = ProductSpecification(**valid_specification_data)

    assert specification.project_name == "Task Management System"
    assert specification.status == SpecificationStatus.READY
    assert specification.version == 1
    assert len(specification.functional_requirements) == 1


def test_specification_id_is_valid_uuid(valid_specification_data):
    specification = ProductSpecification(**valid_specification_data)

    UUID(specification.specification_id)


def test_each_specification_gets_unique_id(valid_specification_data):
    first = ProductSpecification(**valid_specification_data)
    second = ProductSpecification(**valid_specification_data)

    assert first.specification_id != second.specification_id


def test_invalid_requirement_priority():
    with pytest.raises(ValidationError):
        FunctionalRequirement(
            requirement_id="FR-01",
            description="Users can create tasks.",
            priority="URGENT",
        )


def test_empty_requirement_description():
    with pytest.raises(ValidationError):
        FunctionalRequirement(
            requirement_id="FR-01",
            description="",
            priority=RequirementPriority.HIGH,
        )


def test_empty_functional_requirements_rejected(valid_specification_data):
    valid_specification_data["functional_requirements"] = []

    with pytest.raises(ValidationError):
        ProductSpecification(**valid_specification_data)


def test_empty_acceptance_criteria_rejected(valid_specification_data):
    valid_specification_data["acceptance_criteria"] = []

    with pytest.raises(ValidationError):
        ProductSpecification(**valid_specification_data)


@pytest.mark.parametrize(
    "status",
    [
        SpecificationStatus.READY,
        SpecificationStatus.NEEDS_CLARIFICATION,
        SpecificationStatus.REJECTED,
    ],
)
def test_specification_statuses(valid_specification_data, status):
    valid_specification_data["status"] = status

    specification = ProductSpecification(**valid_specification_data)

    assert specification.status == status


def test_unknown_fields_are_rejected(valid_specification_data):
    valid_specification_data["unexpected_field"] = "unexpected"

    with pytest.raises(ValidationError):
        ProductSpecification(**valid_specification_data)


def test_empty_optional_lists_are_allowed(valid_specification_data):
    valid_specification_data["non_functional_requirements"] = []
    valid_specification_data["user_stories"] = []
    valid_specification_data["assumptions"] = []
    valid_specification_data["open_questions"] = []

    specification = ProductSpecification(**valid_specification_data)

    assert specification.non_functional_requirements == []
    assert specification.user_stories == []
    assert specification.assumptions == []
    assert specification.open_questions == []

def test_needs_clarification_allows_empty_requirements(
    valid_specification_data,
):
    valid_specification_data["status"] = (
        SpecificationStatus.NEEDS_CLARIFICATION
    )
    valid_specification_data["functional_requirements"] = []
    valid_specification_data["acceptance_criteria"] = []

    specification = ProductSpecification(**valid_specification_data)

    assert specification.status == SpecificationStatus.NEEDS_CLARIFICATION
    assert specification.functional_requirements == []
    assert specification.acceptance_criteria == []


def test_rejected_allows_empty_requirements(valid_specification_data):
    valid_specification_data["status"] = SpecificationStatus.REJECTED
    valid_specification_data["functional_requirements"] = []
    valid_specification_data["acceptance_criteria"] = []

    specification = ProductSpecification(**valid_specification_data)

    assert specification.status == SpecificationStatus.REJECTED
    assert specification.functional_requirements == []
    assert specification.acceptance_criteria == []


def test_ready_rejects_empty_functional_requirements(
    valid_specification_data,
):
    valid_specification_data["functional_requirements"] = []

    with pytest.raises(ValidationError):
        ProductSpecification(**valid_specification_data)


def test_ready_rejects_empty_acceptance_criteria(
    valid_specification_data,
):
    valid_specification_data["acceptance_criteria"] = []

    with pytest.raises(ValidationError):
        ProductSpecification(**valid_specification_data)
