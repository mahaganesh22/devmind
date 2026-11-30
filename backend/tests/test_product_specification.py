import pytest
from pydantic import ValidationError

from app.schemas.product_specification import (
    ProductSpecification,
    FunctionalRequirement,
    NonFunctionalRequirement,
    UserStory,
    AcceptanceCriterion,
    RequirementPriority,
)


def test_product_specification_creation():

    specification = ProductSpecification(
        project_name="Task Management System",
        project_summary="An application to manage and assign tasks.",

        functional_requirements=[
            FunctionalRequirement(
                requirement_id="FR-01",
                description="Users can create tasks.",
                priority=RequirementPriority.HIGH
            )
        ],

        non_functional_requirements=[
            NonFunctionalRequirement(
                requirement_id="NFR-01",
                category="Security",
                description="Users must authenticate before accessing tasks."
            )
        ],

        user_stories=[
            UserStory(
                story_id="US-01",
                role="Project Owner",
                action="assign tasks",
                benefit="distribute work among team members"
            )
        ],

        acceptance_criteria=[
            AcceptanceCriterion(
                criterion_id="AC-01",
                description="Only authorized users can assign tasks."
            )
        ],

        assumptions=["Users have registered accounts."],

        open_questions=["Should users be able to create projects?"],

        clarification_required=True
    )

    assert specification.project_name == "Task Management System"

    assert len(specification.functional_requirements) == 1

    assert len(specification.user_stories) == 1

    assert specification.clarification_required is True


def test_invalid_priority():

    with pytest.raises(ValidationError):
        FunctionalRequirement(
            requirement_id="FR-02",
            description="Users can delete tasks.",
            priority="URGENT"
        )
