
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.agents.base.agent_context import (
    AgentContext,
    ContextReference,
    ResourceBudget,
)


@pytest.fixture
def valid_context_data():
    return {
        "project_id": "project-001",
        "task_id": "task-001",
        "run_id": "run-001",
        "trace_id": "trace-001",
        "agent_role": "software_architect",
        "task_description": (
            "Design the architecture for the approved project."
        ),
        "acceptance_criteria": (
            "Architecture contains component definitions.",
            "Architecture includes API contracts.",
        ),
        "context_refs": [
            {
                "artifact_id": "spec-001",
                "artifact_type": "product_specification",
                "version": 1,
            }
        ],
        "permitted_tools": ("architecture_template",),
        "resource_budget": {
            "max_model_calls": 5,
            "max_input_tokens": 20000,
            "max_output_tokens": 8000,
            "max_tool_calls": 10,
            "max_execution_seconds": 300,
        },
        "deadline": datetime.now(timezone.utc)
        + timedelta(minutes=10),
        "expected_output_schema": "architecture_specification",
    }


def test_agent_context_creation(valid_context_data):
    context = AgentContext(**valid_context_data)

    assert context.project_id == "project-001"
    assert context.agent_role == "software_architect"
    assert context.expected_output_schema == (
        "architecture_specification"
    )


def test_context_reference_creation():
    reference = ContextReference(
        artifact_id="spec-001",
        artifact_type="product_specification",
        version=1,
    )

    assert reference.version == 1


def test_resource_budget_defaults():
    budget = ResourceBudget()

    assert budget.max_model_calls == 5
    assert budget.max_tool_calls == 10
    assert budget.max_execution_seconds == 300


def test_context_rejects_missing_project_id(valid_context_data):
    valid_context_data.pop("project_id")

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)


def test_context_rejects_empty_task_description(valid_context_data):
    valid_context_data["task_description"] = "   "

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)


def test_context_rejects_naive_deadline(valid_context_data):
    valid_context_data["deadline"] = (
        datetime.now() + timedelta(minutes=10)
    )

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)


def test_context_rejects_expired_deadline(valid_context_data):
    valid_context_data["deadline"] = (
        datetime.now(timezone.utc) - timedelta(minutes=1)
    )

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)


def test_context_rejects_negative_resource_budget(valid_context_data):
    valid_context_data["resource_budget"] = {
        "max_model_calls": -1,
    }

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)


def test_context_is_immutable(valid_context_data):
    context = AgentContext(**valid_context_data)

    with pytest.raises(ValidationError):
        context.project_id = "another-project"


def test_context_rejects_unexpected_fields(valid_context_data):
    valid_context_data["unexpected_field"] = "not allowed"

    with pytest.raises(ValidationError):
        AgentContext(**valid_context_data)
