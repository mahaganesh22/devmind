
from decimal import Decimal

import pytest
from pydantic import BaseModel, ValidationError

from app.agents.base.agent_result import (
    AgentExecutionMetadata,
    AgentResult,
    AgentResultStatus,
    ToolExecutionReference,
)
from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    AgentErrorDetails
)


class AuthenticationResult(BaseModel):
    endpoints_created: int
    tests_passed: int
    implementation_summary: str


def create_auth_result():
    return AuthenticationResult(
        endpoints_created=3,
        tests_passed=12,
        implementation_summary="JWT authentication implemented.",
    )


def test_completed_result_with_typed_output():
    result = AgentResult[AuthenticationResult](
        run_id="run-501",
        task_id="task-205",
        agent_role="backend_developer",
        status=AgentResultStatus.COMPLETED,
        result=create_auth_result(),
    )

    assert result.status == AgentResultStatus.COMPLETED
    assert result.result.tests_passed == 12
    assert isinstance(result.result, AuthenticationResult)


def test_completed_result_requires_output():
    with pytest.raises(ValidationError):
        AgentResult[AuthenticationResult](
            run_id="run-501",
            task_id="task-205",
            agent_role="backend_developer",
            status=AgentResultStatus.COMPLETED,
        )


def test_needs_clarification_requires_questions():
    with pytest.raises(ValidationError):
        AgentResult[AuthenticationResult](
            run_id="run-501",
            task_id="task-205",
            agent_role="backend_developer",
            status=AgentResultStatus.NEEDS_CLARIFICATION,
        )


def test_needs_clarification_with_questions():
    result = AgentResult[AuthenticationResult](
        run_id="run-501",
        task_id="task-205",
        agent_role="backend_developer",
        status=AgentResultStatus.NEEDS_CLARIFICATION,
        unresolved_questions=(
            "Should refresh tokens be stored in the database?",
        ),
    )

    assert len(result.unresolved_questions) == 1


def test_failed_result_requires_error():
    with pytest.raises(ValidationError):
        AgentResult[AuthenticationResult](
            run_id="run-501",
            task_id="task-205",
            agent_role="backend_developer",
            status=AgentResultStatus.FAILED,
        )


def test_failed_result_with_error():
    result = AgentResult[AuthenticationResult](
        run_id="run-501",
        task_id="task-205",
        agent_role="backend_developer",
        status=AgentResultStatus.FAILED,
        error=AgentErrorDetails(
            code="TEST_EXECUTION_FAILED",
            category=AgentErrorCategory.TOOL,
            message="Test execution failed.",
            retryable=True,
        ),
    )

    assert result.error.category == AgentErrorCategory.TOOL
    assert result.error.retryable is True


def test_execution_metadata():
    metadata = AgentExecutionMetadata(
        model_calls=4,
        input_tokens=5000,
        output_tokens=1200,
        tool_calls=8,
        duration_ms=38000,
        estimated_cost_usd=Decimal("0.025"),
    )

    assert metadata.model_calls == 4
    assert metadata.tool_calls == 8
    assert metadata.estimated_cost_usd == Decimal("0.025")


def test_tool_execution_references():
    reference = ToolExecutionReference(
        execution_id="tool-run-101",
        tool_name="run_tests",
        status="succeeded",
    )

    assert reference.tool_name == "run_tests"


def test_result_is_immutable():
    result = AgentResult[AuthenticationResult](
        run_id="run-501",
        task_id="task-205",
        agent_role="backend_developer",
        status=AgentResultStatus.COMPLETED,
        result=create_auth_result(),
    )

    with pytest.raises(ValidationError):
        result.status = AgentResultStatus.FAILED


def test_negative_token_count_is_rejected():
    with pytest.raises(ValidationError):
        AgentExecutionMetadata(input_tokens=-1)


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        AgentResult[AuthenticationResult](
            run_id="run-501",
            task_id="task-205",
            agent_role="backend_developer",
            status=AgentResultStatus.COMPLETED,
            result=create_auth_result(),
            unexpected_field="not allowed",
        )
