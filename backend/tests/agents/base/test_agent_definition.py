import pytest
from pydantic import ValidationError

from app.agents.base.agent_definition import (
    AgentDefinition,
    AgentMemoryPolicy,
    AgentModelConfig,
    AgentRetryPolicy,
    AgentStopCondition,
)


def create_backend_definition():
    return AgentDefinition(
        role="backend_developer",
        description="Implements and tests backend application functionality.",
        input_schema_id="AgentContext",
        output_schema_id="ImplementationResult",
        system_prompt_ref="prompts/backend_developer/v1",
        model_settings=AgentModelConfig(
            provider="google",
            model_name="gemini-model",
            temperature=0.2,
            max_output_tokens=8000,
        ),
        permitted_tools=(
            "read_file",
            "write_file",
            "run_tests",
        ),
    )


def test_create_agent_definition():
    definition = create_backend_definition()

    assert definition.role == "backend_developer"
    assert definition.model_settings.provider == "google"
    assert "run_tests" in definition.permitted_tools


def test_default_retry_policy():
    policy = AgentRetryPolicy()

    assert policy.max_attempts == 3
    assert policy.initial_delay_seconds == 1
    assert policy.max_delay_seconds == 10


def test_invalid_retry_delays():
    with pytest.raises(ValidationError):
        AgentRetryPolicy(
            initial_delay_seconds=10,
            max_delay_seconds=5,
        )


def test_memory_policy():
    policy = AgentMemoryPolicy(
        read_enabled=True,
        write_enabled=False,
        readable_namespaces=("project_architecture",),
    )

    assert policy.read_enabled is True
    assert policy.write_enabled is False


def test_disabled_memory_cannot_have_readable_namespaces():
    with pytest.raises(ValidationError):
        AgentMemoryPolicy(
            read_enabled=False,
            readable_namespaces=("project_architecture",),
        )


def test_invalid_model_temperature():
    with pytest.raises(ValidationError):
        AgentModelConfig(
            provider="google",
            model_name="gemini-model",
            temperature=3,
        )


def test_duplicate_permitted_tools_are_rejected():
    with pytest.raises(ValidationError):
        AgentDefinition(
            role="backend_developer",
            description="Implements backend application functionality.",
            input_schema_id="AgentContext",
            output_schema_id="ImplementationResult",
            system_prompt_ref="prompts/backend_developer/v1",
            model_settings=AgentModelConfig(
                provider="google",
                model_name="gemini-model",
            ),
            permitted_tools=("read_file", "read_file"),
        )


def test_definition_is_immutable():
    definition = create_backend_definition()

    with pytest.raises(ValidationError):
        definition.role = "qa_engineer"


def test_default_stop_conditions():
    definition = create_backend_definition()

    assert (
        AgentStopCondition.COMPLETED
        in definition.stop_conditions
    )


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        AgentDefinition(
            role="backend_developer",
            description="Implements backend application functionality.",
            input_schema_id="AgentContext",
            output_schema_id="ImplementationResult",
            system_prompt_ref="prompts/backend_developer/v1",
            model_settings=AgentModelConfig(
                provider="google",
                model_name="gemini-model",
            ),
            unknown_field="not_allowed",
        )