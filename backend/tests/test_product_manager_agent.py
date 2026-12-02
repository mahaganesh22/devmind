
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.product_manager import product_manager as agent_module
from app.agents.product_manager.product_manager import ProductManagerAgent
from app.schemas.product_specification import (
    ProductSpecification,
    SpecificationStatus,
)


@pytest.fixture
def valid_specification():
    return ProductSpecification(
        project_name="Task Management System",
        project_summary=(
            "A platform that allows teams to manage and track tasks."
        ),
        functional_requirements=[
            {
                "requirement_id": "FR-01",
                "description": "Users can create and manage tasks.",
                "priority": "high",
            }
        ],
        non_functional_requirements=[],
        user_stories=[
            {
                "story_id": "US-01",
                "role": "User",
                "action": "create tasks",
                "benefit": "organize my work",
            }
        ],
        acceptance_criteria=[
            {
                "criterion_id": "AC-01",
                "description": "Users can successfully create a task.",
                "related_requirement_id": "FR-01",
            }
        ],
        assumptions=[],
        open_questions=[],
        status=SpecificationStatus.READY,
    )


@pytest.fixture
def mock_gemini(monkeypatch, valid_specification):
    mock_generate_content = AsyncMock(
        return_value=SimpleNamespace(parsed=valid_specification)
    )

    mock_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=mock_generate_content
            )
        )
    )

    mock_client_constructor = Mock(return_value=mock_client)

    monkeypatch.setattr(
        agent_module.settings,
        "GEMINI_API_KEY",
        "test-api-key",
    )

    monkeypatch.setattr(
        agent_module.settings,
        "GEMINI_MODEL",
        "test-model",
    )

    monkeypatch.setattr(
        agent_module.genai,
        "Client",
        mock_client_constructor,
    )

    return mock_client_constructor, mock_generate_content


def test_agent_initializes_gemini_client(mock_gemini):
    mock_client_constructor, _ = mock_gemini

    agent = ProductManagerAgent()

    assert agent is not None
    assert agent.model == "test-model"

    mock_client_constructor.assert_called_once_with(
        api_key="test-api-key"
    )


def test_agent_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(
        agent_module.settings,
        "GEMINI_API_KEY",
        None,
    )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ProductManagerAgent()


def test_agent_generates_valid_specification(
    mock_gemini,
    valid_specification,
):
    _, mock_generate_content = mock_gemini

    agent = ProductManagerAgent()

    result = asyncio.run(
        agent.generate_specification(
            user_request="Build a task management application."
        )
    )

    assert isinstance(result, ProductSpecification)
    assert result.project_name == "Task Management System"
    assert result.status == SpecificationStatus.READY

    mock_generate_content.assert_awaited_once()

    call_kwargs = mock_generate_content.await_args.kwargs

    assert call_kwargs["model"] == "test-model"
    assert "task management application" in call_kwargs["contents"]
    assert (
        call_kwargs["config"].response_json_schema
        == ProductSpecification.model_json_schema()
    )


def test_agent_passes_clarification_answers(mock_gemini):
    _, mock_generate_content = mock_gemini

    agent = ProductManagerAgent()

    asyncio.run(
        agent.generate_specification(
            user_request="Build a task management application.",
            clarification_answers=[
                "Only project owners can assign tasks."
            ],
        )
    )

    call_kwargs = mock_generate_content.await_args.kwargs

    assert (
        "Only project owners can assign tasks."
        in call_kwargs["contents"]
    )


def test_agent_rejects_empty_user_request(mock_gemini):
    _, mock_generate_content = mock_gemini

    agent = ProductManagerAgent()

    with pytest.raises(
        ValueError,
        match="User request cannot be empty",
    ):
        asyncio.run(
            agent.generate_specification("   ")
        )

    mock_generate_content.assert_not_awaited()


def test_agent_handles_missing_parsed_response(mock_gemini):
    _, mock_generate_content = mock_gemini

    mock_generate_content.return_value = SimpleNamespace(
        parsed=None
    )

    agent = ProductManagerAgent()

    with pytest.raises(
        ValueError,
        match="did not return a valid product specification",
    ):
        asyncio.run(
            agent.generate_specification(
                "Build a task management application."
            )
        )
