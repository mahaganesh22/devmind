from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    AgentErrorDetails
)
from app.agents.base.model_provider import (
    ModelMessage,
    ModelMessageRole,
    ModelRequest,
)
from app.agents.base.providers.gemini_model_provider import (
    GeminiModelProvider,
)


class ArchitectureOutput(BaseModel):
    components: list[str]
    database: str


def create_request():
    return ModelRequest(
        model_name="test-gemini-model",
        messages=(
            ModelMessage(
                role=ModelMessageRole.SYSTEM,
                content="You are a software architect.",
            ),
            ModelMessage(
                role=ModelMessageRole.USER,
                content="Design an authentication system.",
            ),
        ),
        temperature=0.2,
        max_output_tokens=2000,
    )


def create_fake_response(
    text="Architecture generated.",
    parsed=None,
):
    return SimpleNamespace(
        text=text,
        parsed=parsed,
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            total_token_count=150,
        ),
        candidates=[
            SimpleNamespace(finish_reason="STOP")
        ],
    )


def create_fake_client(response=None, exception=None):
    generate_content = AsyncMock()

    if exception is not None:
        generate_content.side_effect = exception
    else:
        generate_content.return_value = response

    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=generate_content
            )
        )
    )

    return client, generate_content


@pytest.mark.asyncio
async def test_gemini_text_generation():
    fake_response = create_fake_response()
    client, generate_content = create_fake_client(fake_response)

    provider = GeminiModelProvider(client=client)

    response = await provider.generate(create_request())

    assert response.provider == "google"
    assert response.model_name == "test-gemini-model"
    assert response.text == "Architecture generated."
    assert response.parsed_output is None

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 50
    assert response.usage.total_tokens == 150

    generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_structured_generation():
    parsed = ArchitectureOutput(
        components=["API", "Database"],
        database="PostgreSQL",
    )

    fake_response = create_fake_response(
        text=parsed.model_dump_json(),
        parsed=parsed,
    )

    client, _ = create_fake_client(fake_response)

    provider = GeminiModelProvider(client=client)

    response = await provider.generate(
        create_request(),
        response_schema=ArchitectureOutput,
    )

    assert isinstance(response.parsed_output, ArchitectureOutput)
    assert response.parsed_output.database == "PostgreSQL"


@pytest.mark.asyncio
async def test_gemini_parses_json_when_sdk_parsed_is_missing():
    parsed = ArchitectureOutput(
        components=["API", "Database"],
        database="PostgreSQL",
    )

    fake_response = create_fake_response(
        text=parsed.model_dump_json(),
    )

    client, _ = create_fake_client(fake_response)

    provider = GeminiModelProvider(client=client)

    response = await provider.generate(
        create_request(),
        response_schema=ArchitectureOutput,
    )

    assert isinstance(response.parsed_output, ArchitectureOutput)


@pytest.mark.asyncio
async def test_gemini_rejects_invalid_structured_output():
    fake_response = create_fake_response(
        text='{"components": "not-a-list", "database": 123}',
    )

    client, _ = create_fake_client(fake_response)

    provider = GeminiModelProvider(client=client)

    with pytest.raises(AgentError) as error:
        await provider.generate(
            create_request(),
            response_schema=ArchitectureOutput,
        )

    assert error.value.category == AgentErrorCategory.VALIDATION


@pytest.mark.asyncio
async def test_gemini_provider_normalizes_api_errors():
    class RateLimitError(Exception):
        code = 429

    client, _ = create_fake_client(
        exception=RateLimitError("Rate limited")
    )

    provider = GeminiModelProvider(client=client)

    with pytest.raises(AgentError) as error:
        await provider.generate(create_request())

    assert error.value.category == AgentErrorCategory.MODEL
    assert error.value.retryable is True
    assert error.value.code == "GEMINI_GENERATION_FAILED"


@pytest.mark.asyncio
async def test_gemini_provider_marks_non_retryable_client_error():
    class BadRequestError(Exception):
        code = 400

    client, _ = create_fake_client(
        exception=BadRequestError("Invalid request")
    )

    provider = GeminiModelProvider(client=client)

    with pytest.raises(AgentError) as error:
        await provider.generate(create_request())

    assert error.value.retryable is False