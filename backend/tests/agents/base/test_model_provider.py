
from pydantic import BaseModel, ValidationError
import pytest

from app.agents.base.model_provider import (
    ModelMessage,
    ModelMessageRole,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ModelUsage,
)


class ArchitectureOutput(BaseModel):
    components: list[str]
    database: str


class FakeModelProvider(ModelProvider):
    """A test implementation that does not call a real LLM."""

    async def generate(self, request, response_schema=None):
        parsed = None

        if response_schema is not None:
            parsed = response_schema(
                components=["API", "Database"],
                database="PostgreSQL",
            )

        return ModelResponse(
            provider="fake",
            model_name=request.model_name,
            text="Architecture generated.",
            parsed_output=parsed,
            usage=ModelUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
            ),
            finish_reason="stop",
        )


def create_request():
    return ModelRequest(
        model_name="test-model",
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


def test_create_model_request():
    request = create_request()

    assert request.model_name == "test-model"
    assert len(request.messages) == 2
    assert request.messages[0].role == ModelMessageRole.SYSTEM


def test_model_request_requires_messages():
    with pytest.raises(ValidationError):
        ModelRequest(
            model_name="test-model",
            messages=(),
        )


def test_invalid_temperature_is_rejected():
    with pytest.raises(ValidationError):
        ModelRequest(
            model_name="test-model",
            messages=(
                ModelMessage(
                    role=ModelMessageRole.USER,
                    content="Hello",
                ),
            ),
            temperature=3,
        )


def test_model_usage():
    usage = ModelUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    assert usage.total_tokens == 150


@pytest.mark.asyncio
async def test_provider_generates_structured_output():
    provider = FakeModelProvider()

    response = await provider.generate(
        request=create_request(),
        response_schema=ArchitectureOutput,
    )

    assert response.provider == "fake"
    assert isinstance(response.parsed_output, ArchitectureOutput)
    assert response.parsed_output.database == "PostgreSQL"


@pytest.mark.asyncio
async def test_provider_generates_text_response():
    provider = FakeModelProvider()

    response = await provider.generate(
        request=create_request(),
    )

    assert response.text == "Architecture generated."
    assert response.parsed_output is None


def test_model_response_is_immutable():
    response = ModelResponse(
        provider="fake",
        model_name="test-model",
        text="Generated.",
    )

    with pytest.raises(ValidationError):
        response.text = "Changed."


def test_cannot_instantiate_abstract_provider():
    with pytest.raises(TypeError):
        ModelProvider()
