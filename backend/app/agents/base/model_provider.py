
from abc import ABC, abstractmethod
from enum import Enum
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from app.agents.base.agent_context import AgentContractBase


T = TypeVar("T", bound=BaseModel)


class ModelMessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ModelMessage(AgentContractBase):
    role: ModelMessageRole
    content: str = Field(min_length=1)


class ModelRequest(AgentContractBase):
    model_name: str = Field(min_length=1)

    messages: tuple[ModelMessage, ...] = Field(min_length=1)

    temperature: float = Field(default=0.2, ge=0, le=2)

    max_output_tokens: int = Field(default=8000, ge=1)


class ModelUsage(AgentContractBase):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ModelResponse(AgentContractBase, Generic[T]):
    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)

    text: str = ""

    parsed_output: T | None = None

    usage: ModelUsage = Field(default_factory=ModelUsage)

    finish_reason: str | None = None


class ModelProvider(ABC):
    """
    Provider-independent interface for LLM generation.

    Concrete implementations adapt this interface to
    Gemini, OpenAI, or locally hosted models.
    """

    @abstractmethod
    async def generate(
        self,
        request: ModelRequest,
        response_schema: type[T] | None = None,
    ) -> ModelResponse[T]:
        """
        Generate a response.

        If response_schema is provided, the implementation
        should request and validate structured output.
        """
        raise NotImplementedError
