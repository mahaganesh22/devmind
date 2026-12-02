
import json
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    AgentErrorDetails
)
from app.agents.base.model_provider import (
    ModelMessageRole,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ModelUsage,
)


class GeminiModelProvider(ModelProvider):
    """
    Gemini implementation of the shared ModelProvider interface.
    """

    def __init__(self, client: Any | None = None) -> None:
        # Inject a client in tests or reuse an application-managed client.
        # If none is provided, use the SDK's environment configuration.
        self._client = client or genai.Client()

    async def generate(
        self,
        request: ModelRequest,
        response_schema: type[BaseModel] | None = None,
    ) -> ModelResponse[Any]:

        contents = []
        system_instructions = []

        for message in request.messages:
            if message.role == ModelMessageRole.SYSTEM:
                system_instructions.append(message.content)
                continue

            gemini_role = (
                "model"
                if message.role == ModelMessageRole.ASSISTANT
                else "user"
            )

            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[
                        types.Part.from_text(text=message.content)
                    ],
                )
            )

        if not contents:
            raise AgentError(
                AgentErrorDetails(
                    code="GEMINI_EMPTY_CONTENT",
                    category=AgentErrorCategory.VALIDATION,
                    message="Gemini requires at least one user or assistant message.",
                    retryable=False,
                )
            )

        config = types.GenerateContentConfig(
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            system_instruction=(
                "\n\n".join(system_instructions)
                if system_instructions
                else None
            ),
            response_mime_type=(
                "application/json"
                if response_schema is not None
                else None
            ),
            response_schema=response_schema,
        )

        # Provider call: normalize SDK errors into our shared error contract.
        try:
            response = await self._client.aio.models.generate_content(
                model=request.model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            status_code = getattr(exc, "code", None)
            if callable(status_code):
                status_code = status_code()

            retryable = (
                status_code == 429
                or (
                    isinstance(status_code, int)
                    and status_code >= 500
                )
            )

            raise AgentError(
                AgentErrorDetails(
                    code="GEMINI_GENERATION_FAILED",
                    category=AgentErrorCategory.MODEL,
                    message="Gemini generation request failed.",
                    retryable=retryable,
                    stage="model_generation",
                    provider_error_code=(
                        str(status_code)
                        if status_code is not None
                        else None
                    ),
                )
            ) from exc

        text = response.text or ""
        parsed_output = None

        if response_schema is not None:
            try:
                sdk_parsed = getattr(response, "parsed", None)

                if sdk_parsed is not None:
                    if isinstance(sdk_parsed, response_schema):
                        parsed_output = sdk_parsed
                    else:
                        parsed_output = response_schema.model_validate(
                            sdk_parsed
                        )
                elif text:
                    parsed_output = response_schema.model_validate_json(
                        text
                    )
                else:
                    raise ValueError(
                        "Gemini returned no structured output."
                    )

            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                raise AgentError(
                    AgentErrorDetails(
                        code="GEMINI_OUTPUT_VALIDATION_FAILED",
                        category=AgentErrorCategory.VALIDATION,
                        message="Gemini response did not match the requested schema.",
                        retryable=False,
                        stage="output_validation",
                    )
                ) from exc

        usage_metadata = getattr(response, "usage_metadata", None)

        input_tokens = (
            getattr(usage_metadata, "prompt_token_count", 0) or 0
        )
        output_tokens = (
            getattr(usage_metadata, "candidates_token_count", 0) or 0
        )
        total_tokens = (
            getattr(usage_metadata, "total_token_count", 0) or 0
        )

        candidates = getattr(response, "candidates", None) or []
        finish_reason = None

        if candidates:
            candidate_reason = getattr(
                candidates[0],
                "finish_reason",
                None,
            )
            if candidate_reason is not None:
                finish_reason = str(candidate_reason)

        return ModelResponse(
            provider="google",
            model_name=request.model_name,
            text=text,
            parsed_output=parsed_output,
            usage=ModelUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ),
            finish_reason=finish_reason,
        )
