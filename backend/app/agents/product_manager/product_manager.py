from google import genai
from google.genai import types

from app.core.config import settings
from app.schemas.product_specification import ProductSpecification
from app.agents.product_manager.prompt import (
    PRODUCT_MANAGER_SYSTEM_PROMPT,
    build_product_manager_user_prompt
)


class ProductManagerAgent:
    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not configured.")
    
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY
        )

        self.model = settings.GEMINI_MODEL

    async def generate_specification(
                                        self, user_request : str, 
                                        clarification_answers : list[str] | None = None
                                    ) -> ProductSpecification:
        if not user_request.strip():
            raise ValueError("User request cannot be empty.")

        user_prompt = build_product_manager_user_prompt(
            user_request=user_request,
            clarification_answers=clarification_answers,
        )

        response = await self.client.aio.models.generate_content(
            model = self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=PRODUCT_MANAGER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=ProductSpecification.model_json_schema(),
                temperature=0.2,
            ),
        )

        parsed_response = response.parsed

        if parsed_response is None:
            raise ValueError("Gemini did not return a valid product specification.")

        specification = ProductSpecification.model_validate(parsed_response)

        return specification
