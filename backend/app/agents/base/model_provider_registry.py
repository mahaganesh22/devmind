from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    AgentErrorDetails
)
from app.agents.base.model_provider import ModelProvider


class ModelProviderRegistry:
    """
    Registers and resolves model provider implementations.
    """

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}

    def register(
        self,
        provider_name: str,
        provider: ModelProvider,
    ) -> None:
        key = provider_name.strip().lower()

        if not key:
            raise ValueError("Provider name cannot be empty.")

        if key in self._providers:
            raise ValueError(
                f"Provider '{key}' is already registered."
            )

        self._providers[key] = provider

    def get_provider(self, provider_name: str) -> ModelProvider:
        key = provider_name.strip().lower()

        provider = self._providers.get(key)

        if provider is None:
            raise AgentError(
                AgentErrorDetails(
                    code="MODEL_PROVIDER_NOT_REGISTERED",
                    category=AgentErrorCategory.INTERNAL,
                    message=f"Model provider '{key}' is not registered.",
                    retryable=False,
                )
            )

        return provider

    def is_registered(self, provider_name: str) -> bool:
        return provider_name.strip().lower() in self._providers