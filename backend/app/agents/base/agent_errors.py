
from enum import Enum
from typing import Iterable

from pydantic import Field

from app.agents.base.agent_context import AgentContractBase


class AgentErrorCategory(str, Enum):
    VALIDATION = "validation"
    MODEL = "model"
    TOOL = "tool"
    PERMISSION = "permission"
    RESOURCE_LIMIT = "resource_limit"
    TIMEOUT = "timeout"
    INTERNAL = "internal"


class AgentErrorDetails(AgentContractBase):
    code: str = Field(min_length=1)
    category: AgentErrorCategory
    message: str = Field(min_length=1)

    retryable: bool = False

    stage: str | None = None
    tool_name: str | None = None
    provider_error_code: str | None = None


class AgentError(Exception):
    def __init__(
        self,
        details: AgentErrorDetails,
    ) -> None:
        self.details = details

        super().__init__(details.message)

    @property
    def code(self) -> str:
        return self.details.code

    @property
    def category(self) -> AgentErrorCategory:
        return self.details.category

    @property
    def message(self) -> str:
        return self.details.message

    @property
    def retryable(self) -> bool:
        return self.details.retryable

    @property
    def stage(self) -> str | None:
        return self.details.stage

    @property
    def tool_name(self) -> str | None:
        return self.details.tool_name

    @property
    def provider_error_code(self) -> str | None:
        return self.details.provider_error_code


class RetryDecision(AgentContractBase):
    should_retry: bool
    reason: str = Field(min_length=1)
    next_attempt: int | None = Field(default=None, ge=1)
    delay_seconds: float = Field(default=0, ge=0)


def evaluate_retry(
    error: AgentErrorDetails,
    current_attempt: int,
    max_attempts: int,
    initial_delay_seconds: float,
    max_delay_seconds: float,
    retryable_categories: Iterable[AgentErrorCategory],
) -> RetryDecision:
    """
    Decide whether an error should be retried.

    current_attempt is 1-based:
    1 means the first execution attempt has failed.
    """

    if current_attempt < 1:
        raise ValueError("current_attempt must be at least 1.")

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    if initial_delay_seconds < 0 or max_delay_seconds < 0:
        raise ValueError("Retry delays cannot be negative.")

    if max_delay_seconds < initial_delay_seconds:
        raise ValueError(
            "Maximum retry delay cannot be less than initial delay."
        )

    if not error.retryable:
        return RetryDecision(
            should_retry=False,
            reason="The error was classified as non-retryable.",
        )

    if error.category not in set(retryable_categories):
        return RetryDecision(
            should_retry=False,
            reason="The error category is not permitted by the retry policy.",
        )

    if current_attempt >= max_attempts:
        return RetryDecision(
            should_retry=False,
            reason="Maximum retry attempts have been reached.",
        )

    delay = min(
        initial_delay_seconds * (2 ** (current_attempt - 1)),
        max_delay_seconds,
    )

    return RetryDecision(
        should_retry=True,
        reason="The error is retryable and attempts remain.",
        next_attempt=current_attempt + 1,
        delay_seconds=delay,
    )
