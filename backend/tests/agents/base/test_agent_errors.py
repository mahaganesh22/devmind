
import pytest
from pydantic import ValidationError

from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    RetryDecision,
    evaluate_retry,
    AgentErrorDetails
)


RETRYABLE_CATEGORIES = (
    AgentErrorCategory.MODEL,
    AgentErrorCategory.TOOL,
    AgentErrorCategory.TIMEOUT,
)


def create_model_error(retryable=True):
    return AgentError(
        AgentErrorDetails(
            code="MODEL_RATE_LIMIT",
            category=AgentErrorCategory.MODEL,
            message="Model provider rate limit exceeded.",
            retryable=retryable,
            stage="generating_response",
            provider_error_code="429",
        )
    )


def test_create_agent_error():
    error = create_model_error()

    assert error.category == AgentErrorCategory.MODEL
    assert error.retryable is True
    assert error.provider_error_code == "429"


def test_retryable_error_with_attempts_remaining():
    decision = evaluate_retry(
        error=create_model_error(),
        current_attempt=1,
        max_attempts=3,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.should_retry is True
    assert decision.next_attempt == 2
    assert decision.delay_seconds == 1


def test_exponential_backoff():
    decision = evaluate_retry(
        error=create_model_error(),
        current_attempt=3,
        max_attempts=5,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.should_retry is True
    assert decision.delay_seconds == 4


def test_backoff_respects_maximum_delay():
    decision = evaluate_retry(
        error=create_model_error(),
        current_attempt=5,
        max_attempts=8,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.delay_seconds == 10


def test_non_retryable_error_is_not_retried():
    error = AgentError(
        AgentErrorDetails(
            code="PERMISSION_DENIED",
            category=AgentErrorCategory.PERMISSION,
            message="Agent is not permitted to use this tool.",
            retryable=False,
        )
    )

    decision = evaluate_retry(
        error=error,
        current_attempt=1,
        max_attempts=3,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.should_retry is False
    assert decision.next_attempt is None


def test_category_not_allowed_by_policy():
    error = AgentErrorDetails(
        code="VALIDATION_FAILED",
        category=AgentErrorCategory.VALIDATION,
        message="Output schema validation failed.",
        retryable=True,
    )

    decision = evaluate_retry(
        error=error,
        current_attempt=1,
        max_attempts=3,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.should_retry is False


def test_maximum_attempts_reached():
    decision = evaluate_retry(
        error=create_model_error(),
        current_attempt=3,
        max_attempts=3,
        initial_delay_seconds=1,
        max_delay_seconds=10,
        retryable_categories=RETRYABLE_CATEGORIES,
    )

    assert decision.should_retry is False
    assert "Maximum retry attempts" in decision.reason


def test_current_attempt_must_be_positive():
    with pytest.raises(ValueError):
        evaluate_retry(
            error=create_model_error(),
            current_attempt=0,
            max_attempts=3,
            initial_delay_seconds=1,
            max_delay_seconds=10,
            retryable_categories=RETRYABLE_CATEGORIES,
        )


def test_maximum_delay_cannot_be_less_than_initial_delay():
    with pytest.raises(ValueError):
        evaluate_retry(
            error=create_model_error(),
            current_attempt=1,
            max_attempts=3,
            initial_delay_seconds=5,
            max_delay_seconds=2,
            retryable_categories=RETRYABLE_CATEGORIES,
        )


def test_error_is_immutable():
    error = create_model_error()

    with pytest.raises(ValidationError):
        error.details.retryable = False


def test_retry_decision_is_immutable():
    decision = RetryDecision(
        should_retry=True,
        reason="Retry is permitted.",
        next_attempt=2,
        delay_seconds=1,
    )

    with pytest.raises(ValidationError):
        decision.should_retry = False


def test_extra_error_fields_are_rejected():
    with pytest.raises(ValidationError):
        AgentError(
            AgentErrorDetails(
                code="UNKNOWN",
                category=AgentErrorCategory.INTERNAL,
                message="Unexpected error.",
                unexpected_field="not allowed",
            )
        )
