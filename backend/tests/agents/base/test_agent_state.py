
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.agents.base.agent_state import (
    AgentExecutionStatus,
    AgentState,
)


@pytest.fixture
def valid_state_data():
    return {
        "run_id": "run-001",
        "status": AgentExecutionStatus.PENDING,
        "attempt": 0,
    }


def test_agent_state_creation(valid_state_data):
    state = AgentState(**valid_state_data)

    assert state.run_id == "run-001"
    assert state.status == AgentExecutionStatus.PENDING
    assert state.attempt == 0
    assert state.updated_at is not None


def test_agent_state_defaults_to_pending():
    state = AgentState(run_id="run-001")

    assert state.status == AgentExecutionStatus.PENDING


def test_agent_state_supports_all_execution_statuses():
    for status in AgentExecutionStatus:
        data = {
            "run_id": "run-001",
            "status": status,
        }

        if status == AgentExecutionStatus.RUNNING:
            data["started_at"] = datetime.now(timezone.utc)

        if status == AgentExecutionStatus.COMPLETED:
            now = datetime.now(timezone.utc)
            data["started_at"] = now
            data["completed_at"] = now

        if status in {
            AgentExecutionStatus.FAILED,
            AgentExecutionStatus.REJECTED,
        }:
            data["last_error"] = "Execution could not complete."

        state = AgentState(**data)

        assert state.status == status


def test_running_state_requires_started_at():
    with pytest.raises(ValidationError):
        AgentState(
            run_id="run-001",
            status=AgentExecutionStatus.RUNNING,
        )


def test_completed_state_requires_completed_at():
    with pytest.raises(ValidationError):
        AgentState(
            run_id="run-001",
            status=AgentExecutionStatus.COMPLETED,
        )


def test_failed_state_requires_error():
    with pytest.raises(ValidationError):
        AgentState(
            run_id="run-001",
            status=AgentExecutionStatus.FAILED,
        )


def test_rejected_state_requires_error():
    with pytest.raises(ValidationError):
        AgentState(
            run_id="run-001",
            status=AgentExecutionStatus.REJECTED,
        )


def test_completed_at_cannot_precede_started_at():
    now = datetime.now(timezone.utc)

    with pytest.raises(ValidationError):
        AgentState(
            run_id="run-001",
            status=AgentExecutionStatus.COMPLETED,
            started_at=now,
            completed_at=now - timedelta(minutes=1),
        )


def test_state_is_mutable(valid_state_data):
    state = AgentState(**valid_state_data)

    state.started_at = datetime.now(timezone.utc)
    state.status = AgentExecutionStatus.RUNNING

    assert state.status == AgentExecutionStatus.RUNNING


def test_attempt_cannot_be_negative(valid_state_data):
    valid_state_data["attempt"] = -1

    with pytest.raises(ValidationError):
        AgentState(**valid_state_data)


def test_state_rejects_unknown_fields(valid_state_data):
    valid_state_data["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        AgentState(**valid_state_data)
