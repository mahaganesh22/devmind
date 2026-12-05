
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum

from pydantic import Field, field_validator, model_validator

from app.agents.base.agent_context import (
    AgentContractBase,
    ContextReference,
)


class MemoryLayer(str, Enum):
    CONVERSATION = "conversation"
    PROJECT = "project"
    CODEBASE = "codebase"
    EXECUTION = "execution"


class MemoryRecord(AgentContractBase):
    memory_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)

    layer: MemoryLayer

    content: str = Field(min_length=1)

    # Where this knowledge originated.
    provenance: str = Field(min_length=1)

    source_refs: tuple[ContextReference, ...] = Field(
        default_factory=tuple
    )

    # Distinguishes verified knowledge from hypotheses.
    verified: bool = False

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    repository_revision: str | None = None

    tags: tuple[str, ...] = Field(default_factory=tuple)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    is_stale: bool = False

    invalidated_at: datetime | None = None

    @model_validator(mode="after")
    def validate_stale_state(self):
        if self.is_stale and self.invalidated_at is None:
            raise ValueError(
                "Stale memories must have an invalidated_at timestamp."
            )

        if not self.is_stale and self.invalidated_at is not None:
            raise ValueError(
                "Non-stale memories cannot have an invalidated_at timestamp."
            )

        return self

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_timezone_aware_timestamps(
        cls,
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Memory timestamps must include timezone information."
            )

        return value


class MemoryQuery(AgentContractBase):
    project_id: str = Field(min_length=1)

    query: str = Field(min_length=1)

    layers: tuple[MemoryLayer, ...] = Field(
        default_factory=tuple
    )

    limit: int = Field(default=10, ge=1, le=100)

    repository_revision: str | None = None

    include_unverified: bool = False


class MemorySearchResult(AgentContractBase):
    record: MemoryRecord

    # Relevance score supplied by the search backend.
    relevance_score: float = Field(ge=0, le=1)


class MemorySearchSnapshot(AgentContractBase):
    """
    A consistent result of memory retrieval.

    repository_revision identifies the exact repository revision
    used for codebase retrieval. It is None when no codebase
    memories were requested or no active revision was available.
    """

    results: tuple[MemorySearchResult, ...] = Field(
        default_factory=tuple
    )

    repository_revision: str | None = None


class MemoryProvider(ABC):
    """
    Provider-independent interface for persistent agent memory.

    Concrete implementations may use PostgreSQL, Qdrant,
    or another storage backend.
    """

    @abstractmethod
    async def store(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        """Persist a new memory record."""
        raise NotImplementedError

    @abstractmethod
    async def retrieve(
        self,
        memory_id: str,
        project_id: str,
    ) -> MemoryRecord | None:
        """Retrieve a specific memory within a project."""
        raise NotImplementedError

    @abstractmethod
    async def search(
        self,
        query: MemoryQuery,
    ) -> tuple[MemorySearchResult, ...]:
        """Search for relevant memories within a project."""
        raise NotImplementedError

    @abstractmethod
    async def update(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        """Update an existing memory record."""
        raise NotImplementedError

    @abstractmethod
    async def list_by_layer(
        self,
        project_id: str,
        layer: MemoryLayer,
        limit: int = 100,
    ) -> tuple[MemoryRecord, ...]:
        raise NotImplementedError
