
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum

from pydantic import Field

from app.agents.base.agent_context import AgentContractBase


class RepositoryIndexStatus(str, Enum):
    PENDING = "pending"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


class RepositoryRevision(AgentContractBase):
    project_id: str
    revision: str = Field(min_length=1)
    parent_revision: str | None = None
    status: RepositoryIndexStatus
    indexed_at: datetime | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ActiveRepositoryRevision(AgentContractBase):
    project_id: str
    revision: str
    activated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class RepositoryRevisionRepository(ABC):
    """
    Stores indexing history and the active indexed revision.

    Implementations must enforce project scoping and atomic activation.
    """

    @abstractmethod
    async def create(
        self,
        revision: RepositoryRevision,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get(
        self,
        project_id: str,
        revision: str,
    ) -> RepositoryRevision | None:
        raise NotImplementedError

    @abstractmethod
    async def update(
        self,
        revision: RepositoryRevision,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_active(
        self,
        project_id: str,
    ) -> ActiveRepositoryRevision | None:
        raise NotImplementedError

    @abstractmethod
    async def activate(
        self,
        active_revision: ActiveRepositoryRevision,
    ) -> None:
        """
        Atomically replace the active revision for this project.
        """
        raise NotImplementedError
