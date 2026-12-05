from abc import ABC, abstractmethod

from pydantic import Field

from app.agents.base.agent_context import AgentContractBase
from app.agents.base.base_memory.memory_provider import MemoryRecord


class MemoryContextEntry(AgentContractBase):
    record: MemoryRecord

    relevance_score: float = Field(ge=0, le=1)


class MemoryContext(AgentContractBase):
    entries: tuple[MemoryContextEntry, ...] = Field(
        default_factory=tuple
    )

    rendered_context: str = ""

    token_count: int = Field(default=0, ge=0)

    omitted_count: int = Field(default=0, ge=0)

    repository_revision: str | None = None


class TokenCounter(ABC):
    """
    Counts tokens using a tokenizer appropriate for a model.
    """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        raise NotImplementedError