
from datetime import datetime, timezone

from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
)
from app.agents.base.base_memory.repository_revision import (
    ActiveRepositoryRevision,
    RepositoryIndexStatus,
    RepositoryRevision,
    RepositoryRevisionRepository,
)


class RepositoryRevisionService:
    def __init__(
        self,
        revision_repository: RepositoryRevisionRepository,
        memory_provider: MemoryProvider,
    ) -> None:
        self._revision_repository = revision_repository
        self._memory_provider = memory_provider

    async def activate_indexed_revision(
        self,
        project_id: str,
        revision: str,
    ) -> ActiveRepositoryRevision:
        """
        Activate a revision only after its indexing attempt succeeded.
        """

        indexed_revision = await self._revision_repository.get(
            project_id,
            revision,
        )

        if indexed_revision is None:
            raise LookupError("Repository revision was not found.")

        if indexed_revision.status != RepositoryIndexStatus.INDEXED:
            raise ValueError(
                "Only successfully indexed revisions can be activated."
            )

        active = ActiveRepositoryRevision(
            project_id=project_id,
            revision=revision,
            activated_at=datetime.now(timezone.utc),
        )

        # The repository implementation must make this operation atomic.
        await self._revision_repository.activate(active)

        await self._invalidate_older_memories(
            project_id=project_id,
            active_revision=revision,
        )

        return active

    async def get_active_revision(
        self,
        project_id: str,
    ) -> ActiveRepositoryRevision | None:
        return await self._revision_repository.get_active(project_id)

    async def _invalidate_older_memories(
        self,
        project_id: str,
        active_revision: str,
    ) -> None:
        records = await self._memory_provider.list_by_layer(
            project_id=project_id,
            layer=MemoryLayer.CODEBASE,
            limit=100,
        )

        now = datetime.now(timezone.utc)

        for record in records:
            if record.is_stale:
                continue

            if record.repository_revision == active_revision:
                continue

            if record.repository_revision is None:
                continue

            stale_record = record.model_copy(
                update={
                    "is_stale": True,
                    "invalidated_at": now,
                }
            )

            await self._memory_provider.update(stale_record)
