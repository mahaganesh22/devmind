
from datetime import datetime, timezone

import pytest

from app.agents.base.agent_context import ContextReference
from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
    MemoryRecord,
    MemorySearchResult,
)
from app.agents.base.base_memory.repository_revision import (
    ActiveRepositoryRevision,
    RepositoryIndexStatus,
    RepositoryRevision,
    RepositoryRevisionRepository,
)
from app.agents.base.base_memory.repository_revision_service import (
    RepositoryRevisionService,
)


# ---------------------------------------------------------
# Fake repository revision storage
# ---------------------------------------------------------


class FakeRepositoryRevisionRepository(
    RepositoryRevisionRepository
):
    def __init__(self):
        self.revisions = {}
        self.active_revisions = {}

    async def create(self, revision: RepositoryRevision) -> None:
        key = (revision.project_id, revision.revision)

        if key in self.revisions:
            raise ValueError("Revision already exists.")

        self.revisions[key] = revision

    async def get(
        self,
        project_id: str,
        revision: str,
    ) -> RepositoryRevision | None:
        return self.revisions.get((project_id, revision))

    async def update(self, revision: RepositoryRevision) -> None:
        key = (revision.project_id, revision.revision)

        if key not in self.revisions:
            raise LookupError("Revision not found.")

        self.revisions[key] = revision

    async def get_active(
        self,
        project_id: str,
    ) -> ActiveRepositoryRevision | None:
        return self.active_revisions.get(project_id)

    async def activate(
        self,
        active_revision: ActiveRepositoryRevision,
    ) -> None:
        self.active_revisions[active_revision.project_id] = (
            active_revision
        )


# ---------------------------------------------------------
# Fake memory provider
# ---------------------------------------------------------


class FakeMemoryProvider(MemoryProvider):
    def __init__(self):
        self.records = {}

    async def store(self, record: MemoryRecord) -> None:
        if record.memory_id in self.records:
            raise ValueError("Memory already exists.")

        self.records[record.memory_id] = record

    async def retrieve(
        self,
        memory_id: str,
        project_id: str,
    ) -> MemoryRecord | None:
        record = self.records.get(memory_id)

        if record is None or record.project_id != project_id:
            return None

        return record

    async def search(
        self,
        query: MemoryQuery,
    ) -> tuple[MemorySearchResult, ...]:
        results = []

        for record in self.records.values():
            if record.project_id != query.project_id:
                continue

            if record.layer not in query.layers:
                continue

            if (
                query.repository_revision is not None
                and record.repository_revision
                != query.repository_revision
            ):
                continue

            if record.is_stale:
                continue

            if not query.include_unverified and not record.verified:
                continue

            results.append(
                MemorySearchResult(
                    record=record,
                    relevance_score=1.0,
                )
            )

        return tuple(results[:query.limit])

    async def update(self, record: MemoryRecord) -> None:
        existing = self.records.get(record.memory_id)

        if existing is None:
            raise LookupError("Memory not found.")

        if existing.project_id != record.project_id:
            raise PermissionError("Project mismatch.")

        self.records[record.memory_id] = record

    async def list_by_layer(
        self,
        project_id: str,
        layer: MemoryLayer,
        limit: int = 100,
    ) -> tuple[MemoryRecord, ...]:
        records = [
            record
            for record in self.records.values()
            if record.project_id == project_id
            and record.layer == layer
        ]

        return tuple(records[:limit])


# ---------------------------------------------------------
# Test helpers
# ---------------------------------------------------------


def make_revision(
    project_id: str = "project-001",
    revision: str = "abc123",
    status: RepositoryIndexStatus = RepositoryIndexStatus.INDEXED,
) -> RepositoryRevision:
    return RepositoryRevision(
        project_id=project_id,
        revision=revision,
        status=status,
        indexed_at=(
            datetime.now(timezone.utc)
            if status == RepositoryIndexStatus.INDEXED
            else None
        ),
    )


def make_memory(
    memory_id: str,
    layer: MemoryLayer = MemoryLayer.CODEBASE,
    project_id: str = "project-001",
    revision: str | None = "abc123",
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        project_id=project_id,
        layer=layer,
        content=f"Test memory content for {memory_id}",
        provenance="Repository indexing test",
        source_refs=(),
        verified=True,
        confidence=0.95,
        repository_revision=revision,
    )


@pytest.fixture
def revision_repository():
    return FakeRepositoryRevisionRepository()


@pytest.fixture
def memory_provider():
    return FakeMemoryProvider()


@pytest.fixture
def revision_service(revision_repository, memory_provider):
    return RepositoryRevisionService(
        revision_repository=revision_repository,
        memory_provider=memory_provider,
    )


# ---------------------------------------------------------
# Revision activation tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_indexed_revision_can_be_activated(
    revision_service,
    revision_repository,
):
    revision = make_revision()

    await revision_repository.create(revision)

    active = await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="abc123",
    )

    assert active.project_id == "project-001"
    assert active.revision == "abc123"

    stored_active = await revision_repository.get_active(
        "project-001"
    )

    assert stored_active is not None
    assert stored_active.revision == "abc123"


@pytest.mark.asyncio
async def test_pending_revision_cannot_be_activated(
    revision_service,
    revision_repository,
):
    revision = make_revision(
        status=RepositoryIndexStatus.PENDING
    )

    await revision_repository.create(revision)

    with pytest.raises(ValueError, match="successfully indexed"):
        await revision_service.activate_indexed_revision(
            project_id="project-001",
            revision="abc123",
        )

    assert await revision_repository.get_active("project-001") is None


@pytest.mark.asyncio
async def test_indexing_revision_cannot_be_activated(
    revision_service,
    revision_repository,
):
    revision = make_revision(
        status=RepositoryIndexStatus.INDEXING
    )

    await revision_repository.create(revision)

    with pytest.raises(ValueError, match="successfully indexed"):
        await revision_service.activate_indexed_revision(
            project_id="project-001",
            revision="abc123",
        )

    assert await revision_repository.get_active("project-001") is None


@pytest.mark.asyncio
async def test_failed_revision_cannot_be_activated(
    revision_service,
    revision_repository,
):
    revision = make_revision(
        status=RepositoryIndexStatus.FAILED
    )

    await revision_repository.create(revision)

    with pytest.raises(ValueError, match="successfully indexed"):
        await revision_service.activate_indexed_revision(
            project_id="project-001",
            revision="abc123",
        )

    assert await revision_repository.get_active("project-001") is None


@pytest.mark.asyncio
async def test_unknown_revision_cannot_be_activated(
    revision_service,
    revision_repository,
):
    with pytest.raises(LookupError, match="not found"):
        await revision_service.activate_indexed_revision(
            project_id="project-001",
            revision="unknown123",
        )

    assert await revision_repository.get_active("project-001") is None


# ---------------------------------------------------------
# Stale memory invalidation tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_activating_new_revision_invalidates_older_memories(
    revision_service,
    revision_repository,
    memory_provider,
):
    old_revision = make_revision(revision="abc123")
    new_revision = make_revision(revision="def456")

    await revision_repository.create(old_revision)
    await revision_repository.create(new_revision)

    old_memory = make_memory(
        memory_id="old-memory",
        revision="abc123",
    )

    current_memory = make_memory(
        memory_id="current-memory",
        revision="def456",
    )

    await memory_provider.store(old_memory)
    await memory_provider.store(current_memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="def456",
    )

    updated_old = await memory_provider.retrieve(
        "old-memory",
        "project-001",
    )

    updated_current = await memory_provider.retrieve(
        "current-memory",
        "project-001",
    )

    assert updated_old is not None
    assert updated_old.is_stale is True
    assert updated_old.invalidated_at is not None

    assert updated_current is not None
    assert updated_current.is_stale is False
    assert updated_current.invalidated_at is None


@pytest.mark.asyncio
async def test_memories_from_other_projects_are_not_invalidated(
    revision_service,
    revision_repository,
    memory_provider,
):
    await revision_repository.create(
        make_revision(revision="def456")
    )

    other_project_memory = make_memory(
        memory_id="other-project-memory",
        project_id="project-002",
        revision="abc123",
    )

    await memory_provider.store(other_project_memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="def456",
    )

    stored = await memory_provider.retrieve(
        "other-project-memory",
        "project-002",
    )

    assert stored is not None
    assert stored.is_stale is False


@pytest.mark.asyncio
async def test_non_codebase_memories_are_not_invalidated(
    revision_service,
    revision_repository,
    memory_provider,
):
    await revision_repository.create(
        make_revision(revision="def456")
    )

    project_memory = make_memory(
        memory_id="project-memory",
        layer=MemoryLayer.PROJECT,
        revision=None,
    )

    execution_memory = make_memory(
        memory_id="execution-memory",
        layer=MemoryLayer.EXECUTION,
        revision=None,
    )

    await memory_provider.store(project_memory)
    await memory_provider.store(execution_memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="def456",
    )

    stored_project = await memory_provider.retrieve(
        "project-memory",
        "project-001",
    )

    stored_execution = await memory_provider.retrieve(
        "execution-memory",
        "project-001",
    )

    assert stored_project.is_stale is False
    assert stored_execution.is_stale is False


@pytest.mark.asyncio
async def test_old_memories_are_retained_after_invalidation(
    revision_service,
    revision_repository,
    memory_provider,
):
    await revision_repository.create(
        make_revision(revision="def456")
    )

    old_memory = make_memory(
        memory_id="historical-memory",
        revision="abc123",
    )

    await memory_provider.store(old_memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="def456",
    )

    stored = await memory_provider.retrieve(
        "historical-memory",
        "project-001",
    )

    assert stored is not None
    assert stored.is_stale is True
    assert stored.repository_revision == "abc123"


# ---------------------------------------------------------
# Same revision activation tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_activating_same_revision_does_not_invalidate_its_memories(
    revision_service,
    revision_repository,
    memory_provider,
):
    await revision_repository.create(
        make_revision(revision="abc123")
    )

    memory = make_memory(
        memory_id="same-revision-memory",
        revision="abc123",
    )

    await memory_provider.store(memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="abc123",
    )

    stored = await memory_provider.retrieve(
        "same-revision-memory",
        "project-001",
    )

    assert stored is not None
    assert stored.is_stale is False


# ---------------------------------------------------------
# Active revision retrieval tests
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_active_revision_returns_current_revision(
    revision_service,
    revision_repository,
):
    await revision_repository.create(
        make_revision(revision="abc123")
    )

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="abc123",
    )

    active = await revision_service.get_active_revision(
        "project-001"
    )

    assert active is not None
    assert active.revision == "abc123"


@pytest.mark.asyncio
async def test_get_active_revision_returns_none_when_not_activated(
    revision_service,
):
    active = await revision_service.get_active_revision(
        "project-001"
    )

    assert active is None


# ---------------------------------------------------------
# Failed indexing preservation test
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_failed_new_revision_keeps_previous_active_revision(
    revision_service,
    revision_repository,
    memory_provider,
):
    previous_revision = make_revision(
        revision="abc123",
        status=RepositoryIndexStatus.INDEXED,
    )

    failed_revision = make_revision(
        revision="def456",
        status=RepositoryIndexStatus.FAILED,
    )

    await revision_repository.create(previous_revision)
    await revision_repository.create(failed_revision)

    old_memory = make_memory(
        memory_id="old-revision-memory",
        revision="abc123",
    )

    await memory_provider.store(old_memory)

    await revision_service.activate_indexed_revision(
        project_id="project-001",
        revision="abc123",
    )

    with pytest.raises(ValueError, match="successfully indexed"):
        await revision_service.activate_indexed_revision(
            project_id="project-001",
            revision="def456",
        )

    active = await revision_repository.get_active(
        "project-001"
    )

    assert active is not None
    assert active.revision == "abc123"

    stored_memory = await memory_provider.retrieve(
        "old-revision-memory",
        "project-001",
    )

    assert stored_memory is not None
    assert stored_memory.is_stale is False
