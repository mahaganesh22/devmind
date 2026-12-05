
import pytest
from types import SimpleNamespace
from datetime import datetime, timezone

from app.agents.base.agent_definition import AgentMemoryPolicy
from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
)
from app.agents.base.base_memory.memory_access_service import (
    MemoryAccessService,
)
from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
    MemoryRecord,
    MemorySearchResult,
    MemorySearchSnapshot
)


class FakeMemoryProvider(MemoryProvider):
    def __init__(self):
        self.records = {}
        self.search_queries = []

    async def store(self, record):
        if record.memory_id in self.records:
            raise ValueError("Memory already exists.")

        self.records[record.memory_id] = record
        return record

    async def retrieve(self, memory_id, project_id):
        record = self.records.get(memory_id)

        if record is None or record.project_id != project_id:
            return None

        return record

    async def search(self, query):
        results = []
        self.search_queries.append(query)

        for record in self.records.values():
            if record.project_id != query.project_id:
                continue

            if record.layer not in query.layers:
                continue

            if not query.include_unverified and not record.verified:
                continue

            if query.query.lower() not in record.content.lower():
                continue

            results.append(
                MemorySearchResult(
                    record=record,
                    relevance_score=1.0,
                )
            )

        return tuple(results[:query.limit])

    async def update(self, record):
        if record.memory_id not in self.records:
            raise ValueError("Memory does not exist.")

        self.records[record.memory_id] = record
        return record

    async def list_by_layer(self, project_id, layer, limit=100):
        records = [
            record
            for record in self.records.values()
            if record.project_id == project_id
            and record.layer == layer
        ]

        return tuple(records[:limit])


def create_record(
    memory_id="memory-101",
    layer=MemoryLayer.PROJECT,
    project_id="project-101",
    verified=True,
):
    return MemoryRecord(
        memory_id=memory_id,
        project_id=project_id,
        layer=layer,
        content="The project uses FastAPI and PostgreSQL.",
        provenance="Approved architecture document",
        verified=verified,
        confidence=0.99,
    )


def create_policy():
    return AgentMemoryPolicy(
        read_enabled=True,
        write_enabled=True,
        readable_namespaces=("project", "execution"),
        writable_namespaces=("execution",),
        max_retrieved_items=5,
    )

def create_revision_aware_policy():
    return AgentMemoryPolicy(
        read_enabled=True,
        write_enabled=True,
        readable_namespaces=("project", "execution", "codebase"),
        writable_namespaces=("execution",),
        max_retrieved_items=10,
    )


class FakeRevisionRepository:
    """
    Returns active revisions in sequence.

    Once the sequence is exhausted, it keeps returning
    the last revision.
    """

    def __init__(self, revisions):
        self.revisions = list(revisions)
        self.calls = 0

    async def get_active(self, project_id):
        self.calls += 1

        if not self.revisions:
            return None

        if len(self.revisions) > 1:
            revision = self.revisions.pop(0)
        else:
            revision = self.revisions[0]

        if revision is None:
            return None

        return SimpleNamespace(
            project_id=project_id,
            revision=revision,
        )


def create_codebase_record(
    memory_id,
    revision,
    is_stale=False,
):
    record = create_record(
        memory_id=memory_id,
        layer=MemoryLayer.CODEBASE,
    )

    return record.model_copy(
        update={
            "repository_revision": revision,
            "is_stale": is_stale,
            "invalidated_at": (
                datetime.now(timezone.utc)
                if is_stale
                else None
            ),
        }
    )


def create_revision_aware_service(
    provider,
    revisions,
):
    revision_repository = FakeRevisionRepository(revisions)

    service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=create_revision_aware_policy(),
        revision_repository=revision_repository,
    )

    return service, revision_repository


@pytest.fixture
def provider():
    return FakeMemoryProvider()


@pytest.fixture
def access_service(provider):
    return MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=create_policy(),
    )


@pytest.mark.asyncio
async def test_store_memory_in_permitted_layer(
    access_service,
    provider,
):
    record = create_record(layer=MemoryLayer.EXECUTION)

    stored = await access_service.store(record)

    assert stored == record
    assert "memory-101" in provider.records


@pytest.mark.asyncio
async def test_store_in_forbidden_layer_is_rejected(
    access_service,
):
    record = create_record(layer=MemoryLayer.PROJECT)

    with pytest.raises(AgentError) as error:
        await access_service.store(record)

    assert error.value.category == AgentErrorCategory.PERMISSION


@pytest.mark.asyncio
async def test_cross_project_store_is_rejected(
    access_service,
):
    record = create_record(project_id="project-202")

    with pytest.raises(AgentError):
        await access_service.store(record)


@pytest.mark.asyncio
async def test_retrieve_from_permitted_layer(
    access_service,
    provider,
):
    record = create_record()
    provider.records[record.memory_id] = record

    retrieved = await access_service.retrieve("memory-101")

    assert retrieved == record


@pytest.mark.asyncio
async def test_retrieve_from_forbidden_layer_is_rejected(
    access_service,
    provider,
):
    record = create_record(layer=MemoryLayer.CODEBASE)
    provider.records[record.memory_id] = record

    with pytest.raises(AgentError) as error:
        await access_service.retrieve("memory-101")

    assert error.value.category == AgentErrorCategory.PERMISSION


@pytest.mark.asyncio
async def test_retrieve_missing_memory_returns_none(
    access_service,
):
    result = await access_service.retrieve("missing-memory")

    assert result is None


@pytest.mark.asyncio
async def test_search_uses_permitted_layers(
    access_service,
    provider,
):
    project_record = create_record()
    execution_record = create_record(
        memory_id="memory-102",
        layer=MemoryLayer.EXECUTION,
    )
    codebase_record = create_record(
        memory_id="memory-103",
        layer=MemoryLayer.CODEBASE,
    )

    provider.records = {
        project_record.memory_id: project_record,
        execution_record.memory_id: execution_record,
        codebase_record.memory_id: codebase_record,
    }

    results = await access_service.search(
        MemoryQuery(
            project_id="project-101",
            query="PostgreSQL",
        )
    )

    assert len(results) == 2

    assert all(
        result.record.layer in (
            MemoryLayer.PROJECT,
            MemoryLayer.EXECUTION,
        )
        for result in results
    )


@pytest.mark.asyncio
async def test_search_forbidden_layer_is_rejected(
    access_service,
):
    with pytest.raises(AgentError):
        await access_service.search(
            MemoryQuery(
                project_id="project-101",
                query="PostgreSQL",
                layers=(MemoryLayer.CODEBASE,),
            )
        )


@pytest.mark.asyncio
async def test_search_cross_project_is_rejected(
    access_service,
):
    with pytest.raises(AgentError):
        await access_service.search(
            MemoryQuery(
                project_id="project-202",
                query="PostgreSQL",
            )
        )


@pytest.mark.asyncio
async def test_search_respects_max_retrieved_items(
    access_service,
    provider,
):
    for index in range(10):
        record = create_record(
            memory_id=f"memory-{index}",
            layer=MemoryLayer.PROJECT,
        )
        provider.records[record.memory_id] = record

    results = await access_service.search(
        MemoryQuery(
            project_id="project-101",
            query="PostgreSQL",
            limit=100,
        )
    )

    assert len(results) == 5


@pytest.mark.asyncio
async def test_unverified_memories_are_excluded(
    access_service,
    provider,
):
    verified = create_record(memory_id="verified")
    unverified = create_record(
        memory_id="unverified",
        verified=False,
    )

    provider.records = {
        verified.memory_id: verified,
        unverified.memory_id: unverified,
    }

    results = await access_service.search(
        MemoryQuery(
            project_id="project-101",
            query="PostgreSQL",
            include_unverified=True,
        )
    )

    assert len(results) == 1
    assert results[0].record.verified is True


@pytest.mark.asyncio
async def test_update_permitted_layer(
    access_service,
    provider,
):
    original = create_record(layer=MemoryLayer.EXECUTION)
    provider.records[original.memory_id] = original

    updated = original.model_copy(
        update={"content": "A verified test failure was resolved."}
    )

    result = await access_service.update(updated)

    assert result.content == "A verified test failure was resolved."


@pytest.mark.asyncio
async def test_update_forbidden_layer_is_rejected(
    access_service,
    provider,
):
    original = create_record(layer=MemoryLayer.PROJECT)
    provider.records[original.memory_id] = original

    updated = original.model_copy(
        update={"content": "Changed architecture decision."}
    )

    with pytest.raises(AgentError):
        await access_service.update(updated)


@pytest.mark.asyncio
async def test_update_cannot_change_memory_layer(
    access_service,
    provider,
):
    original = create_record(layer=MemoryLayer.EXECUTION)
    provider.records[original.memory_id] = original

    updated = original.model_copy(
        update={"layer": MemoryLayer.PROJECT}
    )

    with pytest.raises(AgentError):
        await access_service.update(updated)


def test_unknown_memory_namespace_is_rejected(provider):
    policy = AgentMemoryPolicy(
        readable_namespaces=("unknown_layer",),
    )

    with pytest.raises(ValueError):
        MemoryAccessService(
            provider=provider,
            project_id="project-101",
            policy=policy,
        )


@pytest.mark.asyncio
async def test_read_disabled_agent_cannot_search(provider):
    policy = AgentMemoryPolicy(
        read_enabled=False,
        write_enabled=True,
        writable_namespaces=("execution",),
    )

    service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=policy,
    )

    with pytest.raises(AgentError):
        await service.search(
            MemoryQuery(
                project_id="project-101",
                query="PostgreSQL",
            )
        )


@pytest.mark.asyncio
async def test_write_disabled_agent_cannot_store(provider):
    policy = AgentMemoryPolicy(
        read_enabled=True,
        write_enabled=False,
        readable_namespaces=("project",),
    )

    service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=policy,
    )

    with pytest.raises(AgentError):
        await service.store(
            create_record(layer=MemoryLayer.PROJECT)
        )

@pytest.mark.asyncio
async def test_codebase_search_returns_empty_when_no_active_revision(
    provider,
):
    service, revision_repository = create_revision_aware_service(
        provider,
        revisions=[None],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert results == ()
    assert provider.search_queries == []
    assert revision_repository.calls == 1

@pytest.mark.asyncio
async def test_codebase_search_returns_only_active_revision_memories(
    provider,
):
    current = create_codebase_record(
        memory_id="current-memory",
        revision="revision-2",
    )

    old = create_codebase_record(
        memory_id="old-memory",
        revision="revision-1",
    )

    stale = create_codebase_record(
        memory_id="stale-memory",
        revision="revision-2",
        is_stale=True,
    )

    provider.records = {
        current.memory_id: current,
        old.memory_id: old,
        stale.memory_id: stale,
    }

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "current-memory"
    assert results[0].record.repository_revision == "revision-2"
    assert results[0].record.is_stale is False

    assert provider.search_queries[0].repository_revision == "revision-2"

@pytest.mark.asyncio
async def test_codebase_search_excludes_stale_records(
    provider,
):
    stale = create_codebase_record(
        memory_id="stale-memory",
        revision="revision-2",
        is_stale=True,
    )

    provider.records[stale.memory_id] = stale

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert results == ()

@pytest.mark.asyncio
async def test_codebase_search_excludes_mismatched_revision(
    provider,
):
    old_record = create_codebase_record(
        memory_id="old-memory",
        revision="revision-1",
    )

    provider.records[old_record.memory_id] = old_record

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert results == ()

@pytest.mark.asyncio
async def test_codebase_search_retries_when_revision_changes(
    provider,
):
    old_record = create_codebase_record(
        memory_id="old-memory",
        revision="revision-1",
    )

    current_record = create_codebase_record(
        memory_id="current-memory",
        revision="revision-2",
    )

    provider.records = {
        old_record.memory_id: old_record,
        current_record.memory_id: current_record,
    }

    service, revision_repository = create_revision_aware_service(
        provider,
        revisions=[
            "revision-1",
            "revision-2",
            "revision-2",
            "revision-2",
        ],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "current-memory"

    assert [
        query.repository_revision
        for query in provider.search_queries
    ] == [
        "revision-1",
        "revision-2",
    ]

    assert revision_repository.calls == 4

@pytest.mark.asyncio
async def test_codebase_search_fails_when_revision_changes_repeatedly(
    provider,
):
    service, revision_repository = create_revision_aware_service(
        provider,
        revisions=[
            "revision-1",
            "revision-2",
            "revision-2",
            "revision-3",
        ],
    )

    with pytest.raises(
        RuntimeError,
        match="Repository revision changed repeatedly",
    ):
        await service.search(
            MemoryQuery(
                project_id="project-101",
                query="FastAPI",
                layers=(MemoryLayer.CODEBASE,),
            )
        )

    assert len(provider.search_queries) == 2
    assert revision_repository.calls == 4

@pytest.mark.asyncio
async def test_search_combines_project_and_revision_aware_codebase_memories(
    provider,
):
    project_record = create_record(
        memory_id="project-memory",
        layer=MemoryLayer.PROJECT,
    )

    codebase_record = create_codebase_record(
        memory_id="codebase-memory",
        revision="revision-2",
    )

    old_codebase_record = create_codebase_record(
        memory_id="old-codebase-memory",
        revision="revision-1",
    )

    provider.records = {
        project_record.memory_id: project_record,
        codebase_record.memory_id: codebase_record,
        old_codebase_record.memory_id: old_codebase_record,
    }

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(
                MemoryLayer.PROJECT,
                MemoryLayer.CODEBASE,
            ),
        )
    )

    result_ids = {
        result.record.memory_id
        for result in results
    }

    assert result_ids == {
        "project-memory",
        "codebase-memory",
    }

    assert len(provider.search_queries) == 2

    non_codebase_query = next(
        query
        for query in provider.search_queries
        if MemoryLayer.PROJECT in query.layers
    )

    codebase_query = next(
        query
        for query in provider.search_queries
        if MemoryLayer.CODEBASE in query.layers
    )

    assert non_codebase_query.repository_revision is None
    assert codebase_query.repository_revision == "revision-2"

@pytest.mark.asyncio
async def test_codebase_search_requires_revision_repository(
    provider,
):
    service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=create_revision_aware_policy(),
    )

    with pytest.raises(
        RuntimeError,
        match="Codebase retrieval requires repository revision tracking",
    ):
        await service.search(
            MemoryQuery(
                project_id="project-101",
                query="FastAPI",
                layers=(MemoryLayer.CODEBASE,),
            )
        )

    assert provider.search_queries == []


@pytest.mark.asyncio
async def test_project_search_snapshot_has_no_repository_revision(
    provider,
):
    service, _ = create_revision_aware_service(
        provider,
        revisions=[],
    )

    record = create_record(
        memory_id="project-memory",
        layer=MemoryLayer.PROJECT,
    )
    provider.records[record.memory_id] = record

    snapshot = await service.search_snapshot(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.PROJECT,),
        )
    )

    assert isinstance(snapshot, MemorySearchSnapshot)
    assert len(snapshot.results) == 1
    assert snapshot.results[0].record.memory_id == "project-memory"
    assert snapshot.repository_revision is None


@pytest.mark.asyncio
async def test_codebase_search_snapshot_contains_active_revision(
    provider,
):
    record = create_codebase_record(
        memory_id="codebase-memory",
        revision="revision-2",
    )
    provider.records[record.memory_id] = record

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    snapshot = await service.search_snapshot(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert len(snapshot.results) == 1
    assert snapshot.repository_revision == "revision-2"
    assert snapshot.results[0].record.repository_revision == (
        snapshot.repository_revision
    )


@pytest.mark.asyncio
async def test_search_snapshot_uses_revision_from_successful_retry(
    provider,
):
    old_record = create_codebase_record(
        memory_id="old-memory",
        revision="revision-1",
    )

    current_record = create_codebase_record(
        memory_id="current-memory",
        revision="revision-2",
    )

    provider.records = {
        old_record.memory_id: old_record,
        current_record.memory_id: current_record,
    }

    service, revision_repository = create_revision_aware_service(
        provider,
        revisions=[
            "revision-1",
            "revision-2",
            "revision-2",
            "revision-2",
        ],
    )

    snapshot = await service.search_snapshot(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert len(snapshot.results) == 1
    assert snapshot.results[0].record.memory_id == "current-memory"
    assert snapshot.repository_revision == "revision-2"
    assert revision_repository.calls == 4


@pytest.mark.asyncio
async def test_mixed_search_snapshot_preserves_codebase_revision(
    provider,
):
    project_record = create_record(
        memory_id="project-memory",
        layer=MemoryLayer.PROJECT,
    )

    codebase_record = create_codebase_record(
        memory_id="codebase-memory",
        revision="revision-2",
    )

    provider.records = {
        project_record.memory_id: project_record,
        codebase_record.memory_id: codebase_record,
    }

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    snapshot = await service.search_snapshot(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(
                MemoryLayer.PROJECT,
                MemoryLayer.CODEBASE,
            ),
        )
    )

    result_ids = {
        result.record.memory_id
        for result in snapshot.results
    }

    assert result_ids == {
        "project-memory",
        "codebase-memory",
    }
    assert snapshot.repository_revision == "revision-2"


@pytest.mark.asyncio
async def test_search_snapshot_without_active_revision(
    provider,
):
    service, revision_repository = create_revision_aware_service(
        provider,
        revisions=[None],
    )

    snapshot = await service.search_snapshot(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert snapshot.results == ()
    assert snapshot.repository_revision is None
    assert provider.search_queries == []
    assert revision_repository.calls == 1


@pytest.mark.asyncio
async def test_search_returns_results_from_snapshot(
    provider,
):
    record = create_codebase_record(
        memory_id="codebase-memory",
        revision="revision-2",
    )
    provider.records[record.memory_id] = record

    service, _ = create_revision_aware_service(
        provider,
        revisions=["revision-2"],
    )

    results = await service.search(
        MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        )
    )

    assert isinstance(results, tuple)
    assert len(results) == 1
    assert isinstance(results[0], MemorySearchResult)


