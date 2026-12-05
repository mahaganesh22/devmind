import pytest
from types import SimpleNamespace

from app.agents.base.agent_definition import AgentMemoryPolicy
from app.agents.base.base_memory.memory_access_service import (
    MemoryAccessService,
)
from app.agents.base.base_memory.memory_context import TokenCounter
from app.agents.base.base_memory.memory_context_builder import (
    MemoryContextBuilder,
)
from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
    MemoryRecord,
    MemorySearchResult,
)


class FakeTokenCounter(TokenCounter):
    def count_tokens(self, text: str) -> int:
        return len(text)


class FakeMemoryProvider(MemoryProvider):
    def __init__(self, records):
        self.records = {
            record.memory_id: record
            for record in records
        }

    async def store(self, record):
        self.records[record.memory_id] = record
        return record

    async def retrieve(self, memory_id, project_id):
        record = self.records.get(memory_id)

        if record is None or record.project_id != project_id:
            return None

        return record

    async def search(self, query):
        results = []

        for record in self.records.values():
            if record.project_id != query.project_id:
                continue

            if record.layer not in query.layers:
                continue

            if not query.include_unverified and not record.verified:
                continue

            results.append(
                MemorySearchResult(
                    record=record,
                    relevance_score=(
                        0.9 if record.memory_id == "memory-1"
                        else 0.7
                    ),
                )
            )

        return tuple(results[:query.limit])

    async def update(self, record):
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
    memory_id,
    content,
    layer=MemoryLayer.PROJECT,
):
    return MemoryRecord(
        memory_id=memory_id,
        project_id="project-101",
        layer=layer,
        content=content,
        provenance="Approved project document",
        verified=True,
        confidence=0.95,
    )


def create_builder(records):
    provider = FakeMemoryProvider(records)

    access_service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=AgentMemoryPolicy(
            read_enabled=True,
            write_enabled=False,
            readable_namespaces=("project", "execution"),
            writable_namespaces=(),
            max_retrieved_items=10,
        ),
    )

    return MemoryContextBuilder(
        memory_access=access_service,
        token_counter=FakeTokenCounter(),
    )


class FakeRevisionRepository:
    def __init__(self, revisions):
        self.revisions = list(revisions)

    async def get_active(self, project_id):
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


def create_revision_aware_builder(records, revisions):
    provider = FakeMemoryProvider(records)

    revision_repository = FakeRevisionRepository(revisions)

    access_service = MemoryAccessService(
        provider=provider,
        project_id="project-101",
        policy=AgentMemoryPolicy(
            read_enabled=True,
            write_enabled=False,
            readable_namespaces=(
                "project",
                "execution",
                "codebase",
            ),
            writable_namespaces=(),
            max_retrieved_items=10,
        ),
        revision_repository=revision_repository,
    )

    builder = MemoryContextBuilder(
        memory_access=access_service,
        token_counter=FakeTokenCounter(),
    )

    return builder, revision_repository


def create_codebase_record(memory_id, revision):
    record = create_record(
        memory_id=memory_id,
        content="The codebase uses FastAPI.",
        layer=MemoryLayer.CODEBASE,
    )

    return record.model_copy(
        update={
            "repository_revision": revision,
        }
    )


@pytest.mark.asyncio
async def test_build_context_from_memories():
    records = [
        create_record(
            "memory-1",
            "Authentication uses JWT.",
        ),
        create_record(
            "memory-2",
            "Database uses PostgreSQL.",
        ),
    ]

    builder = create_builder(records)

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="authentication",
        ),
        max_context_tokens=5000,
    )

    assert len(context.entries) == 2
    assert context.token_count > 0
    assert "Authentication uses JWT." in context.rendered_context


@pytest.mark.asyncio
async def test_results_are_ordered_by_relevance():
    records = [
        create_record("memory-2", "Second memory."),
        create_record("memory-1", "First memory."),
    ]

    builder = create_builder(records)

    context = await builder.build(
        MemoryQuery(
            project_id="project-101",
            query="memory",
        ),
        max_context_tokens=5000,
    )

    assert context.entries[0].relevance_score >= (
        context.entries[1].relevance_score
    )


@pytest.mark.asyncio
async def test_context_respects_token_budget():
    records = [
        create_record("memory-1", "A" * 100),
        create_record("memory-2", "B" * 100),
    ]

    builder = create_builder(records)

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="memory",
        ),
        max_context_tokens=250,
    )

    assert context.token_count <= 250
    assert context.omitted_count >= 1


@pytest.mark.asyncio
async def test_builder_can_skip_large_memory_and_include_smaller_one():
    records = [
        create_record("memory-1", "A" * 1000),
        create_record("memory-2", "Short memory."),
    ]

    builder = create_builder(records)

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="memory",
        ),
        max_context_tokens=500,
    )

    assert len(context.entries) == 1
    assert context.entries[0].record.memory_id == "memory-2"
    assert context.omitted_count == 1


@pytest.mark.asyncio
async def test_empty_results_return_empty_context():
    builder = create_builder([])

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="unknown",
        ),
        max_context_tokens=500,
    )

    assert context.entries == ()
    assert context.rendered_context == ""
    assert context.token_count == 0


@pytest.mark.asyncio
async def test_context_does_not_exceed_budget():
    records = [
        create_record(f"memory-{index}", "Project memory.")
        for index in range(5)
    ]

    builder = create_builder(records)

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="memory",
        ),
        max_context_tokens=300,
    )

    assert context.token_count <= 300


@pytest.mark.asyncio
async def test_invalid_token_budget_is_rejected():
    builder = create_builder([])

    with pytest.raises(ValueError):
        await builder.build(
            query=MemoryQuery(
                project_id="project-101",
                query="authentication",
            ),
            max_context_tokens=0,
        )


@pytest.mark.asyncio
async def test_context_contains_provenance():
    records = [
        create_record(
            "memory-1",
            "Authentication uses JWT.",
        ),
    ]

    builder = create_builder(records)

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="authentication",
        ),
        max_context_tokens=5000,
    )

    assert "Approved project document" in context.rendered_context


@pytest.mark.asyncio
async def test_context_preserves_codebase_repository_revision():
    record = create_codebase_record(
        "codebase-memory",
        "revision-2",
    )

    builder, _ = create_revision_aware_builder(
        [record],
        revisions=["revision-2"],
    )

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        ),
        max_context_tokens=5000,
    )

    assert len(context.entries) == 1
    assert context.repository_revision == "revision-2"


@pytest.mark.asyncio
async def test_project_context_has_no_repository_revision():
    record = create_record(
        "project-memory",
        "The project uses FastAPI.",
        layer=MemoryLayer.PROJECT,
    )

    builder, _ = create_revision_aware_builder(
        [record],
        revisions=[],
    )

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.PROJECT,),
        ),
        max_context_tokens=5000,
    )

    assert len(context.entries) == 1
    assert context.repository_revision is None


@pytest.mark.asyncio
async def test_mixed_context_preserves_codebase_revision():
    project_record = create_record(
        "project-memory",
        "The project uses FastAPI.",
        layer=MemoryLayer.PROJECT,
    )

    codebase_record = create_codebase_record(
        "codebase-memory",
        "revision-2",
    )

    builder, _ = create_revision_aware_builder(
        [project_record, codebase_record],
        revisions=["revision-2"],
    )

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(
                MemoryLayer.PROJECT,
                MemoryLayer.CODEBASE,
            ),
        ),
        max_context_tokens=5000,
    )

    result_ids = {
        entry.record.memory_id
        for entry in context.entries
    }

    assert result_ids == {
        "project-memory",
        "codebase-memory",
    }
    assert context.repository_revision == "revision-2"


@pytest.mark.asyncio
async def test_context_uses_revision_from_successful_retry():
    old_record = create_codebase_record(
        "old-memory",
        "revision-1",
    )

    current_record = create_codebase_record(
        "current-memory",
        "revision-2",
    )

    builder, revision_repository = create_revision_aware_builder(
        [old_record, current_record],
        revisions=[
            "revision-1",
            "revision-2",
            "revision-2",
            "revision-2",
        ],
    )

    context = await builder.build(
        query=MemoryQuery(
            project_id="project-101",
            query="FastAPI",
            layers=(MemoryLayer.CODEBASE,),
        ),
        max_context_tokens=5000,
    )

    assert len(context.entries) == 1
    assert context.entries[0].record.memory_id == "current-memory"
    assert context.repository_revision == "revision-2"
    assert revision_repository.revisions == ["revision-2"]