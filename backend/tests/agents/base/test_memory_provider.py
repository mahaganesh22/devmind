from datetime import datetime, timezone

import pytest
from pydantic import ValidationError, field_validator

from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
    MemoryRecord,
    MemorySearchResult,
)


def create_memory():
    return MemoryRecord(
        memory_id="memory-101",
        project_id="project-101",
        layer=MemoryLayer.PROJECT,
        content="The project uses FastAPI and PostgreSQL.",
        provenance="Approved architecture document",
        verified=True,
        confidence=0.99,
        source_refs=(),
        tags=("backend", "database"),
    )


class FakeMemoryProvider(MemoryProvider):
    def __init__(self):
        self.records = {}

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

        for record in self.records.values():
            if record.project_id != query.project_id:
                continue

            if query.layers and record.layer not in query.layers:
                continue

            if not query.include_unverified and not record.verified:
                continue

            if query.query.lower() in record.content.lower():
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

        existing = self.records[record.memory_id]

        if existing.project_id != record.project_id:
            raise ValueError("Project ownership cannot be changed.")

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


def test_create_memory_record():
    record = create_memory()

    assert record.memory_id == "memory-101"
    assert record.layer == MemoryLayer.PROJECT
    assert record.verified is True


def test_memory_confidence_must_be_between_zero_and_one():
    with pytest.raises(ValidationError):
        MemoryRecord(
            memory_id="memory-101",
            project_id="project-101",
            layer=MemoryLayer.PROJECT,
            content="Some knowledge.",
            provenance="Test",
            confidence=1.5,
        )


def test_memory_requires_provenance():
    with pytest.raises(ValidationError):
        MemoryRecord(
            memory_id="memory-101",
            project_id="project-101",
            layer=MemoryLayer.PROJECT,
            content="Some knowledge.",
            provenance="",
        )


def test_memory_query_defaults():
    query = MemoryQuery(
        project_id="project-101",
        query="authentication",
    )

    assert query.limit == 10
    assert query.include_unverified is False


def test_memory_query_rejects_invalid_limit():
    with pytest.raises(ValidationError):
        MemoryQuery(
            project_id="project-101",
            query="authentication",
            limit=0,
        )


def test_memory_search_result():
    result = MemorySearchResult(
        record=create_memory(),
        relevance_score=0.95,
    )

    assert result.relevance_score == 0.95


def test_memory_search_result_rejects_invalid_score():
    with pytest.raises(ValidationError):
        MemorySearchResult(
            record=create_memory(),
            relevance_score=1.5,
        )


def test_memory_record_is_immutable():
    record = create_memory()

    with pytest.raises(ValidationError):
        record.content = "Changed content."


def test_memory_timestamps_are_timezone_aware():
    with pytest.raises(ValidationError):
        MemoryRecord(
            memory_id="memory-101",
            project_id="project-101",
            layer=MemoryLayer.PROJECT,
            content="Some knowledge.",
            provenance="Test",
            created_at=datetime.now(),
        )


@pytest.mark.asyncio
async def test_store_and_retrieve_memory():
    provider = FakeMemoryProvider()
    record = create_memory()

    await provider.store(record)

    retrieved = await provider.retrieve(
        "memory-101",
        "project-101",
    )

    assert retrieved == record


@pytest.mark.asyncio
async def test_retrieve_does_not_cross_project_boundaries():
    provider = FakeMemoryProvider()

    await provider.store(create_memory())

    retrieved = await provider.retrieve(
        "memory-101",
        "another-project",
    )

    assert retrieved is None


@pytest.mark.asyncio
async def test_search_memories():
    provider = FakeMemoryProvider()

    await provider.store(create_memory())

    results = await provider.search(
        MemoryQuery(
            project_id="project-101",
            query="PostgreSQL",
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "memory-101"


@pytest.mark.asyncio
async def test_update_memory():
    provider = FakeMemoryProvider()
    record = create_memory()

    await provider.store(record)

    updated = record.model_copy(
        update={"content": "The project uses PostgreSQL."}
    )

    await provider.update(updated)

    retrieved = await provider.retrieve(
        "memory-101",
        "project-101",
    )

    assert retrieved.content == "The project uses PostgreSQL."


def test_memory_provider_is_abstract():
    with pytest.raises(TypeError):
        MemoryProvider()