from app.agents.base.agent_definition import AgentMemoryPolicy
from app.agents.base.agent_errors import (
    AgentError,
    AgentErrorCategory,
    AgentErrorDetails
)
from app.agents.base.base_memory.memory_provider import (
    MemoryLayer,
    MemoryProvider,
    MemoryQuery,
    MemoryRecord,
    MemorySearchResult,
    MemorySearchSnapshot
)
from app.agents.base.base_memory.repository_revision_service import RepositoryRevisionRepository


class MemoryAccessService:
    """
    Enforces agent-specific memory permissions before
    delegating operations to the memory provider.
    """

    def __init__(
        self,
        provider: MemoryProvider,
        project_id: str,
        policy: AgentMemoryPolicy,
        revision_repository: RepositoryRevisionRepository | None = None
    ) -> None:
        self._provider = provider
        self._project_id = project_id
        self._policy = policy
        self._revision_repository = revision_repository

        valid_namespaces = {layer.value for layer in MemoryLayer}

        configured_namespaces = (
            set(policy.readable_namespaces)
            | set(policy.writable_namespaces)
        )

        unknown_namespaces = configured_namespaces - valid_namespaces

        if unknown_namespaces:
            raise ValueError(
                f"Unknown memory namespaces: {sorted(unknown_namespaces)}"
            )

    def _deny(self, message: str) -> None:
        raise AgentError(
            AgentErrorDetails(
                code="MEMORY_ACCESS_DENIED",
                category=AgentErrorCategory.PERMISSION,
                message=message,
                retryable=False,
                stage="memory_access",
            )
        )

    def _check_project(self, project_id: str) -> None:
        if project_id != self._project_id:
            self._deny(
                "Memory access is not permitted for this project."
            )

    def _check_read_permission(self, layer: MemoryLayer) -> None:
        if not self._policy.read_enabled:
            self._deny("Memory reading is disabled for this agent.")

        if layer.value not in self._policy.readable_namespaces:
            self._deny(
                f"Reading the '{layer.value}' memory layer is not permitted."
            )

    def _check_write_permission(self, layer: MemoryLayer) -> None:
        if not self._policy.write_enabled:
            self._deny("Memory writing is disabled for this agent.")

        if layer.value not in self._policy.writable_namespaces:
            self._deny(
                f"Writing to the '{layer.value}' memory layer is not permitted."
            )

    async def store(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        self._check_project(record.project_id)
        self._check_write_permission(record.layer)

        return await self._provider.store(record)

    async def retrieve(
        self,
        memory_id: str,
    ) -> MemoryRecord | None:
        if not self._policy.read_enabled:
            self._deny("Memory reading is disabled for this agent.")

        record = await self._provider.retrieve(
            memory_id=memory_id,
            project_id=self._project_id,
        )

        if record is None:
            return None

        self._check_read_permission(record.layer)

        return record


    async def search(
        self,
        query: MemoryQuery,
    ) -> tuple[MemorySearchResult, ...]:
        """
        Backward-compatible search interface.

        Existing callers receive only the search results.
        """
        snapshot = await self.search_snapshot(query)
        return snapshot.results

    
    async def search_snapshot(
        self,
        query: MemoryQuery,
    ) -> MemorySearchSnapshot:

        self._check_project(query.project_id)

        if not self._policy.read_enabled:
            self._deny("Memory reading is disabled for this agent.")

        allowed_layers = {
            MemoryLayer(namespace)
            for namespace in self._policy.readable_namespaces
        }

        if query.layers:
            requested_layers = set(query.layers)

            if not requested_layers.issubset(allowed_layers):
                self._deny(
                    "The requested memory layers are not permitted."
                )

            effective_layers = tuple(query.layers)
        else:
            effective_layers = tuple(
                layer for layer in MemoryLayer
                if layer in allowed_layers
            )

        if not effective_layers:
            return ()

        effective_limit = min(
            query.limit,
            self._policy.max_retrieved_items,
        )

        # Handle a policy that allows zero retrieved memories.
        if effective_limit == 0:
            return MemorySearchSnapshot()

        effective_query = query.model_copy(
            update={
                "layers": effective_layers,
                "limit": effective_limit,
                "include_unverified": False,
            }
        )

        results = []
        repository_revision = None

        # Retrieve non-codebase memories normally.
        non_codebase_layers = tuple(
            layer for layer in effective_layers
            if layer != MemoryLayer.CODEBASE
        )

        if non_codebase_layers:
            non_codebase_query = effective_query.model_copy(
                update={
                    "layers": non_codebase_layers,
                    "repository_revision": None,
                }
            )

            non_codebase_results = await self._provider.search(
                non_codebase_query
            )

            results.extend(non_codebase_results)

        # Retrieve codebase memories using the active repository revision.
        if MemoryLayer.CODEBASE in effective_layers:
            codebase_query = effective_query.model_copy(
                update={
                    "layers": (MemoryLayer.CODEBASE,),
                }
            )

            (
                codebase_results, 
                repository_revision
            ) = await self._search_codebase_with_revision(
                codebase_query
            )

            results.extend(codebase_results)

        # Merge results from both retrieval paths.
        results.sort(
            key=lambda item: item.relevance_score,
            reverse=True,
        )

        return MemorySearchSnapshot(
            results=tuple(results[:effective_limit]),
            repository_revision=repository_revision
        )


    async def update(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        self._check_project(record.project_id)

        existing = await self._provider.retrieve(
            memory_id=record.memory_id,
            project_id=self._project_id,
        )

        if existing is None:
            raise ValueError("Memory record does not exist.")

        if existing.layer != record.layer:
            self._deny(
                "Changing a memory record's layer is not permitted."
            )

        self._check_write_permission(existing.layer)

        return await self._provider.update(record)

    def validate_project_scope(self, project_id: str) -> None:
        if (project_id != self._project_id):
            raise ValueError(
                "Candidate project does not match the authorized project."
            )

    
    async def _search_codebase_with_revision(
        self,
        query: MemoryQuery,
    ) -> tuple[tuple[MemorySearchResult, ...], str | None]:
        
        if self._revision_repository is None:
            raise RuntimeError(
                "Codebase retrieval requires repository revision tracking."
            )

        # Retry once if the active revision changes during retrieval.
        for attempt in range(2):
            active = await self._revision_repository.get_active(
                self._project_id
            )

            if active is None:
                return ((), None)

            revision_query = query.model_copy(
                update={
                    "repository_revision": active.revision,
                    "layers": (MemoryLayer.CODEBASE,),
                }
            )

            results = await self._provider.search(revision_query)

            # Defense in depth: never expose stale or mismatched records.
            valid_results = tuple(
                result
                for result in results
                if (
                    not result.record.is_stale
                    and result.record.repository_revision == active.revision
                    and result.record.project_id == self._project_id
                    and result.record.layer == MemoryLayer.CODEBASE
                )
            )

            latest = await self._revision_repository.get_active(
                self._project_id
            )

            if latest is None:
                return ((), None)

            if latest.revision == active.revision:
                return valid_results, active.revision

            # The active revision changed while searching.
            # Retry using the newer revision.
            if attempt == 1:
                raise RuntimeError(
                    "Repository revision changed repeatedly during memory retrieval."
                )

        return ((), None)
