"""Feature-flagged AgentService entry point for the causal runtime."""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalRole,
    CausalTransitionController,
    PolicySnapshot,
    QueryRequest,
    QuerySnapshot,
    build_query_snapshot,
)
from xihevideo_causal_qa.runtime.definitions import (
    AgentDefinition,
    DefinitionContext,
    TOOL_ROLE_BY_NAME,
    resolve_agent_definition,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.query_engine import QueryEngine
from xihevideo_causal_qa.runtime.run import AgentRun
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ScopeContext,
    validate_revision_scope,
)


_DEFAULT_TOOLS = (
    "locate_video_candidates",
    "search_video_embeddings",
    "expand_similar_occurrences",
    "verify_video_candidate",
    "refine_span_boundary",
    "retrieve_causal_evidence",
    "search_temporal_evidence",
)
_DEFAULT_POLICY = {
    "policy_version": "policy-v1",
    "retrieval_profile_version": "retrieval-v1",
    "adaptive_candidate_policy_id": "adaptive-v1",
    "adaptive_candidate_policy_version": "1",
    "sufficiency_policy_version": "sufficiency-v1",
    "main_model_id": "agent-runtime",
    "main_model_version": "1",
}
_DEFAULT_BUDGET = {
    "model_turns": 32,
    "tokens": 16_384,
    "tool_calls": 32,
    "provider_cost": 32.0,
    "media_bytes": 64 * 1024 * 1024,
    "gpu_seconds": 120.0,
    "wall_time_ms": 120_000,
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _datetime(name: str, value: object) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        result = datetime.fromisoformat(value)
    else:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        )
    if result.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        )
    return result


def _as_tools(value: object) -> tuple[str, ...]:
    if value is None:
        return _DEFAULT_TOOLS
    if isinstance(value, str):
        values = (value,)
    else:
        try:
            values = tuple(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "allowed_tools must be a sequence",
            ) from exc
    result = tuple(dict.fromkeys(_text("allowed_tools", item) for item in values))
    if not result:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "allowed_tools must contain at least one tool",
        )
    return result


class AgentService:
    """Own identity reservation and the runtime feature-flag boundary."""

    def __init__(
        self,
        repository: Any,
        *,
        facade_invoker: Any | None = None,
        artifact_store: Any | None = None,
        runtime_enabled: bool = False,
        legacy_handler: Any | None = None,
        definition: AgentDefinition | Mapping[str, Any] | None = None,
        definition_registry: tuple[AgentDefinition, ...] = (),
        controller_factory: Any = CausalTransitionController,
        clock: Any | None = None,
        max_retries: int = 1,
        rollout_policy_provider: Any | None = None,
        query_config: Any | None = None,
    ) -> None:
        if not isinstance(runtime_enabled, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "runtime_enabled must be a boolean",
            )
        self.repository = repository
        self.facade_invoker = facade_invoker
        self.artifact_store = artifact_store
        self.runtime_enabled = runtime_enabled
        self.legacy_handler = legacy_handler
        self.definition = (
            AgentDefinition.from_mapping(definition)
            if isinstance(definition, Mapping)
            else definition
        )
        self.definition_registry = tuple(definition_registry)
        self.controller_factory = controller_factory
        self.clock = clock or getattr(repository, "_clock", _utc_now)
        self.max_retries = max_retries
        self.rollout_policy_provider = rollout_policy_provider
        self.query_config = query_config
        self._query_settings: dict[str, tuple[Any, Any]] = {}
        self._engines: dict[str, QueryEngine] = {}

        if self.runtime_enabled:
            if not callable(getattr(facade_invoker, "invoke", None)):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "runtime-enabled AgentService requires a FacadeInvoker",
                )
            if artifact_store is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "runtime-enabled AgentService requires an artifact store",
                )

    def start_run(
        self,
        request: QueryRequest | None = None,
        *,
        snapshot: QuerySnapshot | None = None,
        definition: AgentDefinition | Mapping[str, Any] | None = None,
        policy: PolicySnapshot | Mapping[str, Any] | None = None,
        request_id: str | None = None,
        idempotency_key: str | None = None,
        trace_id: str | None = None,
        allowed_tools: tuple[str, ...] | list[str] | None = None,
        definition_name: str = "video_qa_orchestrator",
        definition_version: str = "1.0.0",
        **values: Any,
    ) -> AgentRun | Any:
        """Start a runtime run or dispatch to the legacy handler when off."""

        if not self.runtime_enabled:
            return self._call_legacy(request, request_id=request_id, **values)

        if request is not None and snapshot is not None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "start_run accepts either request or snapshot, not both",
                details={"request": True, "snapshot": True},
            )

        resolved_request_id = request_id or (
            request.request_id if hasattr(request, "request_id") else None
        )
        if resolved_request_id is None:
            resolved_request_id = values.get("request_id")
        resolved_request_id = _text("request_id", resolved_request_id)

        # Reserve the durable identity before constructing a snapshot or run.
        identity = self.repository.reserve_run_identity(
            resolved_request_id,
            idempotency_key=idempotency_key,
        )
        # Reservation time is the stable origin for server-filled timestamps.
        # Reusing an idempotency key must rebuild the same frozen input rather
        # than drift with the wall clock between retries.
        now = identity.reserved_at

        scope, search_span, query_values = self._query_values(
            request=request,
            snapshot=snapshot,
            values=values,
        )
        selected_tools = _as_tools(
            allowed_tools
            if allowed_tools is not None
            else values.get("allowed_tools")
        )
        policy_snapshot = self._make_policy(
            policy,
            values,
            now=now,
            allowed_tools=selected_tools,
        )
        query_request = QueryRequest(
            run_id=identity.run_id,
            original_user_query_text=_text(
                "original_user_query_text",
                query_values["original_user_query_text"],
            ),
            optional_query_rewrites=tuple(query_values["optional_query_rewrites"]),
            scope=scope,
            search_span=search_span,
            media_fingerprint=_text(
                "media_fingerprint", query_values["media_fingerprint"]
            ),
            base_index_revision=_text(
                "base_index_revision", query_values["base_index_revision"]
            ),
            index_generations=tuple(query_values["index_generations"]),
            created_at=max(
                _datetime(
                    "created_at",
                    query_values.get("created_at") or now,
                ),
                identity.reserved_at,
            ),
        )
        frozen_snapshot = build_query_snapshot(query_request, policy_snapshot)
        if frozen_snapshot.created_at < identity.reserved_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "QuerySnapshot cannot precede run identity reservation",
            )

        resolved_definition = self._resolve_definition(
            definition=definition,
            name=definition_name,
            version=definition_version,
            scope=scope,
            allowed_tools=selected_tools,
            budget=policy_snapshot.budget,
        )
        validate_revision_scope(scope, resolved_definition.scope)

        existing = self._existing_run_for_identity(identity)
        if existing is not None:
            self._validate_idempotent_reuse(
                existing,
                identity=identity,
                snapshot=frozen_snapshot,
                definition=resolved_definition,
                trace_id=trace_id,
            )
            started = (
                self.repository.start_run(existing.run_id)
                if existing.status is ExecutionStatus.PENDING
                else existing
            )
            self._register_engine(
                started,
                frozen_snapshot,
                resolved_definition,
            )
            return started

        run = self.repository.create_run(
            frozen_snapshot,
            resolved_definition,
            identity,
            trace_id=trace_id,
        )
        started = self.repository.start_run(run.run_id)
        self._register_engine(started, frozen_snapshot, resolved_definition)
        return started

    def _register_engine(
        self,
        run: AgentRun,
        snapshot: QuerySnapshot,
        definition: AgentDefinition,
    ) -> None:
        if run.run_id in self._engines:
            return
        controller = self.controller_factory(
            snapshot,
            controller_id=f"controller-{run.run_id}",
            trace_id=run.trace_id,
            provenance=(
                "runtime:agent-service",
                f"query_snapshot:{snapshot.query_snapshot_id}",
            ),
        )
        self._engines[run.run_id] = QueryEngine(
            self.repository,
            self.facade_invoker,
            artifact_store=self.artifact_store,
            controller=controller,
            definition=definition,
            snapshot=snapshot,
            trace_id=run.trace_id,
            clock=self.clock,
            max_retries=self.max_retries,
        )
        if self.query_config is not None or self.rollout_policy_provider is not None:
            self._freeze_query_settings(run, snapshot)

    def _freeze_query_settings(self, run: AgentRun, snapshot: QuerySnapshot) -> None:
        from xihevideo_causal_qa.query.query_snapshot import QueryConfig
        from xihevideo_causal_qa.services.rollout_service import freeze_query_rollout

        self._query_settings[run.run_id] = freeze_query_rollout(
            self.repository.connection, run, snapshot,
            self.query_config if self.query_config is not None else QueryConfig(),
            self.rollout_policy_provider,
        )

    def run_query(self, run_id: str, context: Any, *, ports: Any | None = None) -> Any:
        """Execute the full query on the registered engine and its frozen rollout."""
        from dataclasses import replace
        from xihevideo_causal_qa.query.workflow import QueryPorts

        engine = self.query_engine(run_id)
        run = self.repository.get_run(run_id)
        if run_id not in self._query_settings:
            self._freeze_query_settings(run, engine.snapshot)
        config, rollout_context = self._query_settings[run_id]
        ports = ports or QueryPorts()
        if ports.legacy_handler is None and self.legacy_handler is not None:
            ports = replace(ports, legacy_handler=lambda request, _: self._call_legacy(
                request, request_id=run.request_id))
        return engine.run_query(context=context, config=config,
                                rollout_context=rollout_context, ports=ports)

    def _existing_run_for_identity(self, identity: Any) -> AgentRun | None:
        try:
            return self.repository.get_run(identity.run_id)
        except ContractError as exc:
            if exc.code is ErrorCode.CONTRACT_INVALID:
                return None
            raise

    @staticmethod
    def _validate_idempotent_reuse(
        existing: AgentRun,
        *,
        identity: Any,
        snapshot: QuerySnapshot,
        definition: AgentDefinition,
        trace_id: str | None,
    ) -> None:
        mismatches: dict[str, object] = {}
        if existing.request_id != identity.request_id:
            mismatches["request_id"] = {
                "existing": existing.request_id,
                "requested": identity.request_id,
            }
        if existing.idempotency_key != identity.idempotency_key:
            mismatches["idempotency_key"] = True
        if existing.query_snapshot_digest != snapshot.digest():
            mismatches["query_snapshot_digest"] = True
        if existing.input_digest != snapshot.digest():
            mismatches["input_digest"] = True
        if existing.definition_hash != definition.definition_hash:
            mismatches["definition_hash"] = True
        if trace_id is not None and trace_id != existing.trace_id:
            mismatches["trace_id"] = {
                "existing": existing.trace_id,
                "requested": trace_id,
            }
        if mismatches:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases a different immutable run input",
                details=mismatches,
            )

    def query_engine(self, run_id: str) -> QueryEngine:
        resolved = _text("run_id", run_id)
        try:
            return self._engines[resolved]
        except KeyError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "no QueryEngine is registered for the AgentRun",
                details={"run_id": resolved},
            ) from exc

    get_query_engine = query_engine

    def _call_legacy(
        self,
        request: QueryRequest | None,
        *,
        request_id: str | None,
        **values: Any,
    ) -> Any:
        if not callable(self.legacy_handler):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "runtime is disabled and no legacy_handler is configured",
            )
        kwargs = dict(values)
        if request is not None:
            kwargs.setdefault("request", request)
        if request_id is not None:
            kwargs.setdefault("request_id", request_id)
        try:
            signature = inspect.signature(self.legacy_handler)
        except (TypeError, ValueError):
            return self.legacy_handler(**kwargs)
        parameters = tuple(signature.parameters.values())
        if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters):
            return self.legacy_handler(**kwargs)
        accepted = {
            item.name
            for item in parameters
            if item.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        filtered = {key: value for key, value in kwargs.items() if key in accepted}
        if filtered:
            return self.legacy_handler(**filtered)
        if request is not None:
            return self.legacy_handler(request)
        if "query" in values:
            return self.legacy_handler(values["query"])
        return self.legacy_handler()

    def _query_values(
        self,
        *,
        request: QueryRequest | None,
        snapshot: QuerySnapshot | None,
        values: Mapping[str, Any],
    ) -> tuple[ScopeContext, GlobalTimeSpan, dict[str, Any]]:
        source: Any = request if request is not None else snapshot
        if source is not None and not isinstance(source, (QueryRequest, QuerySnapshot)):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "request must be a QueryRequest and snapshot must be a QuerySnapshot",
            )
        scope = values.get("scope", getattr(source, "scope", None))
        search_span = values.get("search_span", getattr(source, "search_span", None))
        if not isinstance(scope, ScopeContext):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "scope must be a typed ScopeContext")
        if not isinstance(search_span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "search_span must be a typed GlobalTimeSpan",
            )
        return scope, search_span, {
            "original_user_query_text": values.get(
                "original_user_query_text",
                getattr(source, "original_user_query_text", values.get("query")),
            ),
            "optional_query_rewrites": values.get(
                "optional_query_rewrites",
                getattr(source, "optional_query_rewrites", ()),
            ),
            "media_fingerprint": values.get(
                "media_fingerprint", getattr(source, "media_fingerprint", None)
            ),
            "base_index_revision": values.get(
                "base_index_revision", getattr(source, "base_index_revision", None)
            ),
            "index_generations": values.get(
                "index_generations", getattr(source, "index_generations", ())
            ),
            "created_at": values.get("created_at", getattr(source, "created_at", None)),
        }

    def _make_policy(
        self,
        policy: PolicySnapshot | Mapping[str, Any] | None,
        values: Mapping[str, Any],
        *,
        now: datetime,
        allowed_tools: tuple[str, ...],
    ) -> PolicySnapshot:
        if isinstance(policy, PolicySnapshot):
            return policy
        raw = dict(policy or {})
        for key, default in _DEFAULT_POLICY.items():
            raw.setdefault(key, values.get(key, default))
        raw.setdefault(
            "allowed_tools_digest",
            values.get("allowed_tools_digest", sha256_digest(allowed_tools)),
        )
        raw.setdefault(
            "deadline",
            values.get("deadline", now + timedelta(hours=1)),
        )
        raw_budget = raw.get("budget", values.get("budget"))
        if raw_budget is None:
            raw_budget = dict(_DEFAULT_BUDGET)
        elif not isinstance(raw_budget, Mapping):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "budget must be a mapping")
        else:
            raw_budget = {
                **_DEFAULT_BUDGET,
                **dict(raw_budget),
            }
        raw["budget"] = raw_budget
        raw["deadline"] = _datetime("deadline", raw["deadline"])
        return PolicySnapshot(**raw)

    def _resolve_definition(
        self,
        *,
        definition: AgentDefinition | Mapping[str, Any] | None,
        name: str,
        version: str,
        scope: ScopeContext,
        allowed_tools: tuple[str, ...],
        budget: Mapping[str, int | float],
    ) -> AgentDefinition:
        candidate = (
            AgentDefinition.from_mapping(definition)
            if isinstance(definition, Mapping)
            else definition
        ) or self.definition
        if candidate is not None:
            self._validate_definition_context(candidate, scope, allowed_tools, budget)
            return candidate
        roles = tuple(
            sorted(
                {
                    TOOL_ROLE_BY_NAME[tool]
                    for tool in allowed_tools
                    if tool in TOOL_ROLE_BY_NAME
                },
                key=lambda role: role.value,
            )
        )
        context = DefinitionContext(
            scope=scope,
            phase=CausalPhase.INTENT_READY,
            allowed_tools=allowed_tools,
            allowed_roles=roles,
            permission_policy_id="causal-read-only-v1",
            resource_budget=budget,
            current_depth=0,
            max_depth=2,
            definitions=self.definition_registry,
        )
        return resolve_agent_definition(name, version, context)

    @staticmethod
    def _validate_definition_context(
        definition: AgentDefinition,
        scope: ScopeContext,
        allowed_tools: tuple[str, ...],
        budget: Mapping[str, int | float],
    ) -> None:
        validate_revision_scope(scope, definition.scope)
        if not set(definition.tools).issubset(allowed_tools):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "AgentDefinition tools exceed the trusted tool allowlist",
            )
        for key, value in definition.resource_budget.items():
            if value > budget.get(key, 0):
                raise ContractError(
                    ErrorCode.DEFINITION_INVALID,
                    "AgentDefinition budget exceeds the query budget",
                    details={"resource": key},
                )

    def _now(self) -> datetime:
        value = self.clock()
        return _datetime("clock", value)


__all__ = ["AgentService"]
