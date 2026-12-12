"""因果问答 runtime 的 AgentService 入口。

本模块负责启动一次 AgentRun、冻结查询输入、解析 AgentDefinition，
并把运行绑定到 QueryEngine。runtime 未开启时，则兼容旧的处理器入口。
"""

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
    BUILTIN_AGENT_DEFINITION_VERSION,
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


# 未显式指定时，runtime 允许使用的默认因果工具集合。
_DEFAULT_TOOLS = (
    "locate_video_candidates",
    "search_video_embeddings",
    "expand_similar_occurrences",
    "verify_video_candidate",
    "verify_video_candidates",
    "refine_span_boundary",
    "retrieve_causal_evidence",
    "search_temporal_evidence",
)
# 查询策略的默认版本信息；最终会冻结到 PolicySnapshot。
_DEFAULT_POLICY = {
    "policy_version": "policy-v1",
    "retrieval_profile_version": "retrieval-v1",
    "adaptive_candidate_policy_id": "adaptive-v1",
    "adaptive_candidate_policy_version": "1",
    "sufficiency_policy_version": "sufficiency-v1",
    "main_model_id": "agent-runtime",
    "main_model_version": "1",
}
# 查询级资源预算，AgentDefinition 的预算不能超过这些上限。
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
    """返回当前 UTC 时间，作为默认时钟实现。"""
    return datetime.now(timezone.utc)


def _text(name: str, value: object) -> str:
    """校验并返回非空文本，统一清理首尾空白。"""
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _datetime(name: str, value: object) -> datetime:
    """把 datetime 或 ISO 字符串转换为带时区的 datetime。"""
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
    """把工具配置规范化为去重后的不可变工具名称元组。"""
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
    """管理 AgentRun 创建，并控制 runtime 与旧逻辑之间的切换边界。"""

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
        # runtime 开启后，必须具备 facade invoker 和 artifact store，
        # 这样后续 QueryEngine 才能执行工具并保存观察结果。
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
        # 每个运行只注册一个 QueryEngine，避免同一 run 在内存中出现多个控制器。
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
        definition_version: str = BUILTIN_AGENT_DEFINITION_VERSION,
        **values: Any,
    ) -> AgentRun | Any:
        """启动 runtime 运行，或在关闭 runtime 时转交旧处理器。"""

        if not self.runtime_enabled:
            # 灰度切换期间可以关闭 runtime，让调用继续走旧实现。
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

        # 在构造快照和 AgentRun 之前先预留持久化身份，保证重试时 run_id 稳定。
        identity = self.repository.reserve_run_identity(
            resolved_request_id,
            idempotency_key=idempotency_key,
        )
        # 预留时间作为服务端补全时间字段的稳定起点。
        # 复用幂等键时必须重建同一份冻结输入，不能因墙上时钟变化而产生差异。
        now = identity.reserved_at

        # 从 request、snapshot 或散装参数中提取并校验查询的 scope 和时间范围。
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
        # 将传入策略与默认策略、默认预算合并，随后冻结成 PolicySnapshot。
        policy_snapshot = self._make_policy(
            policy,
            values,
            now=now,
            allowed_tools=selected_tools,
        )
        # 把本次运行的身份、用户问题、视频 scope、索引版本和时间范围组装起来。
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
        # QuerySnapshot 是后续运行的不可变输入边界，digest 会绑定全部字段。
        frozen_snapshot = build_query_snapshot(query_request, policy_snapshot)
        if frozen_snapshot.created_at < identity.reserved_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "QuerySnapshot cannot precede run identity reservation",
            )

        # 选择调用方提供的、服务默认的，或注册表中解析出的 AgentDefinition。
        resolved_definition = self._resolve_definition(
            definition=definition,
            name=definition_name,
            version=definition_version,
            scope=scope,
            allowed_tools=selected_tools,
            budget=policy_snapshot.budget,
        )
        # Agent 定义必须和本次查询使用同一视频 revision，禁止跨 scope 执行。
        validate_revision_scope(scope, resolved_definition.scope)

        # 幂等重试时查找之前已经创建的同一运行。
        existing = self._existing_run_for_identity(identity)
        if existing is not None:
            # 复用前重新核对不可变输入；同一个幂等键不能代表另一份请求。
            self._validate_idempotent_reuse(
                existing,
                identity=identity,
                snapshot=frozen_snapshot,
                definition=resolved_definition,
                trace_id=trace_id,
            )
            started = (
                # 如果旧运行尚未启动，则补充执行 pending -> running 的生命周期转换。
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

        # 首次请求：持久化 PENDING AgentRun，再正式启动为 RUNNING。
        run = self.repository.create_run(
            frozen_snapshot,
            resolved_definition,
            identity,
            trace_id=trace_id,
        )
        started = self.repository.start_run(run.run_id)
        # 为该运行创建唯一的 controller 和 QueryEngine，供后续逐步执行。
        self._register_engine(started, frozen_snapshot, resolved_definition)
        return started

    def _register_engine(
        self,
        run: AgentRun,
        snapshot: QuerySnapshot,
        definition: AgentDefinition,
    ) -> None:
        if run.run_id in self._engines:
            # 同一个 run 已有控制器时直接复用，保证状态机实例唯一。
            return
        # Controller 负责因果阶段转换；QueryEngine 负责执行实际工具调用。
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
        """按已预留身份查找已有运行；不存在时返回 None。"""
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
        """确认幂等重试仍然指向完全相同的不可变运行输入。"""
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
            # 同一个幂等键不能被用于另一份请求或另一套 Agent 配置。
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases a different immutable run input",
                details=mismatches,
            )

    def query_engine(self, run_id: str) -> QueryEngine:
        """获取已经注册的 QueryEngine，供调用方提交后续单步动作。"""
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
        """在 runtime 关闭时，按旧处理器支持的签名转发请求。"""
        if not callable(self.legacy_handler):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "runtime is disabled and no legacy_handler is configured",
            )
        kwargs = dict(values)
        # 同时保留结构化 request 和 request_id，兼容旧处理器的不同参数形式。
        if request is not None:
            kwargs.setdefault("request", request)
        if request_id is not None:
            kwargs.setdefault("request_id", request_id)
        try:
            signature = inspect.signature(self.legacy_handler)
        except (TypeError, ValueError):
            # 无法反射签名时，直接传递全部关键字参数。
            return self.legacy_handler(**kwargs)
        parameters = tuple(signature.parameters.values())
        if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters):
            # 旧处理器接受 **kwargs，可以直接转发所有参数。
            return self.legacy_handler(**kwargs)
        accepted = {
            item.name
            for item in parameters
            if item.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        filtered = {key: value for key, value in kwargs.items() if key in accepted}
        if filtered:
            # 普通旧处理器只接收其签名中声明的参数。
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
        """从结构化请求或散装参数中提取启动运行所需的查询字段。"""
        source: Any = request if request is not None else snapshot
        if source is not None and not isinstance(source, (QueryRequest, QuerySnapshot)):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "request must be a QueryRequest and snapshot must be a QuerySnapshot",
            )
        # 显式传入的 values 优先于 request 或 snapshot 中的同名字段。
        scope = values.get("scope", getattr(source, "scope", None))
        search_span = values.get("search_span", getattr(source, "search_span", None))
        if not isinstance(scope, ScopeContext):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "scope must be a typed ScopeContext")
        if not isinstance(search_span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "search_span must be a typed GlobalTimeSpan",
            )
        # 返回统一字段字典，后续由 start_run 构造强类型 QueryRequest。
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
        """合并策略默认值并生成本次查询的冻结 PolicySnapshot。"""
        if isinstance(policy, PolicySnapshot):
            # 已经是强类型快照时直接复用，避免重复解释配置。
            return policy
        raw = dict(policy or {})
        for key, default in _DEFAULT_POLICY.items():
            raw.setdefault(key, values.get(key, default))
        raw.setdefault(
            "allowed_tools_digest",
            # 工具白名单摘要也纳入策略，防止重试时静默改变能力范围。
            values.get("allowed_tools_digest", sha256_digest(allowed_tools)),
        )
        raw.setdefault(
            "deadline",
            values.get("deadline", now + timedelta(hours=1)),
        )
        raw_budget = raw.get("budget", values.get("budget"))
        if raw_budget is None:
            # 未指定预算时使用运行时的默认资源上限。
            raw_budget = dict(_DEFAULT_BUDGET)
        elif not isinstance(raw_budget, Mapping):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "budget must be a mapping")
        else:
            # 自定义预算只覆盖指定项，其余资源继续使用默认上限。
            raw_budget = {
                **_DEFAULT_BUDGET,
                **dict(raw_budget),
            }
        raw["budget"] = raw_budget
        raw["deadline"] = _datetime("deadline", raw["deadline"])
        # PolicySnapshot 的构造函数会继续完成字段类型和内容一致性校验。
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
        """解析并校验本次运行使用的 AgentDefinition。"""
        candidate = (
            AgentDefinition.from_mapping(definition)
            if isinstance(definition, Mapping)
            else definition
        ) or self.definition
        if candidate is not None:
            # 显式传入或服务默认定义必须经过当前查询上下文校验。
            self._validate_definition_context(candidate, scope, allowed_tools, budget)
            return candidate
        # 没有显式定义时，根据工具白名单推导允许的角色集合。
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
        # 从注册表中按名称和版本解析经过批准的定义。
        return resolve_agent_definition(name, version, context)

    @staticmethod
    def _validate_definition_context(
        definition: AgentDefinition,
        scope: ScopeContext,
        allowed_tools: tuple[str, ...],
        budget: Mapping[str, int | float],
    ) -> None:
        """确保 Agent 定义不越过查询 scope、工具白名单和资源预算。"""
        # 定义必须绑定到同一个租户、组织、视频和 revision。
        validate_revision_scope(scope, definition.scope)
        if not set(definition.tools).issubset(allowed_tools):
            # Agent 不能获得查询调用方没有授予的额外工具。
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "AgentDefinition tools exceed the trusted tool allowlist",
            )
        for key, value in definition.resource_budget.items():
            # Agent 自身预算必须小于等于本次查询的总预算。
            if value > budget.get(key, 0):
                raise ContractError(
                    ErrorCode.DEFINITION_INVALID,
                    "AgentDefinition budget exceeds the query budget",
                    details={"resource": key},
                )

    def _now(self) -> datetime:
        """读取服务时钟并确保得到带时区的时间。"""
        value = self.clock()
        return _datetime("clock", value)


__all__ = ["AgentService"]
