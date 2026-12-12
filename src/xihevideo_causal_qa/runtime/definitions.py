from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, NoReturn

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalRole,
    resolve_canonical_tool_name,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    ScopeContext,
    validate_revision_scope,
)


AGENT_DEFINITION_SCHEMA_VERSION = "1.0.0"
# Batch verification extends the immutable default grant. A new version allows
# it to coexist with recorded 1.0.0 definitions without rewriting run history.
BUILTIN_AGENT_DEFINITION_VERSION = "1.1.0"
LEGACY_AGENT_DEFINITION_VERSION = "legacy-v1"


class AgentOutputKind(str, Enum):
    OBSERVATION = "observation"
    EVIDENCE_PROPOSAL = "evidence_proposal"


class AgentPermissionMode(str, Enum):
    READ_ONLY = "read_only"


CONTROLLER_ONLY_TOOL_NAMES = frozenset({"check_causal_sufficiency"})
CONTROLLER_ONLY_ROLES = frozenset({CausalRole.SUFFICIENCY})


TOOL_ROLE_BY_NAME: Mapping[str, CausalRole] = MappingProxyType(
    {
        "locate_video_candidates": CausalRole.LOCALIZATION,
        "search_video_embeddings": CausalRole.RETRIEVAL,
        "expand_similar_occurrences": CausalRole.RETRIEVAL,
        "verify_video_candidate": CausalRole.VERIFICATION,
        "verify_video_candidates": CausalRole.VERIFICATION,
        "refine_span_boundary": CausalRole.BOUNDARY_REFINEMENT,
        "retrieve_causal_evidence": CausalRole.CAUSAL_EVIDENCE,
        "search_temporal_evidence": CausalRole.CAUSAL_EVIDENCE,
    }
)

LEGACY_AGENT_NAME_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "video-review-subagent": "video-review",
        "audio-evidence-subagent": "audio-evidence",
        "report-subagent": "general-purpose",
        "task": "general-purpose",
    }
)

RESOURCE_BUDGET_KEYS = frozenset(
    {
        "model_turns",
        "tokens",
        "tool_calls",
        "provider_cost",
        "media_bytes",
        "gpu_seconds",
        "wall_time_ms",
    }
)

LEGACY_AGENT_COMPATIBILITY_MATRIX: Mapping[str, Mapping[str, object]] = freeze_value(
    {
        "general-purpose": {
            "legacy_tools": None,
            "legacy_disallowed_tools": ("agent", "create_event"),
            "canonical_tools": (
                "locate_video_candidates",
                "retrieve_causal_evidence",
            ),
            "canonical_roles": ("localization", "causal_evidence"),
            "max_turns": 100,
        },
        "video-review": {
            "legacy_tools": (
                "get_video_metadata",
                "search_events",
                "get_evidence",
                "extract_frames",
                "recognize_video_actions",
                "recognize_ocr",
                "crop_clip",
                "vlm_analyze_clip",
                "rule_evaluate",
            ),
            "legacy_disallowed_tools": ("agent", "create_event"),
            "canonical_tools": (
                "locate_video_candidates",
                "refine_span_boundary",
                "verify_video_candidate",
            ),
            "canonical_roles": (
                "localization",
                "boundary_refinement",
                "verification",
            ),
            "max_turns": 100,
        },
        "audio-evidence": {
            "legacy_tools": (
                "get_video_metadata",
                "extract_audio",
                "transcribe_audio",
                "detect_keywords",
                "detect_sound_events",
                "audio_visual_fusion",
                "search_events",
                "get_evidence",
            ),
            "legacy_disallowed_tools": ("agent", "create_event"),
            "canonical_tools": (
                "locate_video_candidates",
                "retrieve_causal_evidence",
            ),
            "canonical_roles": ("localization", "causal_evidence"),
            "max_turns": 60,
        },
        "verification": {
            "legacy_tools": (
                "get_video_metadata",
                "search_events",
                "get_evidence",
                "recognize_video_actions",
                "crop_clip",
                "vlm_analyze_clip",
                "rule_evaluate",
            ),
            "legacy_disallowed_tools": ("agent", "create_event"),
            "canonical_tools": ("verify_video_candidate",),
            "canonical_roles": ("verification",),
            "max_turns": 80,
        },
        "plan": {
            "legacy_tools": (
                "get_video_metadata",
                "search_events",
                "get_evidence",
            ),
            "legacy_disallowed_tools": (
                "agent",
                "create_event",
                "vlm_analyze_clip",
            ),
            "canonical_tools": ("locate_video_candidates",),
            "canonical_roles": ("localization",),
            "max_turns": 30,
        },
        "explore": {
            "legacy_tools": (
                "get_video_metadata",
                "search_events",
                "get_evidence",
                "recognize_ocr",
            ),
            "legacy_disallowed_tools": ("agent", "create_event"),
            "canonical_tools": ("locate_video_candidates",),
            "canonical_roles": ("localization",),
            "max_turns": 50,
        },
    }
)

_DEFINITION_VALUE_FIELDS = (
    "name",
    "version",
    "description",
    "model_id",
    "model_version",
    "tools",
    "disallowed_tools",
    "allowed_roles",
    "allowed_phases",
    "scope",
    "permission_policy_id",
    "permissions",
    "resource_budget",
    "max_turns",
    "max_depth",
    "timeout_ms",
    "token_budget",
    "can_spawn_child",
    "output_kind",
    "is_child",
    "provenance",
)


def _definition_error(
    message: str,
    *,
    details: Mapping[str, Any] | None = None,
) -> NoReturn:
    raise ContractError(ErrorCode.DEFINITION_INVALID, message, details=details)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        _definition_error(
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        _definition_error(
            f"{name} must be a boolean",
            details={"field": name},
        )
    return value


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _definition_error(
            f"{name} must be an integer greater than or equal to {minimum}",
            details={"field": name, "value": value},
        )
    return value


def _normalize_agent_name(value: object) -> str:
    name = _require_text("name", value).lower()
    legacy_name = name.replace("_", "-")
    return LEGACY_AGENT_NAME_ALIASES.get(
        name,
        LEGACY_AGENT_NAME_ALIASES.get(legacy_name, name),
    )


def _as_items(name: str, values: object, *, required: bool) -> tuple[object, ...]:
    if values is None:
        _definition_error(
            f"{name} must be an explicit sequence",
            details={"field": name},
        )
    if isinstance(values, str):
        items = (values,)
    else:
        try:
            items = tuple(values)  # type: ignore[arg-type]
        except TypeError:
            _definition_error(
                f"{name} must be a sequence",
                details={"field": name},
            )
    if required and not items:
        _definition_error(
            f"{name} must contain at least one value",
            details={"field": name},
        )
    return items


def _canonical_tool(name: object, *, field: str) -> str:
    tool_name = _require_text(field, name)
    if tool_name == "*":
        _definition_error(
            "wildcard tool grants are forbidden",
            details={"field": field, "tool": tool_name},
        )
    try:
        canonical = resolve_canonical_tool_name(tool_name)
    except (ContractError, ValueError) as exc:
        _definition_error(
            "agent definitions may reference only frozen canonical tools or aliases",
            details={"field": field, "tool": tool_name},
        )
    if canonical in CONTROLLER_ONLY_TOOL_NAMES:
        _definition_error(
            "controller-only tools cannot be granted to agents",
            details={"field": field, "tool": canonical},
        )
    if canonical not in TOOL_ROLE_BY_NAME:
        _definition_error(
            "canonical tool is missing a frozen causal role",
            details={"field": field, "tool": canonical},
        )
    return canonical


def _normalize_tools(name: str, values: object) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                _canonical_tool(item, field=name)
                for item in _as_items(name, values, required=False)
            }
        )
    )


def _normalize_roles(values: object) -> tuple[CausalRole, ...]:
    roles: set[CausalRole] = set()
    for value in _as_items("allowed_roles", values, required=False):
        try:
            role = CausalRole(value)
        except (TypeError, ValueError):
            _definition_error(
                "allowed_roles contains an unknown causal role",
                details={"role": value},
            )
        if role in CONTROLLER_ONLY_ROLES:
            _definition_error(
                "controller-only roles cannot be granted to agents",
                details={"role": role.value},
            )
        roles.add(role)
    return tuple(sorted(roles, key=lambda role: role.value))


def _normalize_phases(values: object) -> tuple[CausalPhase, ...]:
    phases: set[CausalPhase] = set()
    for value in _as_items("allowed_phases", values, required=True):
        try:
            phases.add(CausalPhase(value))
        except (TypeError, ValueError):
            _definition_error(
                "allowed_phases contains an unknown causal phase",
                details={"phase": value},
            )
    return tuple(sorted(phases, key=lambda phase: phase.value))


def _freeze_budget(values: object) -> Mapping[str, int | float]:
    if not isinstance(values, Mapping):
        _definition_error("resource_budget must be a mapping")
    normalized: dict[str, int | float] = {
        key: 0 for key in sorted(RESOURCE_BUDGET_KEYS)
    }
    for raw_key, value in values.items():
        key = _require_text("resource_budget key", raw_key)
        if key not in RESOURCE_BUDGET_KEYS:
            _definition_error(
                "resource_budget contains an unknown resource",
                details={"resource": key},
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            _definition_error(
                "resource_budget values must be finite non-negative numbers",
                details={"resource": key, "value": value},
            )
        normalized[key] = value
    return freeze_value(dict(sorted(normalized.items())))


def _normalize_provenance(values: object) -> tuple[str, ...]:
    items = _as_items("provenance", values, required=True)
    return tuple(_require_text("provenance", item) for item in items)


def _scope_from_value(value: object) -> ScopeContext:
    if isinstance(value, ScopeContext):
        return value
    if not isinstance(value, Mapping):
        _definition_error("scope must be a typed ScopeContext")
    try:
        scope_values = dict(value)
        scope_values["provenance"] = tuple(scope_values.get("provenance", ()))
        return ScopeContext(**scope_values)
    except (TypeError, ValueError) as exc:
        _definition_error(
            "scope does not match the frozen Phase 0 ScopeContext contract",
            details={"error": str(exc)},
        )


@dataclass(frozen=True, slots=True)
class AgentPermissions:
    mode: AgentPermissionMode = AgentPermissionMode.READ_ONLY
    publish_answer: bool = False
    write_revision: bool = False
    write_active_index: bool = False
    write_confirmed: bool = False

    def __post_init__(self) -> None:
        try:
            mode = AgentPermissionMode(self.mode)
        except (TypeError, ValueError):
            _definition_error(
                "agent permission mode must be read_only",
                details={"mode": self.mode},
            )
        object.__setattr__(self, "mode", mode)
        for name in (
            "publish_answer",
            "write_revision",
            "write_active_index",
            "write_confirmed",
        ):
            object.__setattr__(self, name, _require_bool(name, getattr(self, name)))

    @property
    def has_authoritative_writes(self) -> bool:
        return any(
            (
                self.publish_answer,
                self.write_revision,
                self.write_active_index,
                self.write_confirmed,
            )
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "publish_answer": self.publish_answer,
            "write_revision": self.write_revision,
            "write_active_index": self.write_active_index,
            "write_confirmed": self.write_confirmed,
        }


def _permissions_from_value(value: object) -> AgentPermissions:
    if isinstance(value, AgentPermissions):
        return value
    if not isinstance(value, Mapping):
        _definition_error("permissions must be an AgentPermissions value")
    try:
        return AgentPermissions(**dict(value))
    except TypeError as exc:
        _definition_error(
            "permissions does not match the frozen permission contract",
            details={"error": str(exc)},
        )


def _normalize_definition_values(values: Mapping[str, object]) -> dict[str, object]:
    missing = tuple(name for name in _DEFINITION_VALUE_FIELDS if name not in values)
    unexpected = tuple(sorted(set(values).difference(_DEFINITION_VALUE_FIELDS)))
    if missing or unexpected:
        _definition_error(
            "agent definition fields do not match the versioned schema",
            details={"missing_fields": missing, "unexpected_fields": unexpected},
        )

    tools = _normalize_tools("tools", values["tools"])
    disallowed_tools = _normalize_tools(
        "disallowed_tools",
        values["disallowed_tools"],
    )
    overlap = tuple(sorted(set(tools).intersection(disallowed_tools)))
    if overlap:
        _definition_error(
            "tools and disallowed_tools must not overlap",
            details={"overlap": overlap},
        )
    roles = _normalize_roles(values["allowed_roles"])
    missing_roles = tuple(
        sorted(
            {
                TOOL_ROLE_BY_NAME[tool].value
                for tool in tools
                if TOOL_ROLE_BY_NAME[tool] not in roles
            }
        )
    )
    if missing_roles:
        _definition_error(
            "every allowed tool must have an allowed causal role",
            details={"missing_roles": missing_roles},
        )

    permissions = _permissions_from_value(values["permissions"])
    if permissions.has_authoritative_writes:
        _definition_error(
            "agents cannot publish answers or modify revision, active index, or confirmed state",
            details={"permissions": permissions.to_mapping()},
        )
    try:
        output_kind = AgentOutputKind(values["output_kind"])
    except (TypeError, ValueError):
        _definition_error(
            "agent output_kind must be observation or evidence_proposal",
            details={"output_kind": values["output_kind"]},
        )

    max_depth = _require_int("max_depth", values["max_depth"], minimum=0)
    can_spawn_child = _require_bool("can_spawn_child", values["can_spawn_child"])
    if can_spawn_child and max_depth == 0:
        _definition_error("an agent with max_depth zero cannot spawn children")

    resource_budget = _freeze_budget(values["resource_budget"])
    max_turns = _require_int("max_turns", values["max_turns"], minimum=1)
    timeout_ms = _require_int("timeout_ms", values["timeout_ms"], minimum=1)
    token_budget = _require_int(
        "token_budget",
        values["token_budget"],
        minimum=0,
    )
    for resource, limit in (
        ("model_turns", max_turns),
        ("tokens", token_budget),
        ("wall_time_ms", timeout_ms),
    ):
        ceiling = resource_budget[resource]
        if limit > ceiling:
            _definition_error(
                "explicit agent limits cannot exceed resource_budget",
                details={"resource": resource, "limit": limit, "ceiling": ceiling},
            )

    return {
        "name": _normalize_agent_name(values["name"]),
        "version": _require_text("version", values["version"]),
        "description": _require_text("description", values["description"]),
        "model_id": _require_text("model_id", values["model_id"]),
        "model_version": _require_text("model_version", values["model_version"]),
        "tools": tools,
        "disallowed_tools": disallowed_tools,
        "allowed_roles": roles,
        "allowed_phases": _normalize_phases(values["allowed_phases"]),
        "scope": _scope_from_value(values["scope"]),
        "permission_policy_id": _require_text(
            "permission_policy_id",
            values["permission_policy_id"],
        ),
        "permissions": permissions,
        "resource_budget": resource_budget,
        "max_turns": max_turns,
        "max_depth": max_depth,
        "timeout_ms": timeout_ms,
        "token_budget": token_budget,
        "can_spawn_child": can_spawn_child,
        "output_kind": output_kind,
        "is_child": _require_bool("is_child", values["is_child"]),
        "provenance": _normalize_provenance(values["provenance"]),
    }


def _definition_hash(values: Mapping[str, object]) -> str:
    return sha256_digest(
        {
            "schema_version": AGENT_DEFINITION_SCHEMA_VERSION,
            **dict(values),
        }
    )


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    definition_hash: str
    name: str
    version: str
    description: str
    model_id: str
    model_version: str
    tools: tuple[str, ...]
    disallowed_tools: tuple[str, ...]
    allowed_roles: tuple[CausalRole, ...]
    allowed_phases: tuple[CausalPhase, ...]
    scope: ScopeContext
    permission_policy_id: str
    permissions: AgentPermissions
    resource_budget: Mapping[str, int | float]
    max_turns: int
    max_depth: int
    timeout_ms: int
    token_budget: int
    can_spawn_child: bool
    output_kind: AgentOutputKind
    is_child: bool
    provenance: tuple[str, ...]

    @classmethod
    def create(cls, **values: object) -> "AgentDefinition":
        normalized = _normalize_definition_values(values)
        return cls(definition_hash=_definition_hash(normalized), **normalized)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "AgentDefinition":
        if not isinstance(raw, Mapping):
            _definition_error("agent definition must be a mapping")
        values = dict(raw)
        if "tools" not in values and "allowed_tools" in values:
            values["tools"] = values.pop("allowed_tools")
        missing = tuple(
            name
            for name in ("definition_hash", *_DEFINITION_VALUE_FIELDS)
            if name not in values
        )
        unexpected = tuple(
            sorted(
                set(values).difference({"definition_hash", *_DEFINITION_VALUE_FIELDS})
            )
        )
        if missing or unexpected:
            _definition_error(
                "agent definition fields do not match the versioned schema",
                details={"missing_fields": missing, "unexpected_fields": unexpected},
            )
        return cls(**values)  # type: ignore[arg-type]

    def __post_init__(self) -> None:
        raw_values = {
            name: getattr(self, name)
            for name in _DEFINITION_VALUE_FIELDS
        }
        normalized = _normalize_definition_values(raw_values)
        for name, value in normalized.items():
            object.__setattr__(self, name, value)
        definition_hash = _require_text("definition_hash", self.definition_hash)
        expected_hash = _definition_hash(normalized)
        if definition_hash != expected_hash:
            _definition_error(
                "definition_hash does not match the immutable definition contents",
                details={
                    "expected_definition_hash": expected_hash,
                    "actual_definition_hash": definition_hash,
                },
            )
        object.__setattr__(self, "definition_hash", definition_hash)

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        return self.tools

    def digest(self) -> str:
        return self.definition_hash

    def to_mapping(self) -> dict[str, object]:
        return {
            "definition_hash": self.definition_hash,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "tools": list(self.tools),
            "disallowed_tools": list(self.disallowed_tools),
            "allowed_roles": [role.value for role in self.allowed_roles],
            "allowed_phases": [phase.value for phase in self.allowed_phases],
            "scope": {
                "tenant_id": self.scope.tenant_id,
                "organization_id": self.scope.organization_id,
                "video_id": self.scope.video_id,
                "source_checksum": self.scope.source_checksum,
                "revision_id": self.scope.revision_id,
                "timeline_version": self.scope.timeline_version,
                "provenance": list(self.scope.provenance),
            },
            "permission_policy_id": self.permission_policy_id,
            "permissions": self.permissions.to_mapping(),
            "resource_budget": dict(self.resource_budget),
            "max_turns": self.max_turns,
            "max_depth": self.max_depth,
            "timeout_ms": self.timeout_ms,
            "token_budget": self.token_budget,
            "can_spawn_child": self.can_spawn_child,
            "output_kind": self.output_kind.value,
            "is_child": self.is_child,
            "provenance": list(self.provenance),
        }

    def snapshot(self) -> Mapping[str, object]:
        return freeze_value(
            {
                **self.to_mapping(),
                "tools": self.tools,
                "disallowed_tools": self.disallowed_tools,
                "allowed_roles": tuple(role.value for role in self.allowed_roles),
                "allowed_phases": tuple(phase.value for phase in self.allowed_phases),
                "scope_digest": self.scope.digest(),
                "provenance": self.provenance,
            }
        )


@dataclass(frozen=True, slots=True)
class DefinitionContext:
    scope: ScopeContext
    phase: CausalPhase
    allowed_tools: tuple[str, ...]
    allowed_roles: tuple[CausalRole, ...]
    permission_policy_id: str
    resource_budget: Mapping[str, int | float]
    current_depth: int
    max_depth: int
    definitions: tuple[AgentDefinition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ScopeContext):
            _definition_error("definition context requires a typed ScopeContext")
        try:
            phase = CausalPhase(self.phase)
        except (TypeError, ValueError):
            _definition_error(
                "definition context contains an unknown causal phase",
                details={"phase": self.phase},
            )
        definitions: tuple[AgentDefinition, ...]
        if isinstance(self.definitions, Mapping):
            raw_definitions = tuple(self.definitions.values())
        else:
            raw_definitions = tuple(self.definitions)
        converted: list[AgentDefinition] = []
        for definition in raw_definitions:
            if isinstance(definition, AgentDefinition):
                converted.append(definition)
            elif isinstance(definition, Mapping):
                converted.append(AgentDefinition.from_mapping(definition))
            else:
                _definition_error(
                    "definition context contains an invalid registry entry"
                )
        keys = tuple((item.name, item.version) for item in converted)
        if len(set(keys)) != len(keys):
            _definition_error(
                "definition context contains duplicate name/version entries"
            )
        current_depth = _require_int(
            "current_depth",
            self.current_depth,
            minimum=0,
        )
        max_depth = _require_int("max_depth", self.max_depth, minimum=0)
        if current_depth > max_depth:
            _definition_error("current_depth cannot exceed max_depth")
        object.__setattr__(self, "phase", phase)
        object.__setattr__(
            self,
            "permission_policy_id",
            _require_text("permission_policy_id", self.permission_policy_id),
        )
        object.__setattr__(
            self,
            "allowed_tools",
            _normalize_tools("allowed_tools", self.allowed_tools),
        )
        object.__setattr__(self, "allowed_roles", _normalize_roles(self.allowed_roles))
        object.__setattr__(self, "resource_budget", _freeze_budget(self.resource_budget))
        object.__setattr__(self, "current_depth", current_depth)
        object.__setattr__(self, "max_depth", max_depth)
        object.__setattr__(self, "definitions", tuple(converted))


@dataclass(frozen=True, slots=True)
class DefinitionDecision:
    allowed: bool
    parent_definition_hash: str
    child_definition_hash: str
    reasons: tuple[str, ...]
    error_code: ErrorCode | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _require_bool("allowed", self.allowed))
        _require_text("parent_definition_hash", self.parent_definition_hash)
        _require_text("child_definition_hash", self.child_definition_hash)
        reasons = tuple(sorted({_require_text("reason", item) for item in self.reasons}))
        if self.allowed:
            if reasons or self.error_code is not None:
                _definition_error("allowed definition decisions cannot carry errors")
        else:
            if not reasons or self.error_code is not ErrorCode.DEFINITION_INVALID:
                _definition_error(
                    "denied definition decisions require definition_invalid reasons"
                )
        object.__setattr__(self, "reasons", reasons)

    @property
    def valid(self) -> bool:
        return self.allowed


def _budget_expands(
    candidate: Mapping[str, int | float],
    ceiling: Mapping[str, int | float],
) -> bool:
    return any(candidate[key] > ceiling[key] for key in RESOURCE_BUDGET_KEYS)


def _controller_only_authority_issues(
    tools: tuple[str, ...],
    roles: tuple[CausalRole, ...],
) -> tuple[str, ...]:
    issues: set[str] = set()
    if CONTROLLER_ONLY_TOOL_NAMES.intersection(tools):
        issues.add("controller_only_tool_forbidden")
    if CONTROLLER_ONLY_ROLES.intersection(roles):
        issues.add("controller_only_role_forbidden")
    return tuple(sorted(issues))


def _definition_context_issues(
    definition: AgentDefinition,
    context: DefinitionContext,
) -> tuple[str, ...]:
    issues: set[str] = set()
    issues.update(
        _controller_only_authority_issues(
            definition.tools,
            definition.allowed_roles,
        )
    )
    issues.update(
        _controller_only_authority_issues(
            context.allowed_tools,
            context.allowed_roles,
        )
    )
    try:
        validate_revision_scope(context.scope, definition.scope)
    except ValueError:
        issues.add("scope_out_of_context")
    if context.phase not in definition.allowed_phases:
        issues.add("phase_out_of_context")
    if not set(definition.tools).issubset(context.allowed_tools):
        issues.add("tool_out_of_context")
    if not set(definition.allowed_roles).issubset(context.allowed_roles):
        issues.add("role_out_of_context")
    if definition.permission_policy_id != context.permission_policy_id:
        issues.add("permission_policy_out_of_context")
    if _budget_expands(definition.resource_budget, context.resource_budget):
        issues.add("resource_budget_out_of_context")
    if definition.max_depth > context.max_depth or context.current_depth > definition.max_depth:
        issues.add("depth_out_of_context")
    if definition.can_spawn_child and context.current_depth >= min(
        definition.max_depth,
        context.max_depth,
    ):
        issues.add("child_spawn_depth_exhausted")
    numeric_limits = (
        ("model_turns", definition.max_turns),
        ("tokens", definition.token_budget),
        ("wall_time_ms", definition.timeout_ms),
    )
    for budget_name, value in numeric_limits:
        ceiling = context.resource_budget[budget_name]
        if value > ceiling:
            issues.add(f"{budget_name}_out_of_context")
    return tuple(sorted(issues))


def _builtin_orchestrator(context: DefinitionContext) -> AgentDefinition:
    roles = tuple(
        sorted(
            {
                TOOL_ROLE_BY_NAME[tool]
                for tool in context.allowed_tools
                if TOOL_ROLE_BY_NAME[tool] in context.allowed_roles
            },
            key=lambda role: role.value,
        )
    )
    allowed_phases = tuple(
        phase for phase in CausalPhase if phase is not CausalPhase.ANSWER_COMPOSE
    )
    return AgentDefinition.create(
        name="video_qa_orchestrator",
        version=BUILTIN_AGENT_DEFINITION_VERSION,
        description="Coordinate scoped causal video evidence collection.",
        model_id="agent-runtime",
        model_version=BUILTIN_AGENT_DEFINITION_VERSION,
        tools=context.allowed_tools,
        disallowed_tools=(),
        allowed_roles=roles,
        allowed_phases=allowed_phases,
        scope=context.scope,
        permission_policy_id=context.permission_policy_id,
        permissions=AgentPermissions(),
        resource_budget=context.resource_budget,
        max_turns=max(1, int(context.resource_budget.get("model_turns", 1))),
        max_depth=context.max_depth,
        timeout_ms=max(1, int(context.resource_budget.get("wall_time_ms", 1))),
        token_budget=max(0, int(context.resource_budget.get("tokens", 0))),
        can_spawn_child=context.current_depth < context.max_depth,
        output_kind=AgentOutputKind.EVIDENCE_PROPOSAL,
        is_child=False,
        provenance=("runtime:builtin-video-qa-orchestrator",),
    )


def resolve_agent_definition(
    name: str,
    version: str,
    context: DefinitionContext | Mapping[str, object],
) -> AgentDefinition:
    requested_name = _normalize_agent_name(name)
    requested_version = _require_text("version", version)
    if not isinstance(context, DefinitionContext):
        if not isinstance(context, Mapping):
            _definition_error("context must be a DefinitionContext")
        try:
            context = DefinitionContext(**dict(context))  # type: ignore[arg-type]
        except TypeError as exc:
            _definition_error(
                "context does not match the definition resolution contract",
                details={"error": str(exc)},
            )

    context_authority_issues = _controller_only_authority_issues(
        context.allowed_tools,
        context.allowed_roles,
    )
    if context_authority_issues:
        _definition_error(
            "definition context grants controller-only authority",
            details={"reasons": context_authority_issues},
        )

    definition = next(
        (
            item
            for item in context.definitions
            if item.name == requested_name and item.version == requested_version
        ),
        None,
    )
    if definition is None and (
        requested_name == "video_qa_orchestrator"
        and requested_version == BUILTIN_AGENT_DEFINITION_VERSION
    ):
        definition = _builtin_orchestrator(context)
    if definition is None:
        available_versions = tuple(
            sorted(
                item.version
                for item in context.definitions
                if item.name == requested_name
            )
        )
        _definition_error(
            "agent definition name/version is not registered",
            details={
                "name": requested_name,
                "version": requested_version,
                "available_versions": available_versions,
            },
        )

    issues = _definition_context_issues(definition, context)
    if issues:
        _definition_error(
            "agent definition exceeds the trusted resolution context",
            details={
                "definition_hash": definition.definition_hash,
                "reasons": issues,
            },
        )
    return definition


def validate_child_definition(
    parent: AgentDefinition,
    child: AgentDefinition,
) -> DefinitionDecision:
    if not isinstance(parent, AgentDefinition) or not isinstance(child, AgentDefinition):
        _definition_error("parent and child must be AgentDefinition values")

    reasons: set[str] = set()
    reasons.update(
        _controller_only_authority_issues(parent.tools, parent.allowed_roles)
    )
    reasons.update(
        _controller_only_authority_issues(child.tools, child.allowed_roles)
    )
    if not parent.can_spawn_child:
        reasons.add("parent_spawn_forbidden")
    if not child.is_child:
        reasons.add("child_marker_required")
    try:
        validate_revision_scope(parent.scope, child.scope)
    except ValueError:
        reasons.add("scope_expansion")
    if not set(child.allowed_phases).issubset(parent.allowed_phases):
        reasons.add("phase_expansion")
    if not set(child.tools).issubset(parent.tools):
        reasons.add("tool_expansion")
    if not set(child.allowed_roles).issubset(parent.allowed_roles):
        reasons.add("role_expansion")
    if child.permission_policy_id != parent.permission_policy_id:
        reasons.add("permission_policy_expansion")
    if _budget_expands(child.resource_budget, parent.resource_budget):
        reasons.add("resource_budget_expansion")
    if child.max_turns > parent.max_turns:
        reasons.add("max_turns_expansion")
    if child.max_depth > parent.max_depth:
        reasons.add("max_depth_expansion")
    if child.timeout_ms > parent.timeout_ms:
        reasons.add("timeout_expansion")
    if child.token_budget > parent.token_budget:
        reasons.add("token_budget_expansion")
    if child.can_spawn_child and not parent.can_spawn_child:
        reasons.add("spawn_expansion")
    if child.permissions.has_authoritative_writes:
        reasons.add("authoritative_write_forbidden")
    if child.output_kind not in {
        AgentOutputKind.OBSERVATION,
        AgentOutputKind.EVIDENCE_PROPOSAL,
    }:
        reasons.add("answer_output_forbidden")

    ordered_reasons = tuple(sorted(reasons))
    return DefinitionDecision(
        allowed=not ordered_reasons,
        parent_definition_hash=parent.definition_hash,
        child_definition_hash=child.definition_hash,
        reasons=ordered_reasons,
        error_code=None if not ordered_reasons else ErrorCode.DEFINITION_INVALID,
    )


def adapt_legacy_agent_definition(
    legacy: Mapping[str, object],
    context: DefinitionContext,
    *,
    version: str = LEGACY_AGENT_DEFINITION_VERSION,
) -> AgentDefinition:
    if not isinstance(legacy, Mapping):
        _definition_error("legacy AgentService definition must be a mapping")
    if not isinstance(context, DefinitionContext):
        _definition_error("legacy adapter requires a DefinitionContext")
    requested_version = _require_text("version", version)
    if requested_version != LEGACY_AGENT_DEFINITION_VERSION:
        _definition_error(
            "legacy AgentService definition version is not supported",
            details={
                "version": requested_version,
                "supported_version": LEGACY_AGENT_DEFINITION_VERSION,
            },
        )
    agent_name = _normalize_agent_name(
        legacy.get("agentType", legacy.get("agent_type"))
    )
    compatibility = LEGACY_AGENT_COMPATIBILITY_MATRIX.get(agent_name)
    if compatibility is None:
        _definition_error(
            "legacy AgentService agent type is not in the frozen compatibility matrix",
            details={"agent_type": agent_name},
        )
    if "tools" not in legacy:
        _definition_error("legacy AgentService definitions must declare tools")
    expected_legacy_tools = compatibility["legacy_tools"]
    actual_legacy_tools = legacy["tools"]
    if expected_legacy_tools is None:
        tools_match = actual_legacy_tools is None
    else:
        tools_match = tuple(
            _require_text("legacy tools", item)
            for item in _as_items("legacy tools", actual_legacy_tools, required=True)
        ) == expected_legacy_tools
    if not tools_match:
        _definition_error(
            "legacy tools do not match the frozen compatibility matrix",
            details={"agent_type": agent_name},
        )

    has_camel_disallowed = "disallowedTools" in legacy
    has_snake_disallowed = "disallowed_tools" in legacy
    if has_camel_disallowed == has_snake_disallowed:
        _definition_error(
            "legacy AgentService definitions must declare one disallowed tools field"
        )
    raw_disallowed_tools = legacy[
        "disallowedTools" if has_camel_disallowed else "disallowed_tools"
    ]
    actual_disallowed_tools = tuple(
        _require_text("legacy disallowed tools", item)
        for item in _as_items(
            "legacy disallowed tools",
            raw_disallowed_tools,
            required=True,
        )
    )
    if actual_disallowed_tools != compatibility["legacy_disallowed_tools"]:
        _definition_error(
            "legacy disallowed tools do not match the frozen compatibility matrix",
            details={"agent_type": agent_name},
        )

    permission_mode = legacy.get(
        "permissionMode",
        legacy.get("permission_mode", AgentPermissionMode.READ_ONLY.value),
    )
    if permission_mode != AgentPermissionMode.READ_ONLY.value:
        _definition_error(
            "legacy permission modes cannot widen the read-only runtime policy",
            details={"permission_mode": permission_mode},
        )

    tools = _normalize_tools("tools", compatibility["canonical_tools"])
    disallowed_tools = tuple(sorted(set(TOOL_ROLE_BY_NAME).difference(tools)))
    roles = _normalize_roles(compatibility["canonical_roles"])
    raw_max_turns = legacy.get(
        "maxTurns",
        legacy.get("max_turns", compatibility["max_turns"]),
    )
    max_turns = _require_int("max_turns", raw_max_turns, minimum=1)
    if max_turns > compatibility["max_turns"]:
        _definition_error(
            "legacy max_turns exceeds the frozen compatibility ceiling",
            details={"agent_type": agent_name, "max_turns": max_turns},
        )
    max_turns = min(max_turns, int(context.resource_budget["model_turns"]))
    if max_turns < 1:
        _definition_error("legacy agent has no model turn budget")
    source = str(legacy.get("source") or "legacy-agent-service").strip()
    definition = AgentDefinition.create(
        name=agent_name,
        version=requested_version,
        description=legacy.get("description") or "Legacy AgentService worker.",
        model_id=legacy.get("model") or "agent-runtime",
        model_version=legacy.get("modelVersion", legacy.get("model_version", "legacy")),
        tools=tools,
        disallowed_tools=disallowed_tools,
        allowed_roles=roles,
        allowed_phases=(context.phase,),
        scope=context.scope,
        permission_policy_id=context.permission_policy_id,
        permissions=AgentPermissions(),
        resource_budget=context.resource_budget,
        max_turns=max_turns,
        max_depth=context.max_depth,
        timeout_ms=max(1, int(context.resource_budget.get("wall_time_ms", 1))),
        token_budget=max(0, int(context.resource_budget.get("tokens", 0))),
        can_spawn_child=False,
        output_kind=AgentOutputKind.OBSERVATION,
        is_child=True,
        provenance=(f"legacy-agent-service:{source or 'unknown'}",),
    )
    issues = _definition_context_issues(definition, context)
    if issues:
        _definition_error(
            "legacy AgentService definition exceeds the trusted resolution context",
            details={"reasons": issues},
        )
    return definition


resolve_legacy_agent_definition = adapt_legacy_agent_definition


AGENT_DEFINITION_SCHEMA_SNAPSHOT: Mapping[str, object] = freeze_value(
    {
        "version": AGENT_DEFINITION_SCHEMA_VERSION,
        "output_kinds": tuple(kind.value for kind in AgentOutputKind),
        "permission_modes": tuple(mode.value for mode in AgentPermissionMode),
        "permission_fields": tuple(AgentPermissions.__dataclass_fields__),
        "definition_fields": tuple(AgentDefinition.__dataclass_fields__),
        "context_fields": tuple(DefinitionContext.__dataclass_fields__),
        "decision_fields": tuple(DefinitionDecision.__dataclass_fields__),
        "resource_budget_keys": tuple(sorted(RESOURCE_BUDGET_KEYS)),
        "controller_only_tools": tuple(sorted(CONTROLLER_ONLY_TOOL_NAMES)),
        "controller_only_roles": tuple(
            sorted(role.value for role in CONTROLLER_ONLY_ROLES)
        ),
        "tool_roles": {
            name: role.value for name, role in sorted(TOOL_ROLE_BY_NAME.items())
        },
        "legacy_compatibility_matrix": LEGACY_AGENT_COMPATIBILITY_MATRIX,
        "legacy_definition_version": LEGACY_AGENT_DEFINITION_VERSION,
        "authoritative_writes": (
            "publish_answer",
            "write_revision",
            "write_active_index",
            "write_confirmed",
        ),
    }
)

AGENT_DEFINITION_SCHEMA_DIGEST = sha256_digest(AGENT_DEFINITION_SCHEMA_SNAPSHOT)


__all__ = [
    "AGENT_DEFINITION_SCHEMA_DIGEST",
    "AGENT_DEFINITION_SCHEMA_SNAPSHOT",
    "AGENT_DEFINITION_SCHEMA_VERSION",
    "BUILTIN_AGENT_DEFINITION_VERSION",
    "CONTROLLER_ONLY_ROLES",
    "CONTROLLER_ONLY_TOOL_NAMES",
    "LEGACY_AGENT_COMPATIBILITY_MATRIX",
    "LEGACY_AGENT_DEFINITION_VERSION",
    "AgentDefinition",
    "AgentOutputKind",
    "AgentPermissionMode",
    "AgentPermissions",
    "DefinitionContext",
    "DefinitionDecision",
    "RESOURCE_BUDGET_KEYS",
    "TOOL_ROLE_BY_NAME",
    "adapt_legacy_agent_definition",
    "resolve_agent_definition",
    "resolve_legacy_agent_definition",
    "validate_child_definition",
]
