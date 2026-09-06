from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.base import CanonicalToolSpec
from xihevideo_causal_qa.tools.causal.embedding_facade import (
    expand_similar_occurrences,
    search_video_embeddings,
)
from xihevideo_causal_qa.tools.causal.evidence_facade import (
    check_causal_sufficiency,
    retrieve_causal_evidence,
    search_temporal_evidence,
)
from xihevideo_causal_qa.tools.causal.localization_facade import locate_video_candidates
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    build_tool_index,
)
from xihevideo_causal_qa.tools.causal.verification_facade import (
    refine_span_boundary,
    verify_video_candidate,
)


class ToolHealthStatus(str, Enum):
    HEALTHY = "healthy"
    FAILED = "failed"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


@dataclass(frozen=True, slots=True)
class ToolHealth:
    status: ToolHealthStatus
    provider_version: str
    reason_code: str | None = None

    @classmethod
    def healthy(cls, provider_version: str) -> "ToolHealth":
        return cls(ToolHealthStatus.HEALTHY, provider_version)

    @classmethod
    def failed(cls, *, provider_version: str, reason_code: str) -> "ToolHealth":
        return cls(ToolHealthStatus.FAILED, provider_version, reason_code)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ToolHealthStatus(self.status))
        _require_text("provider_version", self.provider_version)
        if self.status is ToolHealthStatus.HEALTHY:
            if self.reason_code is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "healthy tools cannot carry a failure reason",
                )
        else:
            _require_text("reason_code", self.reason_code)


@dataclass(frozen=True, slots=True)
class ToolUseContext:
    allowed_tool_names: frozenset[str]
    denied_tool_names: frozenset[str]
    health_by_tool: Mapping[str, ToolHealth]

    def __post_init__(self) -> None:
        allowed = frozenset(self.allowed_tool_names)
        denied = frozenset(self.denied_tool_names)
        for name, values in (
            ("allowed_tool_names", allowed),
            ("denied_tool_names", denied),
        ):
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must contain non-empty tool names",
                )
        health = dict(self.health_by_tool)
        if any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(value, ToolHealth)
            for key, value in health.items()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool health entries require names and typed health records",
            )
        object.__setattr__(self, "allowed_tool_names", allowed)
        object.__setattr__(self, "denied_tool_names", denied)
        object.__setattr__(self, "health_by_tool", MappingProxyType(health))


@dataclass(frozen=True, slots=True)
class ToolRegistration:
    spec: CanonicalToolSpec
    handler: Callable[..., Any]
    acl_allowed: bool
    denied: bool
    health: ToolHealth

    def __post_init__(self) -> None:
        if not isinstance(self.spec, CanonicalToolSpec) or not callable(self.handler):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool registrations require a canonical spec and callable handler",
            )
        if not isinstance(self.acl_allowed, bool) or not isinstance(self.denied, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool ACL state must be boolean",
            )
        if not isinstance(self.health, ToolHealth):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool registrations require a typed health record",
            )

    @property
    def available(self) -> bool:
        return (
            self.acl_allowed
            and not self.denied
            and self.health.status is ToolHealthStatus.HEALTHY
        )

    @property
    def unavailability_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.denied:
            reasons.append("deny_rule")
        elif not self.acl_allowed:
            reasons.append("acl_denied")
        if self.health.status is ToolHealthStatus.FAILED:
            reasons.append(f"health:{self.health.reason_code}")
        return tuple(reasons)

    def audit_record(self) -> Mapping[str, Any]:
        return {
            **self.spec.audit_record(),
            "acl_allowed": self.acl_allowed,
            "denied": self.denied,
            "health_status": self.health.status.value,
            "provider_version": self.health.provider_version,
            "health_reason_code": self.health.reason_code,
            "available": self.available,
        }


@dataclass(frozen=True, slots=True)
class ToolPool:
    registrations: tuple[ToolRegistration, ...]
    _alias_index: Mapping[str, ToolRegistration] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        registrations = tuple(self.registrations)
        specs = tuple(registration.spec for registration in registrations)
        index = build_tool_index(specs)
        registration_by_canonical = {
            registration.spec.canonical_name: registration
            for registration in registrations
        }
        if len(registration_by_canonical) != len(registrations):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool pool canonical registrations must be unique",
            )
        alias_index = {
            name: registration_by_canonical[spec.canonical_name]
            for name, spec in index.items()
        }
        object.__setattr__(self, "registrations", registrations)
        object.__setattr__(self, "_alias_index", MappingProxyType(alias_index))

    @property
    def canonical_names(self) -> tuple[str, ...]:
        return tuple(registration.spec.canonical_name for registration in self.registrations)

    def resolve(self, name_or_alias: str) -> ToolRegistration:
        registration = self._alias_index.get(name_or_alias)
        if registration is None:
            raise ContractError(
                ErrorCode.UNKNOWN_TOOL_ALIAS,
                "tool name or alias is not present in the assembled registry",
                details={"name_or_alias": name_or_alias},
            )
        return registration

    def audit_snapshot(self) -> Mapping[str, Any]:
        payload = {
            "tools": tuple(registration.audit_record() for registration in self.registrations),
        }
        return freeze_value({**payload, "digest": sha256_digest(payload)})


PRODUCTION_CAUSAL_HANDLERS: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {
        "locate_video_candidates": locate_video_candidates,
        "search_video_embeddings": search_video_embeddings,
        "expand_similar_occurrences": expand_similar_occurrences,
        "verify_video_candidate": verify_video_candidate,
        "refine_span_boundary": refine_span_boundary,
        "retrieve_causal_evidence": retrieve_causal_evidence,
        "search_temporal_evidence": search_temporal_evidence,
        "check_causal_sufficiency": check_causal_sufficiency,
    }
)


def _canonicalize_names(
    names: frozenset[str],
    index: Mapping[str, CanonicalToolSpec],
) -> frozenset[str]:
    canonical: set[str] = set()
    for name in names:
        spec = index.get(name)
        if spec is None:
            raise ContractError(
                ErrorCode.UNKNOWN_TOOL_ALIAS,
                "tool policy contains an unknown tool name or alias",
                details={"name_or_alias": name},
            )
        canonical.add(spec.canonical_name)
    return frozenset(canonical)


def _canonicalize_health(
    health_by_tool: Mapping[str, ToolHealth],
    index: Mapping[str, CanonicalToolSpec],
) -> Mapping[str, ToolHealth]:
    canonical: dict[str, ToolHealth] = {}
    for name, health in health_by_tool.items():
        spec = index.get(name)
        if spec is None:
            raise ContractError(
                ErrorCode.UNKNOWN_TOOL_ALIAS,
                "tool health contains an unknown tool name or alias",
                details={"name_or_alias": name},
            )
        existing = canonical.get(spec.canonical_name)
        if existing is not None and existing != health:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool and alias health records conflict",
                details={"canonical_name": spec.canonical_name},
            )
        canonical[spec.canonical_name] = health
    return MappingProxyType(canonical)


def assemble_causal_tool_pool(
    context: ToolUseContext,
    *,
    specs: Sequence[CanonicalToolSpec] = CAUSAL_TOOL_SPECS,
    handlers: Mapping[str, Callable[..., Any]] = PRODUCTION_CAUSAL_HANDLERS,
) -> ToolPool:
    if not isinstance(context, ToolUseContext):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal tool assembly requires a typed ToolUseContext",
        )
    resolved_specs = tuple(specs)
    index = build_tool_index(resolved_specs)
    canonical_names = {spec.canonical_name for spec in resolved_specs}
    if set(handlers) != canonical_names or any(not callable(handler) for handler in handlers.values()):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "production registry handlers must exactly match canonical tool specs",
        )
    allowed = _canonicalize_names(context.allowed_tool_names, index)
    denied = _canonicalize_names(context.denied_tool_names, index)
    health = _canonicalize_health(context.health_by_tool, index)
    registrations = tuple(
        ToolRegistration(
            spec=spec,
            handler=handlers[spec.canonical_name],
            acl_allowed=spec.canonical_name in allowed,
            denied=spec.canonical_name in denied,
            health=health.get(
                spec.canonical_name,
                ToolHealth.failed(
                    provider_version="health-unknown",
                    reason_code="health_missing",
                ),
            ),
        )
        for spec in resolved_specs
    )
    return ToolPool(registrations)


__all__ = [
    "PRODUCTION_CAUSAL_HANDLERS",
    "ToolHealth",
    "ToolHealthStatus",
    "ToolPool",
    "ToolRegistration",
    "ToolUseContext",
    "assemble_causal_tool_pool",
]
