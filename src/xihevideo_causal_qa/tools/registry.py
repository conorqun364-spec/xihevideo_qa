from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from types import MappingProxyType
from typing import Any

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.base import CanonicalToolSpec
from xihevideo_causal_qa.tools.causal.composition import (
    CausalToolComposition,
    PRODUCTION_CAUSAL_COMPOSITION,
)
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    build_tool_index,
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


def _require_aware(name: str, value: datetime) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        )
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        ) from exc
    if offset is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        )


@dataclass(frozen=True, slots=True)
class ToolHealth:
    status: ToolHealthStatus
    provider_version: str
    reason_code: str | None = None
    provider_identity: str | None = None

    @classmethod
    def healthy(
        cls,
        provider_version: str,
        *,
        provider_identity: str | None = None,
    ) -> "ToolHealth":
        return cls(
            ToolHealthStatus.HEALTHY,
            provider_version,
            provider_identity=provider_identity,
        )

    @classmethod
    def failed(
        cls,
        *,
        provider_version: str,
        reason_code: str,
        provider_identity: str | None = None,
    ) -> "ToolHealth":
        return cls(
            ToolHealthStatus.FAILED,
            provider_version,
            reason_code,
            provider_identity,
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ToolHealthStatus(self.status))
        _require_text("provider_version", self.provider_version)
        provider_identity = (
            self.provider_version
            if self.provider_identity is None
            else self.provider_identity
        )
        _require_text("provider_identity", provider_identity)
        object.__setattr__(self, "provider_identity", provider_identity)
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
            "provider_identity": self.health.provider_identity,
            "provider_version": self.health.provider_version,
            "health_reason_code": self.health.reason_code,
            "available": self.available,
        }


@dataclass(frozen=True, slots=True)
class ToolPool:
    registrations: tuple[ToolRegistration, ...]
    health_snapshot_id: str
    health_observed_at: datetime
    health_expires_at: datetime
    provider_identities: Mapping[str, str]
    provider_versions: Mapping[str, str]
    health_trace_payload: Mapping[str, Any]
    _alias_index: Mapping[str, ToolRegistration] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        _require_text("health_snapshot_id", self.health_snapshot_id)
        _require_aware("health_observed_at", self.health_observed_at)
        _require_aware("health_expires_at", self.health_expires_at)
        if self.health_expires_at <= self.health_observed_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool pool health expiry must follow observation time",
            )
        provider_identities = dict(self.provider_identities)
        provider_versions = dict(self.provider_versions)
        for mapping_name, values in (
            ("provider identities", provider_identities),
            ("provider versions", provider_versions),
        ):
            if any(
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(value, str)
                or not value.strip()
                for name, value in values.items()
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"tool pool {mapping_name} must be explicit",
                )
        if set(provider_identities) != set(provider_versions):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool pool provider identity and version keys must match",
            )
        health_trace_payload = dict(self.health_trace_payload)
        if health_trace_payload.get("health_snapshot_id") != self.health_snapshot_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool pool health trace must retain the validated snapshot identity",
            )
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
        object.__setattr__(
            self,
            "provider_identities",
            MappingProxyType(provider_identities),
        )
        object.__setattr__(
            self,
            "provider_versions",
            MappingProxyType(provider_versions),
        )
        object.__setattr__(
            self,
            "health_trace_payload",
            freeze_value(health_trace_payload),
        )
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

    def health_is_fresh(self, now: datetime) -> bool:
        _require_aware("now", now)
        return self.health_observed_at <= now < self.health_expires_at

    def audit_snapshot(self) -> Mapping[str, Any]:
        payload = {
            "tools": tuple(registration.audit_record() for registration in self.registrations),
            "health": self.health_trace_payload,
        }
        return freeze_value({**payload, "digest": sha256_digest(payload)})


PRODUCTION_CAUSAL_HANDLERS: Mapping[str, Callable[..., Any]] = (
    PRODUCTION_CAUSAL_COMPOSITION.handlers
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


def _validate_health_report(
    context: ToolUseContext,
    health_report: object,
    *,
    now: datetime,
) -> tuple[frozenset[str], frozenset[str], Mapping[str, ToolHealth]]:
    from xihevideo_causal_qa.services.causal_capability_health import (
        CapabilityHealthReport,
    )

    if not isinstance(health_report, CapabilityHealthReport):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal tool assembly requires a validated capability health report",
        )
    index = build_tool_index(CAUSAL_TOOL_SPECS)
    allowed = _canonicalize_names(context.allowed_tool_names, index)
    denied = _canonicalize_names(context.denied_tool_names, index)
    health = _canonicalize_health(context.health_by_tool, index)
    if (
        health_report.expected_snapshot_id != health_report.snapshot_id
        or health_report.refresh_required
        or not health_report.fresh
        or not health_report.is_fresh(now)
    ):
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "causal capability health snapshot is stale or identity-mismatched",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": health_report.reason_code
                or "health_snapshot_invalid",
            },
        )
    if (
        health_report.allowed_tool_names != allowed
        or health_report.denied_tool_names != denied
    ):
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health report was produced for another tool policy",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_policy_mismatch",
            },
        )
    expected_versions = {
        name: record.provider_version for name, record in health.items()
    }
    if dict(health_report.provider_versions) != expected_versions:
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health provider versions do not match registry health",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_provider_version_mismatch",
            },
        )
    expected_identities = {
        name: record.provider_identity for name, record in health.items()
    }
    if dict(health_report.provider_identities) != expected_identities:
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health provider identities do not match registry health",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_provider_identity_mismatch",
            },
        )

    expected_available: list[str] = []
    expected_failed: dict[str, str] = {}
    index_dependent = {
        "search_video_embeddings",
        "expand_similar_occurrences",
    }
    for spec in CAUSAL_TOOL_SPECS:
        name = spec.canonical_name
        record = health.get(name)
        if name in denied:
            expected_failed[name] = "deny_rule"
        elif name not in allowed:
            expected_failed[name] = "acl_denied"
        elif record is None:
            expected_failed[name] = "health_missing"
        elif record.status is ToolHealthStatus.FAILED:
            expected_failed[name] = record.reason_code or "provider_probe_failed"
        elif not health_report.index_ready and name in index_dependent:
            expected_failed[name] = "index_not_ready"
        else:
            expected_available.append(name)
    if (
        health_report.available_tool_names != tuple(expected_available)
        or dict(health_report.failed_tools) != expected_failed
    ):
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health report does not match registry availability",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_availability_mismatch",
            },
        )
    expected_roles = frozenset(
        spec.role
        for spec in CAUSAL_TOOL_SPECS
        if spec.canonical_name in expected_available
    )
    hard_roles = (
        CausalRole.LOCALIZATION,
        CausalRole.VERIFICATION,
        CausalRole.CAUSAL_EVIDENCE,
    )
    expected_missing_roles = tuple(
        role for role in hard_roles if role not in expected_roles
    )
    expected_report_available = not expected_missing_roles
    if (
        health_report.available_roles != expected_roles
        or health_report.missing_roles != expected_missing_roles
        or health_report.available is not expected_report_available
        or (
            expected_report_available
            and (
                health_report.error_code is not None
                or health_report.reason_code is not None
            )
        )
        or (
            not expected_report_available
            and (
                health_report.error_code
                is not ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
                or health_report.reason_code != "required_roles_unavailable"
            )
        )
    ):
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health report contains inconsistent role availability",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_role_mismatch",
            },
        )
    if (
        f"health_snapshot:{health_report.snapshot_id}"
        not in health_report.provenance
    ):
        raise ContractError(
            ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
            "capability health report is missing snapshot provenance",
            details={
                "health_snapshot_id": health_report.snapshot_id,
                "reason_code": "health_provenance_missing",
            },
        )
    return allowed, denied, health


def _validate_composition_health_binding(
    composition: CausalToolComposition,
    health: Mapping[str, ToolHealth],
    *,
    health_snapshot_id: str,
) -> None:
    for name in composition.configured_tool_names:
        record = health.get(name)
        if record is None:
            continue
        actual_identity = composition.provider_identities[name]
        if actual_identity != record.provider_identity:
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "causal handler provider identity does not match capability health",
                details={
                    "canonical_tool_name": name,
                    "health_snapshot_id": health_snapshot_id,
                    "expected_provider_identity": record.provider_identity,
                    "actual_provider_identity": actual_identity,
                    "reason_code": "handler_provider_identity_mismatch",
                },
            )
        actual_version = composition.provider_versions[name]
        if actual_version != record.provider_version:
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "causal handler provider version does not match capability health",
                details={
                    "canonical_tool_name": name,
                    "health_snapshot_id": health_snapshot_id,
                    "expected_provider_version": record.provider_version,
                    "actual_provider_version": actual_version,
                    "reason_code": "handler_provider_version_mismatch",
                },
            )


def assemble_causal_tool_pool(
    context: ToolUseContext,
    *,
    health_report: object,
    composition: CausalToolComposition | None = None,
    now: datetime | None = None,
) -> ToolPool:
    if not isinstance(context, ToolUseContext):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal tool assembly requires a typed ToolUseContext",
        )
    resolved_now = now or datetime.now(UTC)
    _require_aware("now", resolved_now)
    resolved_composition = composition or PRODUCTION_CAUSAL_COMPOSITION
    if not isinstance(resolved_composition, CausalToolComposition):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal tool assembly requires a typed production composition",
        )
    allowed, denied, health = _validate_health_report(
        context,
        health_report,
        now=resolved_now,
    )
    _validate_composition_health_binding(
        resolved_composition,
        health,
        health_snapshot_id=health_report.snapshot_id,
    )
    failed_tools = dict(health_report.failed_tools)
    configured_names = resolved_composition.configured_tool_names

    def registration_health(spec: CanonicalToolSpec) -> ToolHealth:
        name = spec.canonical_name
        provider_identity = resolved_composition.provider_identities[name]
        provider_version = resolved_composition.provider_versions[name]
        if name not in configured_names:
            return ToolHealth.failed(
                provider_version=provider_version,
                provider_identity=provider_identity,
                reason_code="provider_not_configured",
            )
        record = health.get(name)
        if record is None or failed_tools.get(name) == "index_not_ready":
            return ToolHealth.failed(
                provider_version=provider_version,
                provider_identity=provider_identity,
                reason_code=failed_tools.get(name, "health_missing"),
            )
        return record

    registrations = tuple(
        ToolRegistration(
            spec=spec,
            handler=resolved_composition.handlers[spec.canonical_name],
            acl_allowed=spec.canonical_name in allowed,
            denied=spec.canonical_name in denied,
            health=registration_health(spec),
        )
        for spec in CAUSAL_TOOL_SPECS
    )
    health_trace_payload = {
        **health_report.to_trace_payload(),
        "composition_provider_identities": dict(
            resolved_composition.provider_identities
        ),
        "composition_provider_versions": dict(
            resolved_composition.provider_versions
        ),
        "configured_tool_names": tuple(sorted(configured_names)),
        "unconfigured_tool_names": tuple(
            sorted(
                set(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
                - configured_names
            )
        ),
    }
    return ToolPool(
        registrations=registrations,
        health_snapshot_id=health_report.snapshot_id,
        health_observed_at=health_report.observed_at,
        health_expires_at=health_report.expires_at,
        provider_identities=resolved_composition.provider_identities,
        provider_versions=resolved_composition.provider_versions,
        health_trace_payload=health_trace_payload,
    )


__all__ = [
    "PRODUCTION_CAUSAL_HANDLERS",
    "ToolHealth",
    "ToolHealthStatus",
    "ToolPool",
    "ToolRegistration",
    "ToolUseContext",
    "assemble_causal_tool_pool",
]
