from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    resolve_canonical_tool,
)
from xihevideo_causal_qa.tools.registry import ToolHealth, ToolHealthStatus


_HARD_CAUSAL_ROLES = (
    CausalRole.LOCALIZATION,
    CausalRole.VERIFICATION,
    CausalRole.CAUSAL_EVIDENCE,
)
_INDEX_DEPENDENT_TOOLS = frozenset(
    {"search_video_embeddings", "expand_similar_occurrences"}
)


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _require_aware(name: str, value: datetime) -> None:
    if not isinstance(value, datetime):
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
    if value.tzinfo is None or offset is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a timezone-aware datetime",
        )


def _freeze_refs(values: tuple[str, ...]) -> tuple[str, ...]:
    refs = tuple(values)
    if not refs or any(not isinstance(value, str) or not value.strip() for value in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "capability health provenance must contain non-empty references",
        )
    return refs


def _canonicalize_names(values: frozenset[str]) -> frozenset[str]:
    names = frozenset(values)
    canonical: set[str] = set()
    for name in names:
        canonical.add(resolve_canonical_tool(name).canonical_name)
    return frozenset(canonical)


def _canonicalize_health(
    tool_health: Mapping[str, ToolHealth],
) -> Mapping[str, ToolHealth]:
    if not isinstance(tool_health, Mapping):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "capability health requires a tool health mapping",
        )
    canonical: dict[str, ToolHealth] = {}
    for name, health in tool_health.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(health, ToolHealth):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "capability health entries require names and typed health records",
            )
        canonical_name = resolve_canonical_tool(name).canonical_name
        existing = canonical.get(canonical_name)
        if existing is not None and existing != health:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool and alias health records conflict",
                details={"canonical_name": canonical_name},
            )
        canonical[canonical_name] = health
    return MappingProxyType(canonical)


def _snapshot_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"capability-health-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class CapabilityHealthSnapshot:
    snapshot_id: str
    tool_health: Mapping[str, ToolHealth]
    index_ready: bool
    observed_at: datetime
    ttl_seconds: int
    provenance: tuple[str, ...]

    @classmethod
    def create(cls, **values: Any) -> "CapabilityHealthSnapshot":
        payload = dict(values)
        payload["tool_health"] = _canonicalize_health(payload["tool_health"])
        payload["provenance"] = tuple(payload["provenance"])
        return cls(snapshot_id=_snapshot_id(payload), **payload)

    def __post_init__(self) -> None:
        _require_text("snapshot_id", self.snapshot_id)
        health = _canonicalize_health(self.tool_health)
        if not isinstance(self.index_ready, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "index readiness must be boolean",
            )
        _require_aware("observed_at", self.observed_at)
        if (
            isinstance(self.ttl_seconds, bool)
            or not isinstance(self.ttl_seconds, int)
            or self.ttl_seconds <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "health snapshot TTL must be a positive integer",
            )
        provenance = _freeze_refs(self.provenance)
        object.__setattr__(self, "tool_health", health)
        object.__setattr__(self, "provenance", provenance)
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "snapshot_id"
        }
        if self.snapshot_id != _snapshot_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "capability health snapshot identity does not match its contents",
            )

    @property
    def expires_at(self) -> datetime:
        return self.observed_at + timedelta(seconds=self.ttl_seconds)

    @property
    def provider_versions(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                name: health.provider_version
                for name, health in self.tool_health.items()
            }
        )

    @property
    def provider_identities(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                name: health.provider_identity
                for name, health in self.tool_health.items()
            }
        )

    def is_fresh(self, now: datetime) -> bool:
        _require_aware("now", now)
        return self.observed_at <= now < self.expires_at


@dataclass(frozen=True, slots=True)
class CapabilityPreflightContext:
    health_snapshot: CapabilityHealthSnapshot
    expected_snapshot_id: str
    allowed_tool_names: frozenset[str]
    denied_tool_names: frozenset[str]
    now: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.health_snapshot, CapabilityHealthSnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "capability preflight requires a typed health snapshot",
            )
        _require_text("expected_snapshot_id", self.expected_snapshot_id)
        _require_aware("now", self.now)
        object.__setattr__(
            self,
            "allowed_tool_names",
            _canonicalize_names(self.allowed_tool_names),
        )
        object.__setattr__(
            self,
            "denied_tool_names",
            _canonicalize_names(self.denied_tool_names),
        )


@dataclass(frozen=True, slots=True)
class CapabilityHealthReport:
    snapshot_id: str
    expected_snapshot_id: str
    available: bool
    fresh: bool
    refresh_required: bool
    index_ready: bool
    allowed_tool_names: frozenset[str]
    denied_tool_names: frozenset[str]
    available_tool_names: tuple[str, ...]
    available_roles: frozenset[CausalRole]
    missing_roles: tuple[CausalRole, ...]
    provider_versions: Mapping[str, str]
    provider_identities: Mapping[str, str]
    failed_tools: Mapping[str, str]
    error_code: ErrorCode | None
    reason_code: str | None
    observed_at: datetime
    expires_at: datetime
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("snapshot_id", self.snapshot_id)
        _require_text("expected_snapshot_id", self.expected_snapshot_id)
        if not all(
            isinstance(value, bool)
            for value in (
                self.available,
                self.fresh,
                self.refresh_required,
                self.index_ready,
            )
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "capability report state must be boolean",
            )
        allowed = _canonicalize_names(self.allowed_tool_names)
        denied = _canonicalize_names(self.denied_tool_names)
        names = tuple(
            resolve_canonical_tool(name).canonical_name
            for name in self.available_tool_names
        )
        if len(names) != len(set(names)) or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "available tool names must be unique non-empty names",
            )
        roles = frozenset(CausalRole(role) for role in self.available_roles)
        missing_roles = tuple(CausalRole(role) for role in self.missing_roles)
        versions = dict(self.provider_versions)
        identities = dict(self.provider_identities)
        failed = dict(self.failed_tools)
        for mapping_name, values in (
            ("provider_versions", versions),
            ("provider_identities", identities),
            ("failed_tools", failed),
        ):
            if any(
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(value, str)
                or not value.strip()
                for key, value in values.items()
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{mapping_name} must contain non-empty names and values",
                )
        if set(identities) != set(versions):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "provider identity and version mappings must cover the same tools",
            )
        if self.available:
            if self.error_code is not None or self.reason_code is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "available capability reports cannot carry an error",
                )
        else:
            if self.error_code is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "unavailable capability reports require an error code",
                )
            _require_text("reason_code", self.reason_code)
        _require_aware("observed_at", self.observed_at)
        _require_aware("expires_at", self.expires_at)
        if self.expires_at <= self.observed_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "capability report expiry must follow observation time",
            )
        object.__setattr__(self, "available_tool_names", names)
        object.__setattr__(self, "allowed_tool_names", allowed)
        object.__setattr__(self, "denied_tool_names", denied)
        object.__setattr__(self, "available_roles", roles)
        object.__setattr__(self, "missing_roles", missing_roles)
        object.__setattr__(self, "provider_versions", MappingProxyType(versions))
        object.__setattr__(self, "provider_identities", MappingProxyType(identities))
        object.__setattr__(self, "failed_tools", MappingProxyType(failed))
        object.__setattr__(self, "provenance", _freeze_refs(self.provenance))

    def is_fresh(self, now: datetime) -> bool:
        _require_aware("now", now)
        return self.observed_at <= now < self.expires_at

    def to_trace_payload(self) -> Mapping[str, Any]:
        return freeze_value(
            {
                "health_snapshot_id": self.snapshot_id,
                "expected_health_snapshot_id": self.expected_snapshot_id,
                "available": self.available,
                "fresh": self.fresh,
                "refresh_required": self.refresh_required,
                "index_ready": self.index_ready,
                "allowed_tool_names": tuple(sorted(self.allowed_tool_names)),
                "denied_tool_names": tuple(sorted(self.denied_tool_names)),
                "available_tool_names": self.available_tool_names,
                "available_roles": tuple(
                    sorted(role.value for role in self.available_roles)
                ),
                "missing_roles": tuple(role.value for role in self.missing_roles),
                "provider_identities": self.provider_identities,
                "provider_versions": self.provider_versions,
                "failed_tools": self.failed_tools,
                "error_code": self.error_code.value if self.error_code else None,
                "reason_code": self.reason_code,
                "observed_at": self.observed_at.isoformat(),
                "expires_at": self.expires_at.isoformat(),
                "provenance": self.provenance,
            }
        )


def preflight_causal_capabilities(
    context: CapabilityPreflightContext,
) -> CapabilityHealthReport:
    if not isinstance(context, CapabilityPreflightContext):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal capability preflight requires a typed context",
        )
    snapshot = context.health_snapshot
    failed_tools: dict[str, str] = {}
    available_tools: list[str] = []
    available_roles: set[CausalRole] = set()
    for spec in CAUSAL_TOOL_SPECS:
        name = spec.canonical_name
        health = snapshot.tool_health.get(name)
        if name in context.denied_tool_names:
            failed_tools[name] = "deny_rule"
        elif name not in context.allowed_tool_names:
            failed_tools[name] = "acl_denied"
        elif health is None:
            failed_tools[name] = "health_missing"
        elif health.status is ToolHealthStatus.FAILED:
            failed_tools[name] = health.reason_code or "provider_probe_failed"
        elif not snapshot.index_ready and name in _INDEX_DEPENDENT_TOOLS:
            failed_tools[name] = "index_not_ready"
        else:
            available_tools.append(name)
            available_roles.add(spec.role)

    missing_roles = tuple(
        role for role in _HARD_CAUSAL_ROLES if role not in available_roles
    )
    fresh = snapshot.is_fresh(context.now)
    refresh_required = False
    error_code: ErrorCode | None = None
    reason_code: str | None = None
    if context.expected_snapshot_id != snapshot.snapshot_id:
        refresh_required = True
        error_code = ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
        reason_code = "health_snapshot_mismatch"
    elif not fresh:
        refresh_required = True
        error_code = ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
        reason_code = "health_snapshot_expired"
    elif missing_roles:
        error_code = ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
        reason_code = "required_roles_unavailable"

    return CapabilityHealthReport(
        snapshot_id=snapshot.snapshot_id,
        expected_snapshot_id=context.expected_snapshot_id,
        available=error_code is None,
        fresh=fresh,
        refresh_required=refresh_required,
        index_ready=snapshot.index_ready,
        allowed_tool_names=context.allowed_tool_names,
        denied_tool_names=context.denied_tool_names,
        available_tool_names=tuple(available_tools),
        available_roles=frozenset(available_roles),
        missing_roles=missing_roles,
        provider_versions=snapshot.provider_versions,
        provider_identities=snapshot.provider_identities,
        failed_tools=failed_tools,
        error_code=error_code,
        reason_code=reason_code,
        observed_at=snapshot.observed_at,
        expires_at=snapshot.expires_at,
        provenance=tuple(
            dict.fromkeys(
                (*snapshot.provenance, f"health_snapshot:{snapshot.snapshot_id}")
            )
        ),
    )


__all__ = [
    "CapabilityHealthReport",
    "CapabilityHealthSnapshot",
    "CapabilityPreflightContext",
    "preflight_causal_capabilities",
]
