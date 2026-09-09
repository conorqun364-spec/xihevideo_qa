from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class ResourceClass(str, Enum):
    CPU = "cpu"
    IO = "io"
    VECTOR = "vector"
    MODEL = "model"


class RetryPolicy(str, Enum):
    NEVER = "never"
    IDEMPOTENT_ONCE = "idempotent_once"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_texts(name: str, values: tuple[str, ...], *, required: bool) -> tuple[str, ...]:
    frozen = tuple(values)
    if required and not frozen:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one value",
        )
    if len(frozen) != len(set(frozen)) or any(
        not isinstance(value, str) or not value.strip() for value in frozen
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain unique non-empty strings",
        )
    return frozen


@dataclass(frozen=True, slots=True)
class CanonicalToolSpec:
    canonical_name: str
    aliases: tuple[str, ...]
    role: CausalRole
    allowed_phases: tuple[CausalPhase, ...]
    input_schema_version: str
    output_schema_version: str
    timeout_ms: int
    resource_class: ResourceClass
    idempotency_key_fields: tuple[str, ...]
    retry_policy: RetryPolicy
    evidence_kind: str
    revision_policy: str
    projection_version: str

    def __post_init__(self) -> None:
        for name in (
            "canonical_name",
            "input_schema_version",
            "output_schema_version",
            "evidence_kind",
            "revision_policy",
            "projection_version",
        ):
            _require_text(name, getattr(self, name))
        aliases = _freeze_texts("aliases", self.aliases, required=False)
        if self.canonical_name in aliases:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool names must not be repeated as aliases",
            )
        phases = tuple(CausalPhase(phase) for phase in self.allowed_phases)
        if not phases or len(phases) != len(set(phases)):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "allowed_phases must contain unique causal phases",
            )
        if isinstance(self.timeout_ms, bool) or not isinstance(self.timeout_ms, int) or self.timeout_ms <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "timeout_ms must be a positive integer",
            )
        object.__setattr__(self, "aliases", aliases)
        object.__setattr__(self, "role", CausalRole(self.role))
        object.__setattr__(self, "allowed_phases", phases)
        object.__setattr__(self, "resource_class", ResourceClass(self.resource_class))
        object.__setattr__(self, "retry_policy", RetryPolicy(self.retry_policy))
        object.__setattr__(
            self,
            "idempotency_key_fields",
            _freeze_texts(
                "idempotency_key_fields",
                self.idempotency_key_fields,
                required=True,
            ),
        )
        if self.revision_policy != "exact_query_snapshot":
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal tools must use the exact frozen query snapshot",
            )

    def audit_record(self) -> Mapping[str, Any]:
        return {
            "canonical_name": self.canonical_name,
            "aliases": self.aliases,
            "role": self.role.value,
            "allowed_phases": tuple(phase.value for phase in self.allowed_phases),
            "input_schema_version": self.input_schema_version,
            "output_schema_version": self.output_schema_version,
            "timeout_ms": self.timeout_ms,
            "resource_class": self.resource_class.value,
            "idempotency_key_fields": self.idempotency_key_fields,
            "retry_policy": self.retry_policy.value,
            "evidence_kind": self.evidence_kind,
            "revision_policy": self.revision_policy,
            "projection_version": self.projection_version,
        }


__all__ = ["CanonicalToolSpec", "ResourceClass", "RetryPolicy"]
