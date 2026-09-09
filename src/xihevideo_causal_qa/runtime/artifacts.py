"""Observation artifacts and bounded model projections.

The runtime stores complete observations as immutable objects and exposes only
small, redacted projections to a model.  Artifact byte deletion remains owned
by the media/storage phase; this module only writes, reads, and leases refs.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import canonical_json, freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
    ArtifactStorePort,
)


OBSERVATION_SCHEMA_VERSION = "1.0.0"
PROJECTION_SCHEMA_VERSION = "projection-v1"
SUPPORTED_PROJECTION_VERSIONS = frozenset({PROJECTION_SCHEMA_VERSION, "1.0.0"})
REDACTION_VERSION = "redaction-v1"
_PRIVATE_KEYS = frozenset(
    {
        "chain_of_thought",
        "private_reasoning",
        "hidden_thoughts",
        "model_private_reasoning",
    }
)
_SECRET_KEY_PARTS = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "token",
        "password",
        "cookie",
        "secret",
    }
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _freeze_refs(name: str, values: object, *, required: bool = False) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    try:
        refs = tuple(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a sequence",
        ) from exc
    if required and not refs:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
        )
    if any(not isinstance(item, str) or not item.strip() for item in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain only non-empty references",
        )
    return refs


def _json_safe(value: Any) -> Any:
    """Convert arbitrary observation values to deterministic JSON data."""

    if isinstance(value, bytes):
        return {
            "__runtime_binary__": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(item) for item in value), key=canonical_json)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    raise ContractError(
        ErrorCode.OBSERVATION_INVALID,
        "observation payload contains a value that cannot be serialized",
        details={"type": type(value).__name__},
    )


def _raw_payload_bytes(observation: "Observation") -> bytes:
    envelope = {
        "schema_version": observation.schema_version,
        "observation_id": observation.observation_id,
        "scope_digest": observation.scope.digest(),
        "payload": _json_safe(observation.payload),
    }
    return canonical_json(envelope).encode("utf-8")


def _bytes_digest(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


@dataclass(frozen=True, slots=True)
class Observation:
    observation_id: str
    run_id: str
    trace_id: str
    scope: ScopeContext
    phase: CausalPhase
    phase_id: str
    tool_call_id: str
    attempt_id: str
    payload: Any
    source_refs: tuple[str, ...]
    provenance: tuple[str, ...]
    coverage_gaps: tuple[str, ...] = ()
    error_code: ErrorCode | None = None
    schema_version: str = OBSERVATION_SCHEMA_VERSION
    projection_version: str = PROJECTION_SCHEMA_VERSION
    created_at: datetime = field(default_factory=_utc_now)

    @classmethod
    def create(cls, **values: Any) -> "Observation":
        if "observation_id" not in values:
            values["observation_id"] = f"observation-{uuid4().hex}"
        return cls(**values)

    def __post_init__(self) -> None:
        for name in (
            "observation_id",
            "run_id",
            "trace_id",
            "phase_id",
            "tool_call_id",
            "attempt_id",
            "schema_version",
            "projection_version",
        ):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "observations require a typed revision scope",
            )
        object.__setattr__(self, "phase", CausalPhase(self.phase))
        object.__setattr__(self, "source_refs", _freeze_refs("source_refs", self.source_refs, required=True))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance, required=True))
        object.__setattr__(self, "coverage_gaps", _freeze_refs("coverage_gaps", self.coverage_gaps))
        if self.error_code is not None:
            object.__setattr__(self, "error_code", ErrorCode(self.error_code))
        if self.created_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "observation created_at must be timezone-aware")
        # Validate serialization at construction time so artifact writes cannot fail halfway through.
        object.__setattr__(self, "payload", freeze_value(_json_safe(self.payload)))

    def digest(self) -> str:
        return sha256_digest(
            {
                "schema_version": self.schema_version,
                "observation_id": self.observation_id,
                "run_id": self.run_id,
                "trace_id": self.trace_id,
                "scope": self.scope,
                "phase": self.phase,
                "phase_id": self.phase_id,
                "tool_call_id": self.tool_call_id,
                "attempt_id": self.attempt_id,
                "payload": self.payload,
                "source_refs": self.source_refs,
                "provenance": self.provenance,
                "coverage_gaps": self.coverage_gaps,
                "error_code": self.error_code,
            }
        )


@dataclass(frozen=True, slots=True)
class ObservationArtifactRef:
    observation: Observation
    artifact_ref: ArtifactRef
    lease: ArtifactLease | None

    @property
    def observation_id(self) -> str:
        return self.observation.observation_id


def _model_visible_value(value: Any) -> Any:
    """Return ordinary JSON-shaped values for model-facing consumers."""

    if isinstance(value, Mapping):
        return {str(key): _model_visible_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_model_visible_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_model_visible_value(item) for item in sorted(value, key=canonical_json)]
    return value


@dataclass(frozen=True, slots=True)
class ModelObservation:
    status: ExecutionStatus
    payload: Mapping[str, Any]
    artifact_ref: ArtifactRef
    projection_version: str
    redaction_version: str
    content_digest: str
    has_more: bool = False
    next_page_token: str | None = None
    error_code: ErrorCode | None = None
    truncated: bool = False
    is_canonical_evidence: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        if not isinstance(self.artifact_ref, ArtifactRef):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "model observations require an ArtifactRef")
        if not isinstance(self.payload, Mapping):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "model observation payload must be a mapping")
        object.__setattr__(self, "payload", _model_visible_value(self.payload))
        if self.error_code is not None:
            object.__setattr__(self, "error_code", ErrorCode(self.error_code))
        if self.is_canonical_evidence:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "model projections cannot claim canonical evidence authority",
            )


def _lease_for(ref: ArtifactRef, observation: Observation) -> ArtifactLease:
    acquired = observation.created_at
    return ArtifactLease.create(
        artifact_id=ref.artifact_id,
        owner_id=f"runtime:{observation.run_id}:{observation.observation_id}",
        acquired_at=acquired,
        expires_at=acquired + timedelta(hours=1),
    )


def store_observation_with_lease(
    observation: Observation,
    artifact_store: ArtifactStorePort,
) -> ObservationArtifactRef:
    if not isinstance(observation, Observation):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "store_observation requires an Observation")
    payload = _raw_payload_bytes(observation)
    digest = _bytes_digest(payload)
    storage_key = (
        f"runtime-observations/{observation.scope.tenant_id}/"
        f"{observation.scope.video_id}/{observation.observation_id}.json"
    )
    reference = ArtifactRef.create(
        kind=ArtifactKind.RUNTIME_OBSERVATION,
        scope=observation.scope,
        storage_key=storage_key,
        content_digest=digest,
        size_bytes=len(payload),
        media_type="application/json",
        source_refs=tuple(dict.fromkeys((*observation.source_refs, f"observation:{observation.observation_id}"))),
        provenance=observation.provenance,
        created_at=observation.created_at,
    )
    stored = artifact_store.put(payload, reference)
    if not isinstance(stored, ArtifactRef) or stored != reference:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "artifact store changed the immutable observation reference",
        )
    lease = _lease_for(reference, observation)
    acquired = artifact_store.acquire_lease(lease)
    if not isinstance(acquired, ArtifactLease) or acquired.lease_id != lease.lease_id:
        raise ContractError(ErrorCode.RESOURCE_RELEASE_INCOMPLETE, "artifact lease acquisition was not confirmed")
    return ObservationArtifactRef(observation=observation, artifact_ref=reference, lease=acquired)


def store_observation(observation: Observation, artifact_store: ArtifactStorePort) -> ArtifactRef:
    """Persist a complete observation and return only its immutable reference."""

    return store_observation_with_lease(observation, artifact_store).artifact_ref


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping) and "__runtime_binary__" in value:
        return "[BINARY_ARTIFACT]"
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key.lower() in _PRIVATE_KEYS:
                raise ContractError(
                    ErrorCode.PRIVATE_REASONING_FORBIDDEN,
                    "model-private reasoning cannot enter a projection",
                    details={"field": key},
                )
            lowered = key.lower()
            if any(part in lowered for part in _SECRET_KEY_PARTS):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str) and value.startswith("sha256:"):
        return value
    return value


def _sort_and_page(payload: Any, budget: Mapping[str, Any]) -> tuple[dict[str, Any], bool, str | None, bool]:
    max_items = int(budget.get("max_items", budget.get("page_size", 32)))
    max_chars = int(budget.get("max_chars", 8_000))
    if max_items < 1 or max_chars < 1:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "projection budgets must be positive")
    page_token = budget.get("page_token")
    offset = 0
    digest = sha256_digest(payload).split(":", 1)[1][:16]
    if page_token:
        if not isinstance(page_token, str) or not page_token.startswith("p:"):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "projection page token is invalid")
        parts = page_token.split(":")
        if len(parts) != 3 or parts[2] != digest:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "projection page token does not match the artifact")
        try:
            offset = int(parts[1])
        except ValueError as exc:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "projection page token is invalid") from exc
        if offset < 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "projection page token is invalid")

    def stable_items(value: Any) -> Any:
        if isinstance(value, list):
            copied = [stable_items(item) for item in value]
            if copied and all(isinstance(item, Mapping) and "id" in item for item in copied):
                return sorted(copied, key=lambda item: str(item["id"]))
            return copied
        if isinstance(value, Mapping):
            return {str(key): stable_items(item) for key, item in value.items()}
        return value

    normalized = stable_items(payload)
    if isinstance(normalized, list):
        values = normalized
        selected = values[offset : offset + max_items]
        projected: Any = {"items": selected}
        end = offset + len(selected)
        has_more = end < len(values)
    elif isinstance(normalized, Mapping) and isinstance(normalized.get("items"), list):
        values = list(normalized["items"])
        selected = values[offset : offset + max_items]
        projected = dict(normalized)
        projected["items"] = selected
        end = offset + len(selected)
        has_more = end < len(values)
    else:
        projected = normalized if isinstance(normalized, Mapping) else {"value": normalized}
        has_more = False
        end = offset

    encoded = canonical_json(projected)
    truncated = len(encoded) > max_chars
    if truncated:
        # Keep structural metadata and make truncation explicit; never pretend the
        # shortened value is the complete canonical observation.
        projected = {
            "projection_status": "truncated",
            "content_digest": _bytes_digest(encoded.encode("utf-8")),
        }
        has_more = True
    next_token = f"p:{end}:{digest}" if has_more else None
    return dict(projected), has_more, next_token, truncated


def project_for_model(
    artifact_ref: ArtifactRef,
    projection_version: str,
    budget: Mapping[str, Any] | None,
    *,
    artifact_store: ArtifactStorePort,
) -> ModelObservation:
    if not isinstance(artifact_ref, ArtifactRef):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "project_for_model requires an ArtifactRef")
    if projection_version not in SUPPORTED_PROJECTION_VERSIONS:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "projection version is not supported",
            details={"projection_version": projection_version},
        )
    try:
        raw = artifact_store.read(artifact_ref)
    except (FileNotFoundError, KeyError, OSError) as exc:
        return ModelObservation(
            status=ExecutionStatus.PROJECTION_PENDING,
            payload={},
            artifact_ref=artifact_ref,
            projection_version=projection_version,
            redaction_version=REDACTION_VERSION,
            content_digest=artifact_ref.content_digest,
            error_code=ErrorCode.REPLAY_INCOMPLETE,
        )
    if not isinstance(raw, bytes) or _bytes_digest(raw) != artifact_ref.content_digest:
        return ModelObservation(
            status=ExecutionStatus.UNRESOLVED,
            payload={},
            artifact_ref=artifact_ref,
            projection_version=projection_version,
            redaction_version=REDACTION_VERSION,
            content_digest=artifact_ref.content_digest,
            error_code=ErrorCode.REPLAY_INCOMPLETE,
        )
    try:
        envelope = json.loads(raw.decode("utf-8"))
        payload = envelope["payload"]
        redacted = _redact(payload)
        projected, has_more, next_token, truncated = _sort_and_page(
            redacted,
            {} if budget is None else budget,
        )
    except ContractError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return ModelObservation(
            status=ExecutionStatus.UNRESOLVED,
            payload={},
            artifact_ref=artifact_ref,
            projection_version=projection_version,
            redaction_version=REDACTION_VERSION,
            content_digest=artifact_ref.content_digest,
            error_code=ErrorCode.REPLAY_INCOMPLETE,
        )
    return ModelObservation(
        status=ExecutionStatus.SUCCEEDED,
        payload=projected,
        artifact_ref=artifact_ref,
        projection_version=projection_version,
        redaction_version=REDACTION_VERSION,
        content_digest=artifact_ref.content_digest,
        has_more=has_more,
        next_page_token=next_token,
        truncated=truncated,
    )


__all__ = [
    "OBSERVATION_SCHEMA_VERSION",
    "PROJECTION_SCHEMA_VERSION",
    "REDACTION_VERSION",
    "ModelObservation",
    "Observation",
    "ObservationArtifactRef",
    "project_for_model",
    "store_observation",
    "store_observation_with_lease",
]
