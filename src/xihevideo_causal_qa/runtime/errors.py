from __future__ import annotations

from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import sha256_digest


ERROR_SCHEMA_VERSION = "1.1.0"


class ErrorCode(str, Enum):
    CONTRACT_INVALID = "contract_invalid"
    REVISION_MISMATCH = "revision_mismatch"
    TIMELINE_MISMATCH = "timeline_mismatch"
    INVALID_PHASE_TRANSITION = "invalid_phase_transition"
    CAUSAL_CAPABILITY_UNAVAILABLE = "causal_capability_unavailable"
    LOCALIZATION_UNAVAILABLE = "localization_unavailable"
    EMBEDDING_BEFORE_LOCALIZATION = "embedding_before_localization"
    CANDIDATE_UNVERIFIED = "candidate_unverified"
    CAUSAL_EVIDENCE_INCOMPLETE = "causal_evidence_incomplete"
    SUFFICIENCY_FAILED = "sufficiency_failed"
    UNKNOWN_TOOL_ALIAS = "unknown_tool_alias"
    OBSERVATION_INVALID = "observation_invalid"
    RETRIEVAL_CONTRACT_MISMATCH = "retrieval_contract_mismatch"
    INDEX_NOT_READY = "index_not_ready"
    MANIFEST_INVALID = "manifest_invalid"
    CAS_CONFLICT = "cas_conflict"
    PROBE_FAILED = "probe_failed"
    MEDIA_INVALID = "media_invalid"
    MAPPING_INVALID = "mapping_invalid"
    REVISION_NOT_READY = "revision_not_ready"
    CLEANUP_FAILED = "cleanup_failed"
    DEFINITION_INVALID = "definition_invalid"
    DUPLICATE_TERMINAL = "duplicate_terminal"
    REPLAY_INCOMPLETE = "replay_incomplete"
    RESOURCE_RELEASE_INCOMPLETE = "resource_release_incomplete"
    MIGRATION_CHECKSUM_MISMATCH = "migration_checksum_mismatch"
    UNKNOWN_MIGRATION = "unknown_migration"
    MIGRATION_FAILED = "migration_failed"
    PRIVATE_REASONING_FORBIDDEN = "private_reasoning_forbidden"
    INVALID_SEMANTIC_CONVERSION = "invalid_semantic_conversion"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_TERMINAL = "failed_terminal"
    STALE = "stale"
    PROJECTION_PENDING = "projection_pending"
    SEARCHED_COMPLETE = "searched_complete"
    NOT_INDEXED = "not_indexed"
    PARTIAL = "partial"
    DEGRADED_RETRIEVAL = "degraded_retrieval"
    AGENT_MODEL_UNAVAILABLE = "agent_model_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    INVALID = "invalid"
    UNRESOLVED = "unresolved"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"


ERROR_SCHEMA_DIGEST = sha256_digest(
    {
        "version": ERROR_SCHEMA_VERSION,
        "error_codes": tuple(code.value for code in ErrorCode),
        "execution_statuses": tuple(status.value for status in ExecutionStatus),
    }
)


class CausalQAError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class ContractError(CausalQAError, ValueError):
    pass


__all__ = [
    "CausalQAError",
    "ContractError",
    "ERROR_SCHEMA_DIGEST",
    "ERROR_SCHEMA_VERSION",
    "ErrorCode",
    "ExecutionStatus",
]
