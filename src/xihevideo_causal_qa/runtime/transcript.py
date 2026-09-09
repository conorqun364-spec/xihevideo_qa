"""Append-only transcript metadata for decisions and replay."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import canonical_json, freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


TRANSCRIPT_SCHEMA_VERSION = "1.0.0"
COMPACTION_VERSION = "transcript-compaction-v1"
_FORBIDDEN_METADATA_KEYS = frozenset(
    {
        "chain_of_thought",
        "private_reasoning",
        "hidden_thoughts",
        "raw_payload",
        "raw_observation",
        "media_bytes",
        "frames",
        "audio",
        "video",
    }
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _text(name: str, value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must be a non-empty string")
    return value.strip()


def _refs(name: str, value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    try:
        items = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must be a sequence") from exc
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must contain non-empty strings")
    return items


def _metadata(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript payload must be metadata mapping")
    keys = {str(key).lower() for key in value}
    forbidden = sorted(keys.intersection(_FORBIDDEN_METADATA_KEYS))
    if forbidden:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "complete observation payload cannot enter transcript",
            details={"forbidden_fields": forbidden},
        )
    try:
        encoded = canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript metadata must be JSON serializable") from exc
    if len(encoded.encode("utf-8")) > 64_000:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript metadata exceeds the bounded size")
    return freeze_value(dict(value))


@dataclass(frozen=True, slots=True)
class TranscriptEntry:
    transcript_entry_id: str
    run_id: str
    trace_id: str
    branch_id: str
    parent_entry_id: str | None
    sequence_no: int
    entry_kind: str
    phase: CausalPhase | None
    phase_id: str | None
    decision_id: str | None
    tool_call_id: str | None
    attempt_id: str | None
    artifact_id: str | None
    content_digest: str
    schema_version: str
    projection_version: str | None
    payload: Mapping[str, Any]
    provenance: tuple[str, ...]
    coverage_gaps: tuple[str, ...]
    redaction_version: str | None
    compaction_version: str | None
    error_code: ErrorCode | None
    previous_entry_digest: str | None
    entry_digest: str | None
    created_at: datetime = field(default_factory=_utc_now)

    @classmethod
    def create(cls, **values: Any) -> "TranscriptEntry":
        values.setdefault("transcript_entry_id", f"transcript-{uuid4().hex}")
        values.setdefault("branch_id", "main")
        values.setdefault("parent_entry_id", None)
        values.setdefault("sequence_no", 0)
        values.setdefault("phase", None)
        values.setdefault("phase_id", None)
        values.setdefault("decision_id", None)
        values.setdefault("tool_call_id", None)
        values.setdefault("attempt_id", None)
        values.setdefault("artifact_id", None)
        values.setdefault("projection_version", None)
        values.setdefault("redaction_version", None)
        values.setdefault("compaction_version", None)
        values.setdefault("error_code", None)
        values.setdefault("previous_entry_digest", None)
        values.setdefault("entry_digest", None)
        values.setdefault("created_at", _utc_now())
        return cls(**values)

    def __post_init__(self) -> None:
        for name in (
            "transcript_entry_id",
            "run_id",
            "trace_id",
            "branch_id",
            "entry_kind",
            "content_digest",
            "schema_version",
        ):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        for name in (
            "parent_entry_id",
            "phase_id",
            "decision_id",
            "tool_call_id",
            "attempt_id",
            "artifact_id",
            "projection_version",
            "redaction_version",
            "compaction_version",
            "previous_entry_digest",
            "entry_digest",
        ):
            object.__setattr__(self, name, _text(name, getattr(self, name), optional=True))
        if self.phase is not None:
            object.__setattr__(self, "phase", CausalPhase(self.phase))
        object.__setattr__(self, "payload", _metadata(self.payload))
        object.__setattr__(self, "provenance", _refs("provenance", self.provenance))
        object.__setattr__(self, "coverage_gaps", _refs("coverage_gaps", self.coverage_gaps))
        if self.error_code is not None:
            object.__setattr__(self, "error_code", ErrorCode(self.error_code))
        if isinstance(self.sequence_no, bool) or not isinstance(self.sequence_no, int) or self.sequence_no < 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript sequence_no must be non-negative")
        if self.created_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript created_at must be timezone-aware")
        if self.sequence_no == 0 and (self.previous_entry_digest or self.entry_digest):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "unpersisted transcript entries cannot carry chain fields")
        if self.sequence_no > 0 and self.entry_digest is not None:
            expected = sha256_digest(self._digest_payload())
            if self.entry_digest != expected:
                raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript entry digest does not match contents")

    def _digest_payload(self) -> Mapping[str, Any]:
        return {
            "transcript_entry_id": self.transcript_entry_id,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "branch_id": self.branch_id,
            "parent_entry_id": self.parent_entry_id,
            "sequence_no": self.sequence_no,
            "entry_kind": self.entry_kind,
            "phase": self.phase,
            "phase_id": self.phase_id,
            "decision_id": self.decision_id,
            "tool_call_id": self.tool_call_id,
            "attempt_id": self.attempt_id,
            "artifact_id": self.artifact_id,
            "content_digest": self.content_digest,
            "schema_version": self.schema_version,
            "projection_version": self.projection_version,
            "payload": self.payload,
            "provenance": self.provenance,
            "coverage_gaps": self.coverage_gaps,
            "redaction_version": self.redaction_version,
            "error_code": self.error_code,
            "previous_entry_digest": self.previous_entry_digest,
            "created_at": self.created_at,
        }

    def persist(self, *, sequence_no: int, previous_entry_digest: str | None) -> "TranscriptEntry":
        if self.sequence_no != 0 or self.entry_digest is not None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript entry was already persisted")
        candidate = replace(
            self,
            sequence_no=sequence_no,
            previous_entry_digest=previous_entry_digest,
        )
        return replace(candidate, entry_digest=sha256_digest(candidate._digest_payload()))


class TranscriptStore:
    def __init__(self, repository: Any, *, run_id: str, trace_id: str | None = None) -> None:
        self.repository = repository
        self.run_id = _text("run_id", run_id)
        self.trace_id = trace_id or ""

    def append_decision(self, trace_id: str, decision: Mapping[str, Any] | Any) -> TranscriptEntry:
        resolved_trace_id = _text("trace_id", trace_id)
        if isinstance(decision, Mapping):
            values = dict(decision)
        else:
            values = {
                name: getattr(decision, name)
                for name in getattr(decision, "__dataclass_fields__", {})
            }
        values.setdefault("run_id", self.run_id)
        values.setdefault("trace_id", resolved_trace_id)
        if values["run_id"] != self.run_id or values["trace_id"] != resolved_trace_id:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "transcript decision identity does not match its store")
        values.setdefault("entry_kind", "decision")
        values.setdefault("content_digest", sha256_digest(values.get("payload", {})))
        values.setdefault("schema_version", TRANSCRIPT_SCHEMA_VERSION)
        values.setdefault("payload", {})
        values.setdefault("provenance", (f"runtime:trace:{resolved_trace_id}",))
        values.setdefault("coverage_gaps", ())
        entry = TranscriptEntry.create(**values)
        return self.repository.append_transcript_entry(entry)

    def list_entries(self, *, branch_id: str = "main") -> tuple[TranscriptEntry, ...]:
        return self.repository.list_transcript_entries(run_id=self.run_id, branch_id=branch_id)

    def compact(self, *, max_entries: int) -> tuple[TranscriptEntry, ...]:
        if max_entries < 1:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "max_entries must be positive")
        entries = self.list_entries()
        selected = entries if len(entries) <= max_entries else entries[-max_entries:]
        return tuple(
            replace(
                entry,
                compaction_version=COMPACTION_VERSION,
            )
            for entry in selected
        )


def append_decision(
    trace_id: str,
    decision: Mapping[str, Any],
    *,
    store: TranscriptStore,
) -> TranscriptEntry:
    return store.append_decision(trace_id, decision)


__all__ = [
    "COMPACTION_VERSION",
    "TRANSCRIPT_SCHEMA_VERSION",
    "TranscriptEntry",
    "TranscriptStore",
    "append_decision",
]
