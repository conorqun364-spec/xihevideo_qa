"""Deterministic replay and conservative runtime recovery.

This module owns runtime control-plane decisions only.  It never calls a
provider during replay and never deletes artifact bytes; artifact retention and
garbage collection remain storage/media responsibilities.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    GlobalTimeSpan,
    PolicySnapshot,
    QueryRequest,
    QuerySnapshot,
    build_query_snapshot,
)
from xihevideo_causal_qa.runtime.artifacts import project_for_model
from xihevideo_causal_qa.runtime.attempts import ToolAttemptTerminal
from xihevideo_causal_qa.runtime.definitions import AgentDefinition
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from xihevideo_causal_qa.runtime.run import AgentRun
from xihevideo_causal_qa.runtime.telemetry import RuntimeTelemetry
from xihevideo_causal_qa.runtime.transcript import TranscriptStore
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef


Clock = Callable[[], datetime]
LeaseProbe = Callable[[str], bool | None]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _required_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


@dataclass(frozen=True, slots=True)
class ReplayResult:
    run_id: str
    trace_id: str
    status: ExecutionStatus
    complete: bool
    ledger_digest: str
    trace_digest: str
    answer_envelope: Mapping[str, Any] = field(default_factory=dict)
    missing_artifact_ids: tuple[str, ...] = ()
    phase_results: tuple[Mapping[str, Any], ...] = ()
    error_code: ErrorCode | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        object.__setattr__(
            self,
            "answer_envelope",
            dict(self.answer_envelope),
        )
        object.__setattr__(self, "missing_artifact_ids", tuple(self.missing_artifact_ids))
        object.__setattr__(
            self,
            "phase_results",
            tuple(dict(item) for item in self.phase_results),
        )
        if self.error_code is not None:
            object.__setattr__(self, "error_code", ErrorCode(self.error_code))


@dataclass(frozen=True, slots=True)
class RecoveryAction:
    action: str
    target_id: str
    run_id: str
    safe: bool
    reason_code: ErrorCode | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required_text("action", self.action)
        _required_text("target_id", self.target_id)
        _required_text("run_id", self.run_id)
        if not isinstance(self.safe, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "recovery safe must be boolean")
        if self.reason_code is not None:
            object.__setattr__(self, "reason_code", ErrorCode(self.reason_code))
        object.__setattr__(self, "details", dict(self.details))


class RuntimeSupervisor:
    """Runtime supervisor with read-only replay and idempotent reconciliation."""

    def __init__(
        self,
        repository: Any,
        *,
        artifact_store: Any | None = None,
        provider: Any | None = None,
        stale_after: timedelta = timedelta(minutes=5),
        lease_probe: LeaseProbe | None = None,
        clock: Clock = _utc_now,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if not hasattr(repository, "connection"):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "RuntimeSupervisor requires a runtime repository",
            )
        if stale_after <= timedelta(0):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "stale_after must be positive",
            )
        self.repository = repository
        self.artifact_store = artifact_store
        # Kept for the explicit invariant that replay must not use it.
        self.provider = provider
        self.stale_after = stale_after
        self.lease_probe = lease_probe
        self.clock = clock
        self.telemetry = telemetry or RuntimeTelemetry(clock=clock)

    def replay_run(self, run_id: str, mode: str = "read_only") -> ReplayResult:
        resolved_run_id = _required_text("run_id", run_id)
        if mode != "read_only":
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "runtime replay only supports read_only mode",
                details={"mode": mode},
            )
        run = self.repository.get_run(resolved_run_id)
        ledger = self.repository.list_ledger(run_id=resolved_run_id)
        transcript = self.repository.list_transcript_entries(run_id=resolved_run_id)
        refs = self.repository.list_observation_artifact_refs(run_id=resolved_run_id)

        ledger_material = tuple(
            {
                "sequence_no": entry.sequence_no,
                "entry_digest": entry.entry_digest,
                "subject_kind": entry.subject_kind.value,
                "subject_id": entry.subject_id,
                "status": entry.status.value,
            }
            for entry in ledger
        )
        ledger_digest = sha256_digest(ledger_material)

        answer: dict[str, Any] = {}
        phase_results: list[Mapping[str, Any]] = []
        for entry in transcript:
            if entry.phase is not None:
                phase_results.append(
                    {
                        "sequence_no": entry.sequence_no,
                        "entry_kind": entry.entry_kind,
                        "phase": entry.phase.value,
                        "phase_id": entry.phase_id,
                        "content_digest": entry.content_digest,
                        "error_code": (
                            entry.error_code.value if entry.error_code else None
                        ),
                    }
                )
            candidate = entry.payload.get("answer_envelope")
            if isinstance(candidate, Mapping):
                answer = dict(candidate)

        missing: set[str] = set()
        artifact_material: list[Mapping[str, Any]] = []
        snapshot = self._load_snapshot(resolved_run_id)
        for row in refs:
            artifact_id = str(row["artifact_id"])
            artifact_material.append(
                {
                    "artifact_id": artifact_id,
                    "content_digest": row["content_digest"],
                    "created_at": row["created_at"],
                    "observation_id": row["observation_id"],
                }
            )
            if self.artifact_store is None:
                missing.add(artifact_id)
                continue
            try:
                reference = self._artifact_ref_from_row(row, snapshot.scope)
                projected = project_for_model(
                    reference,
                    row["projection_version"] or "projection-v1",
                    {},
                    artifact_store=self.artifact_store,
                )
                if projected.error_code is not None:
                    missing.add(artifact_id)
            except (ContractError, KeyError, TypeError, ValueError, OSError):
                missing.add(artifact_id)

        referenced_by_answer = self._answer_artifact_ids(answer)
        known_ids = {str(row["artifact_id"]) for row in refs}
        missing.update(referenced_by_answer.difference(known_ids))

        transcript_material = tuple(
            {
                "sequence_no": entry.sequence_no,
                "entry_digest": entry.entry_digest,
                "entry_kind": entry.entry_kind,
                "artifact_id": entry.artifact_id,
                "content_digest": entry.content_digest,
            }
            for entry in transcript
        )
        trace_digest = sha256_digest(
            {
                "run_id": run.run_id,
                "trace_id": run.trace_id,
                "transcript": transcript_material,
                "artifacts": tuple(artifact_material),
            }
        )

        complete = not missing
        error_code = ErrorCode.REPLAY_INCOMPLETE if not complete else None
        status = run.status if complete else ExecutionStatus.UNRESOLVED
        if not complete:
            # A partial replay must never present a previously recorded answer
            # as if its evidence were still available.
            answer = {}
        self.telemetry.increment("replay.total")
        self.telemetry.increment("replay.complete" if complete else "replay.incomplete")
        return ReplayResult(
            run_id=run.run_id,
            trace_id=run.trace_id,
            status=status,
            complete=complete,
            ledger_digest=ledger_digest,
            trace_digest=trace_digest,
            answer_envelope=answer,
            missing_artifact_ids=tuple(sorted(missing)),
            phase_results=tuple(phase_results),
            error_code=error_code,
        )

    def reexecute_run(
        self,
        run_id: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> AgentRun:
        resolved_run_id = _required_text("run_id", run_id)
        old_run = self.repository.get_run(resolved_run_id)
        values = {} if overrides is None else dict(overrides)
        reason = values.pop("reason", "manual_reexecute")
        reason = _required_text("reason", reason)
        # Keep the public reexecute spelling compatible with the older
        # AgentService policy surface while still mapping only to frozen
        # policy fields.
        for alias, canonical in (("model_id", "main_model_id"), ("model_version", "main_model_version")):
            if alias not in values:
                continue
            if canonical in values and values[canonical] != values[alias]:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "reexecute model override aliases disagree",
                    details={"alias": alias, "canonical": canonical},
                )
            values[canonical] = values.pop(alias)
        forbidden = {
            "scope",
            "tenant_id",
            "organization_id",
            "video_id",
            "revision_id",
            "trace_id",
            "run_id",
            "query_snapshot_id",
        }
        illegal = sorted(forbidden.intersection(values))
        if illegal:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "reexecute cannot override trusted identity or scope",
                details={"fields": tuple(illegal)},
            )

        snapshot = self._load_snapshot(resolved_run_id)
        definition = self._load_definition(old_run.definition_hash)
        policy_values: dict[str, Any] = {
            "policy_version": snapshot.policy_version,
            "retrieval_profile_version": snapshot.retrieval_profile_version,
            "adaptive_candidate_policy_id": snapshot.adaptive_candidate_policy_id,
            "adaptive_candidate_policy_version": snapshot.adaptive_candidate_policy_version,
            "sufficiency_policy_version": snapshot.sufficiency_policy_version,
            "main_model_id": snapshot.main_model_id,
            "main_model_version": snapshot.main_model_version,
            "allowed_tools_digest": snapshot.allowed_tools_digest,
            "deadline": snapshot.deadline,
            "budget": dict(snapshot.budget),
        }
        allowed_policy_overrides = {
            "policy_version",
            "retrieval_profile_version",
            "adaptive_candidate_policy_id",
            "adaptive_candidate_policy_version",
            "sufficiency_policy_version",
            "main_model_id",
            "main_model_version",
            "allowed_tools_digest",
            "deadline",
            "budget",
        }
        unknown = sorted(set(values).difference(allowed_policy_overrides))
        if unknown:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "reexecute override is not part of the frozen query policy",
                details={"fields": tuple(unknown)},
            )
        policy_values.update(values)
        policy_values["deadline"] = self._coerce_datetime(
            "deadline", policy_values["deadline"]
        )
        if not isinstance(policy_values["budget"], Mapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "reexecute budget override must be a mapping",
            )

        request_id = f"{old_run.request_id}:reexecute"
        identity = self.repository.reserve_run_identity(request_id)
        new_snapshot = build_query_snapshot(
            QueryRequest(
                run_id=identity.run_id,
                original_user_query_text=snapshot.original_user_query_text,
                optional_query_rewrites=tuple(snapshot.optional_query_rewrites),
                scope=snapshot.scope,
                search_span=snapshot.search_span,
                media_fingerprint=snapshot.media_fingerprint,
                base_index_revision=snapshot.base_index_revision,
                index_generations=tuple(snapshot.index_generations),
                created_at=snapshot.created_at,
            ),
            PolicySnapshot(**policy_values),
        )
        new_run = self.repository.create_run(
            new_snapshot,
            definition,
            identity,
            parent_run_id=old_run.run_id,
            reexecutes_run_id=old_run.run_id,
        )
        TranscriptStore(
            self.repository,
            run_id=new_run.run_id,
            trace_id=new_run.trace_id,
        ).append_decision(
            new_run.trace_id,
            {
                "entry_kind": "reexecute",
                "content_digest": sha256_digest(
                    {
                        "source_run_id": old_run.run_id,
                        "reason": reason,
                        "overrides": values,
                    }
                ),
                "payload": {
                    "source_run_id": old_run.run_id,
                    "reason": reason,
                    "overrides": values,
                    "reexecutes_run_id": old_run.run_id,
                },
                "provenance": (
                    f"runtime:reexecute:{old_run.run_id}",
                    "runtime:supervisor",
                ),
                "coverage_gaps": (),
                "created_at": new_run.created_at,
            },
        )
        self.telemetry.increment("run.reexecute")
        return new_run

    def supervisor_reconcile(self, now: datetime | None = None) -> tuple[RecoveryAction, ...]:
        observed_at = self.clock() if now is None else now
        if observed_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "reconcile time must be timezone-aware")
        actions: list[RecoveryAction] = []
        connection = self.repository.connection
        rows = connection.execute(
            """
            SELECT run_id, status, heartbeat_at, lease_id
            FROM agent_runs
            WHERE status IN (?, ?)
            ORDER BY run_id
            """,
            (ExecutionStatus.PENDING.value, ExecutionStatus.RUNNING.value),
        ).fetchall()
        for row in rows:
            if row["status"] != ExecutionStatus.RUNNING.value:
                continue
            heartbeat = _timestamp(row["heartbeat_at"])
            if heartbeat is not None and observed_at - heartbeat <= self.stale_after:
                continue
            run_id = row["run_id"]
            run_actions, blocked = self._recover_stale_run(run_id, observed_at)
            actions.extend(run_actions)
            if blocked:
                continue
            try:
                current = self.repository.get_run(run_id)
                if current.status is ExecutionStatus.RUNNING:
                    self.repository.finish_run(
                        run_id,
                        ExecutionStatus.ORPHANED,
                        reason_code=ErrorCode.ORPHANED.value,
                    )
                    actions.append(
                        RecoveryAction(
                            action="orphan_run",
                            target_id=run_id,
                            run_id=run_id,
                            safe=True,
                            reason_code=ErrorCode.ORPHANED,
                            details={"observed_at": observed_at.isoformat()},
                        )
                    )
                    self.telemetry.increment("recovery.orphan_run")
            except ContractError as exc:
                if exc.code is not ErrorCode.DUPLICATE_TERMINAL:
                    raise

        actions.extend(self._inspect_partial_artifacts(observed_at))
        return tuple(actions)

    def _recover_stale_run(
        self,
        run_id: str,
        observed_at: datetime,
    ) -> tuple[list[RecoveryAction], bool]:
        actions: list[RecoveryAction] = []
        blocked = False
        attempts = self.repository.list_attempts(run_id=run_id)
        for attempt in attempts:
            if attempt.status not in {ExecutionStatus.PENDING, ExecutionStatus.RUNNING}:
                continue
            if attempt.lease_id is not None and self.lease_probe is not None:
                probe = self.lease_probe(attempt.lease_id)
                if probe is not True:
                    blocked = True
                    actions.append(
                        RecoveryAction(
                            action="protect_lease",
                            target_id=attempt.lease_id,
                            run_id=run_id,
                            safe=False,
                            reason_code=ErrorCode.RESOURCE_RELEASE_INCOMPLETE,
                            details={
                                "attempt_id": attempt.attempt_id,
                                "probe_result": probe,
                            },
                        )
                    )
                    self.telemetry.increment("recovery.protected_lease")
                    continue
            finished_at = max(
                observed_at,
                attempt.created_at,
                attempt.started_at or attempt.created_at,
            )
            terminal = ToolAttemptTerminal(
                status=ExecutionStatus.ORPHANED,
                output_digest=None,
                budget_after=attempt.budget_after,
                reason_code=ErrorCode.ORPHANED.value,
                error_code=ErrorCode.ORPHANED,
                provider_call_id=attempt.provider_call_id,
                resource_id=attempt.resource_id,
                lease_id=attempt.lease_id,
                finished_at=finished_at,
            )
            try:
                self.repository.finish_attempt(attempt.attempt_id, terminal)
            except ContractError as exc:
                if exc.code is ErrorCode.DUPLICATE_TERMINAL:
                    continue
                raise
            actions.append(
                RecoveryAction(
                    action="orphan_attempt",
                    target_id=attempt.attempt_id,
                    run_id=run_id,
                    safe=True,
                    reason_code=ErrorCode.ORPHANED,
                    details={"tool_call_id": attempt.tool_call_id},
                )
            )
            self.telemetry.increment("recovery.orphan_attempt")
        return actions, blocked

    def _inspect_partial_artifacts(
        self,
        observed_at: datetime,
    ) -> tuple[RecoveryAction, ...]:
        if self.artifact_store is None:
            return ()
        actions: list[RecoveryAction] = []
        rows = self.repository.list_observation_artifact_refs()
        for row in rows:
            try:
                snapshot = self._load_snapshot(row["run_id"])
                reference = self._artifact_ref_from_row(row, snapshot.scope)
                raw = self.artifact_store.read(reference)
                expected = reference.content_digest.split(":", 1)[1]
                import hashlib

                if hashlib.sha256(raw).hexdigest() == expected:
                    continue
            except (ContractError, KeyError, OSError, TypeError, ValueError):
                pass
            actions.append(
                RecoveryAction(
                    action="report_partial_artifact",
                    target_id=str(row["artifact_id"]),
                    run_id=str(row["run_id"]),
                    safe=False,
                    reason_code=ErrorCode.REPLAY_INCOMPLETE,
                    details={"observed_at": observed_at.isoformat()},
                )
            )
        return tuple(actions)

    def _load_snapshot(self, run_id: str) -> QuerySnapshot:
        row = self.repository.connection.execute(
            "SELECT query_snapshot_json, query_snapshot_digest FROM agent_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "AgentRun snapshot does not exist")
        try:
            raw = json.loads(row["query_snapshot_json"])
            if not isinstance(raw, Mapping):
                raise TypeError("snapshot JSON must be an object")
            values = dict(raw)
            values["scope"] = ScopeContext(**dict(values["scope"]))
            values["search_span"] = GlobalTimeSpan(**dict(values["search_span"]))
            for name in ("optional_query_rewrites", "rewrite_digests", "index_generations"):
                values[name] = tuple(values[name])
            values["deadline"] = self._coerce_datetime("deadline", values["deadline"])
            values["created_at"] = self._coerce_datetime("created_at", values["created_at"])
            snapshot = QuerySnapshot(**values)
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted query snapshot is invalid",
                details={"run_id": run_id},
            ) from exc
        if snapshot.digest() != row["query_snapshot_digest"]:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted query snapshot digest does not match",
                details={"run_id": run_id},
            )
        return snapshot

    def _load_definition(self, definition_hash: str) -> AgentDefinition:
        row = self.repository.connection.execute(
            "SELECT definition_json FROM agent_definitions WHERE definition_hash = ?",
            (definition_hash,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted agent definition does not exist",
                details={"definition_hash": definition_hash},
            )
        try:
            definition = AgentDefinition.from_mapping(json.loads(row["definition_json"]))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted agent definition is invalid",
                details={"definition_hash": definition_hash},
            ) from exc
        if definition.definition_hash != definition_hash:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted agent definition hash does not match",
                details={"definition_hash": definition_hash},
            )
        return definition

    @staticmethod
    def _coerce_datetime(name: str, value: object) -> datetime:
        if isinstance(value, datetime):
            result = value
        elif isinstance(value, str):
            result = datetime.fromisoformat(value)
        else:
            raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must be an ISO timestamp")
        if result.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must be timezone-aware")
        return result

    @staticmethod
    def _artifact_ref_from_row(row: sqlite3.Row, scope: ScopeContext) -> ArtifactRef:
        return ArtifactRef(
            artifact_id=row["artifact_id"],
            kind=ArtifactKind(row["artifact_kind"]),
            scope=scope,
            storage_key=row["storage_key"],
            content_digest=row["content_digest"],
            size_bytes=int(row["size_bytes"]),
            media_type=row["media_type"],
            source_refs=tuple(json.loads(row["source_refs_json"])),
            provenance=tuple(json.loads(row["provenance_json"])),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _answer_artifact_ids(answer: Mapping[str, Any]) -> set[str]:
        result: set[str] = set()

        def visit(value: Any) -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    if str(key) in {"evidence_refs", "artifact_ids", "artifact_refs"}:
                        if isinstance(item, str):
                            result.add(item)
                        elif isinstance(item, (tuple, list, set, frozenset)):
                            result.update(str(ref) for ref in item)
                    visit(item)
            elif isinstance(value, (tuple, list, set, frozenset)):
                for item in value:
                    visit(item)

        visit(answer)
        return result


__all__ = ["RecoveryAction", "ReplayResult", "RuntimeSupervisor"]
