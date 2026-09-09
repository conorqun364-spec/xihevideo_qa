"""SQLite persistence for agent runtime metadata."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, QuerySnapshot
from xihevideo_causal_qa.runtime.attempts import (
    ATTEMPT_RETRYABLE_STATUSES,
    ToolAttempt,
    ToolAttemptTerminal,
    ToolCall,
    begin_attempt as build_attempt,
    finish_attempt as complete_attempt,
    start_attempt as activate_attempt,
)
from xihevideo_causal_qa.runtime.definitions import (
    AGENT_DEFINITION_SCHEMA_VERSION,
    AgentDefinition,
)
from xihevideo_causal_qa.runtime.errors import (
    ContractError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.runtime.ledger import (
    LEDGER_TERMINAL_STATUSES,
    LedgerEntry,
    LedgerSubjectKind,
    validate_ledger_transition,
)
from xihevideo_causal_qa.runtime.run import (
    AgentRun,
    RunIdentity,
    create_run as build_run,
    reserve_run_identity as build_run_identity,
)
from xihevideo_causal_qa.runtime.artifacts import ObservationArtifactRef
from xihevideo_causal_qa.runtime.transcript import TranscriptEntry


Clock = Callable[[], datetime]
IdFactory = Callable[[str], str]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


def _required_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _optional_text(name: str, value: object | None) -> str | None:
    if value is None:
        return None
    return _required_text(name, value)


def _timestamp(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _json_mapping(value: str) -> Mapping[str, Any]:
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "persisted runtime JSON must contain an object",
        )
    return decoded


def _error_code(value: str | None) -> ErrorCode | None:
    return None if value is None else ErrorCode(value)


class SQLiteRuntimeRepository:
    """Transactional SQLite adapter for run, ledger, and attempt metadata."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        clock: Clock = _utc_now,
        id_factory: IdFactory = _new_id,
    ) -> None:
        if not isinstance(connection, sqlite3.Connection):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "SQLiteRuntimeRepository requires a sqlite3 connection",
            )
        self._connection = connection
        foreign_keys_enabled = bool(
            self._connection.execute("PRAGMA foreign_keys").fetchone()[0]
        )
        if not foreign_keys_enabled:
            if self._connection.in_transaction:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "SQLite foreign keys must be enabled before an active transaction",
                )
            self._connection.execute("PRAGMA foreign_keys = ON")
            foreign_keys_enabled = bool(
                self._connection.execute("PRAGMA foreign_keys").fetchone()[0]
            )
        if not foreign_keys_enabled:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "SQLite runtime repository requires foreign key enforcement",
            )
        self._connection.row_factory = sqlite3.Row
        self._clock = clock
        self._id_factory = id_factory
        self._lock = RLock()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._connection

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            if self._connection.in_transaction:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "runtime repository cannot enter a nested transaction",
                )
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                yield
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def reserve_run_identity(
        self,
        request_id: str,
        *,
        idempotency_key: str | None = None,
    ) -> RunIdentity:
        resolved_request_id = _required_text("request_id", request_id)
        resolved_key = _optional_text("idempotency_key", idempotency_key)
        with self._transaction():
            if resolved_key is not None:
                row = self._connection.execute(
                    "SELECT * FROM run_id_reservations WHERE idempotency_key = ?",
                    (resolved_key,),
                ).fetchone()
                if row is not None:
                    existing = self._run_identity_from_row(row)
                    if existing.request_id != resolved_request_id:
                        raise ContractError(
                            ErrorCode.CAS_CONFLICT,
                            "run idempotency key already belongs to another request",
                            details={
                                "idempotency_key": resolved_key,
                                "existing_request_id": existing.request_id,
                                "request_id": resolved_request_id,
                            },
                        )
                    return existing

            identity = build_run_identity(
                resolved_request_id,
                run_id=self._id_factory("run"),
                idempotency_key=resolved_key,
                reserved_at=self._clock(),
            )
            try:
                self._connection.execute(
                    """
                    INSERT INTO run_id_reservations(
                        run_id, request_id, idempotency_key, schema_version, reserved_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        identity.run_id,
                        identity.request_id,
                        identity.idempotency_key,
                        identity.schema_version,
                        identity.reserved_at.isoformat(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "run identity reservation conflicts with persisted history",
                    details={"run_id": identity.run_id},
                ) from exc
            return identity

    def get_run_identity(self, run_id: str) -> RunIdentity:
        resolved_run_id = _required_text("run_id", run_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM run_id_reservations WHERE run_id = ?",
                (resolved_run_id,),
            ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "run identity reservation does not exist",
                details={"run_id": resolved_run_id},
            )
        return self._run_identity_from_row(row)

    def create_run(
        self,
        snapshot: QuerySnapshot,
        definition: AgentDefinition,
        reserved_identity: RunIdentity,
        *,
        trace_id: str | None = None,
        parent_run_id: str | None = None,
        reexecutes_run_id: str | None = None,
        lease_id: str | None = None,
        retry_count: int = 0,
    ) -> AgentRun:
        with self._transaction():
            row = self._connection.execute(
                "SELECT * FROM run_id_reservations WHERE run_id = ?",
                (getattr(reserved_identity, "run_id", None),),
            ).fetchone()
            if row is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "AgentRun requires a persisted run identity reservation",
                )
            persisted_identity = self._run_identity_from_row(row)
            if persisted_identity != reserved_identity:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "AgentRun reservation does not match persisted identity",
                    details={"run_id": persisted_identity.run_id},
                )
            if row["consumed_at"] is not None:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "run identity reservation was already consumed",
                    details={"run_id": persisted_identity.run_id},
                )

            run = build_run(
                snapshot,
                definition,
                persisted_identity,
                trace_id=trace_id,
                parent_run_id=parent_run_id,
                reexecutes_run_id=reexecutes_run_id,
                lease_id=lease_id,
                retry_count=retry_count,
                created_at=self._clock(),
            )
            self._insert_definition(definition, created_at=run.created_at)
            consumed = self._connection.execute(
                """
                UPDATE run_id_reservations SET consumed_at = ?
                WHERE run_id = ? AND consumed_at IS NULL
                """,
                (run.created_at.isoformat(), run.run_id),
            )
            if consumed.rowcount != 1:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "run identity reservation could not be consumed",
                    details={"run_id": run.run_id},
                )
            try:
                self._connection.execute(
                    """
                    INSERT INTO agent_runs(
                        run_id, request_id, idempotency_key, query_snapshot_id,
                        query_snapshot_digest, query_snapshot_json, definition_hash,
                        definition_name, definition_version, trace_id, scope_digest,
                        parent_run_id, reexecutes_run_id, status, reason_code,
                        input_digest, output_digest, schema_version,
                        budget_before_json, budget_after_json, retry_count, lease_id,
                        deadline_at, heartbeat_at, cancel_requested_at, created_at,
                        started_at, finished_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        run.run_id,
                        run.request_id,
                        run.idempotency_key,
                        run.query_snapshot_id,
                        run.query_snapshot_digest,
                        canonical_json(snapshot),
                        run.definition_hash,
                        run.definition_name,
                        run.definition_version,
                        run.trace_id,
                        run.scope_digest,
                        run.parent_run_id,
                        run.reexecutes_run_id,
                        run.status.value,
                        run.reason_code,
                        run.input_digest,
                        run.output_digest,
                        run.schema_version,
                        canonical_json(run.budget_before),
                        canonical_json(run.budget_after),
                        run.retry_count,
                        run.lease_id,
                        run.deadline_at.isoformat() if run.deadline_at else None,
                        run.heartbeat_at.isoformat() if run.heartbeat_at else None,
                        run.cancel_requested_at.isoformat() if run.cancel_requested_at else None,
                        run.created_at.isoformat(),
                        run.started_at.isoformat() if run.started_at else None,
                        run.finished_at.isoformat() if run.finished_at else None,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "AgentRun identity conflicts with persisted history",
                    details={"run_id": run.run_id},
                ) from exc
            self._append_ledger(self._run_ledger_entry(run))
            return run

    def get_run(self, run_id: str) -> AgentRun:
        resolved_run_id = _required_text("run_id", run_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM agent_runs WHERE run_id = ?",
                (resolved_run_id,),
            ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "AgentRun does not exist",
                details={"run_id": resolved_run_id},
            )
        return self._run_from_row(row)

    def start_run(self, run_id: str) -> AgentRun:
        resolved_run_id = _required_text("run_id", run_id)
        with self._transaction():
            current = self._get_run(resolved_run_id)
            started = current.start(self._clock())
            updated = self._connection.execute(
                """
                UPDATE agent_runs
                SET status = ?, started_at = ?, heartbeat_at = ?
                WHERE run_id = ? AND status = ?
                """,
                (
                    started.status.value,
                    started.started_at.isoformat() if started.started_at else None,
                    started.heartbeat_at.isoformat() if started.heartbeat_at else None,
                    started.run_id,
                    ExecutionStatus.PENDING.value,
                ),
            )
            if updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "AgentRun start lost its compare-and-set race",
                    details={"run_id": started.run_id},
                )
            self._append_ledger(self._run_ledger_entry(started))
            return started

    def finish_run(
        self,
        run_id: str,
        status: ExecutionStatus,
        *,
        output_digest: str | None = None,
        budget_after: Mapping[str, int | float] | None = None,
        reason_code: str | None = None,
    ) -> AgentRun:
        resolved_run_id = _required_text("run_id", run_id)
        with self._transaction():
            current = self._get_run(resolved_run_id)
            if current.is_terminal:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "AgentRun already has a terminal state",
                    details={"run_id": current.run_id, "status": current.status.value},
                )
            terminal = current.finish(
                status,
                finished_at=self._clock(),
                output_digest=output_digest,
                budget_after=(
                    current.budget_after if budget_after is None else budget_after
                ),
                reason_code=reason_code,
            )
            updated = self._connection.execute(
                """
                UPDATE agent_runs
                SET status = ?, output_digest = ?, budget_after_json = ?,
                    reason_code = ?, heartbeat_at = ?, finished_at = ?
                WHERE run_id = ? AND status IN (?, ?)
                """,
                (
                    terminal.status.value,
                    terminal.output_digest,
                    canonical_json(terminal.budget_after),
                    terminal.reason_code,
                    terminal.heartbeat_at.isoformat() if terminal.heartbeat_at else None,
                    terminal.finished_at.isoformat() if terminal.finished_at else None,
                    terminal.run_id,
                    ExecutionStatus.PENDING.value,
                    ExecutionStatus.RUNNING.value,
                ),
            )
            if updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "AgentRun terminal compare-and-set lost its race",
                    details={"run_id": terminal.run_id},
                )
            self._append_ledger(self._run_ledger_entry(terminal))
            return terminal

    def append_ledger(self, entry: LedgerEntry) -> LedgerEntry:
        if not isinstance(entry, LedgerEntry):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "append_ledger requires a LedgerEntry",
            )
        with self._transaction():
            return self._append_ledger(entry)

    def list_ledger(
        self,
        *,
        run_id: str | None = None,
        subject_kind: LedgerSubjectKind | None = None,
        subject_id: str | None = None,
        status: ExecutionStatus | None = None,
        phase: CausalPhase | None = None,
        phase_id: str | None = None,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        attempt_id: str | None = None,
        provider_name: str | None = None,
        provider_call_id: str | None = None,
        resource_class: str | None = None,
        resource_id: str | None = None,
        lease_id: str | None = None,
    ) -> tuple[LedgerEntry, ...]:
        filters: list[str] = []
        parameters: list[object] = []
        values = {
            "run_id": run_id,
            "subject_id": subject_id,
            "phase_id": phase_id,
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "attempt_id": attempt_id,
            "provider_name": provider_name,
            "provider_call_id": provider_call_id,
            "resource_class": resource_class,
            "resource_id": resource_id,
            "lease_id": lease_id,
        }
        for column, value in values.items():
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(_required_text(column, value))
        if subject_kind is not None:
            filters.append("subject_kind = ?")
            parameters.append(LedgerSubjectKind(subject_kind).value)
        if status is not None:
            filters.append("status = ?")
            parameters.append(ExecutionStatus(status).value)
        if phase is not None:
            filters.append("phase = ?")
            parameters.append(CausalPhase(phase).value)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM agent_ledger{where} ORDER BY run_id, sequence_no",
                parameters,
            ).fetchall()
        return tuple(self._ledger_from_row(row) for row in rows)

    def append_transcript_entry(self, entry: TranscriptEntry) -> TranscriptEntry:
        """Append one immutable transcript metadata row and return its chained form."""

        if not isinstance(entry, TranscriptEntry):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "append_transcript_entry requires a TranscriptEntry",
            )
        with self._transaction():
            return self._append_transcript_entry(entry)

    def list_transcript_entries(
        self,
        *,
        run_id: str | None = None,
        trace_id: str | None = None,
        branch_id: str | None = None,
        tool_call_id: str | None = None,
        attempt_id: str | None = None,
        artifact_id: str | None = None,
    ) -> tuple[TranscriptEntry, ...]:
        filters: list[str] = []
        parameters: list[object] = []
        for column, value in {
            "run_id": run_id,
            "trace_id": trace_id,
            "branch_id": branch_id,
            "tool_call_id": tool_call_id,
            "attempt_id": attempt_id,
            "artifact_id": artifact_id,
        }.items():
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(_required_text(column, value))
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT * FROM transcript_entries{where}
                ORDER BY run_id, branch_id, sequence_no
                """,
                parameters,
            ).fetchall()
        return tuple(self._transcript_from_row(row) for row in rows)

    def append_observation_artifact(
        self,
        stored: ObservationArtifactRef,
        *,
        retention_policy_id: str | None = None,
        retention_expires_at: datetime | None = None,
    ) -> str:
        """Persist an immutable scalar reference; never stores observation bytes."""

        if not isinstance(stored, ObservationArtifactRef):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "append_observation_artifact requires an ObservationArtifactRef",
            )
        observation = stored.observation
        reference = stored.artifact_ref
        lease_id = stored.lease.lease_id if stored.lease is not None else None
        with self._transaction():
            run = self._get_run(observation.run_id)
            if run.scope_digest != observation.scope.digest():
                raise ContractError(
                    ErrorCode.REVISION_MISMATCH,
                    "observation scope does not match its AgentRun",
                    details={"run_id": observation.run_id},
                )
            observation_ref_id = self._id_factory("observation-ref")
            try:
                self._connection.execute(
                    """
                    INSERT INTO observation_artifact_refs(
                        observation_ref_id, observation_id, run_id, trace_id,
                        phase, phase_id, tool_call_id, attempt_id, artifact_id,
                        artifact_kind, content_digest, schema_version,
                        projection_version, scope_digest, lease_id, storage_key,
                        media_type, size_bytes, source_refs_json, provenance_json,
                        retention_policy_id, retention_expires_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        observation_ref_id,
                        observation.observation_id,
                        observation.run_id,
                        observation.trace_id,
                        observation.phase.value,
                        observation.phase_id,
                        observation.tool_call_id,
                        observation.attempt_id,
                        reference.artifact_id,
                        reference.kind.value,
                        reference.content_digest,
                        observation.schema_version,
                        observation.projection_version,
                        observation.scope.digest(),
                        lease_id,
                        reference.storage_key,
                        reference.media_type,
                        reference.size_bytes,
                        canonical_json(reference.source_refs),
                        canonical_json(reference.provenance),
                        retention_policy_id,
                        retention_expires_at.isoformat() if retention_expires_at else None,
                        observation.created_at.isoformat(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "observation artifact reference conflicts with persisted history",
                    details={"artifact_id": reference.artifact_id},
                ) from exc
            return observation_ref_id

    def list_observation_artifact_refs(
        self,
        *,
        run_id: str | None = None,
        trace_id: str | None = None,
        artifact_id: str | None = None,
    ) -> tuple[sqlite3.Row, ...]:
        filters: list[str] = []
        parameters: list[object] = []
        for column, value in {
            "run_id": run_id,
            "trace_id": trace_id,
            "artifact_id": artifact_id,
        }.items():
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(_required_text(column, value))
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        with self._lock:
            return tuple(
                self._connection.execute(
                    f"""
                    SELECT * FROM observation_artifact_refs{where}
                    ORDER BY run_id, created_at, observation_ref_id
                    """,
                    parameters,
                ).fetchall()
            )

    def begin_attempt(self, tool_call: ToolCall) -> ToolAttempt:
        if not isinstance(tool_call, ToolCall):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "begin_attempt requires a ToolCall",
            )
        if tool_call.status is not ExecutionStatus.PENDING:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "begin_attempt requires a new pending ToolCall",
            )
        with self._transaction():
            run = self._get_run(tool_call.run_id)
            if tool_call.deadline_at != run.deadline_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool call deadline must match its AgentRun",
                    details={"run_id": tool_call.run_id},
                )
            persisted_call, call_created = self._resolve_tool_call(tool_call)
            if persisted_call.deadline_at != run.deadline_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "persisted tool call deadline must match its AgentRun",
                    details={"run_id": persisted_call.run_id},
                )
            self._validate_tool_call_budget(run, persisted_call)
            if persisted_call.is_terminal:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "terminal tool calls cannot create another attempt",
                    details={
                        "tool_call_id": persisted_call.tool_call_id,
                        "status": persisted_call.status.value,
                    },
                )
            latest_row = self._connection.execute(
                """
                SELECT * FROM tool_attempts
                WHERE tool_call_id = ?
                ORDER BY retry_count DESC
                LIMIT 1
                """,
                (persisted_call.tool_call_id,),
            ).fetchone()
            latest = (
                None if latest_row is None else self._attempt_from_row(latest_row)
            )
            if latest is not None:
                if not persisted_call.idempotent or persisted_call.idempotency_key is None:
                    raise ContractError(
                        ErrorCode.CAS_CONFLICT,
                        "attempt reuse requires an explicit idempotency key",
                        details={"tool_call_id": persisted_call.tool_call_id},
                    )
                if not latest.is_terminal:
                    return latest
                if latest.status not in ATTEMPT_RETRYABLE_STATUSES:
                    raise ContractError(
                        ErrorCode.DUPLICATE_TERMINAL,
                        "completed tool calls cannot create another attempt",
                        details={
                            "tool_call_id": persisted_call.tool_call_id,
                            "status": latest.status.value,
                        },
                    )

            retry_count = 0 if latest is None else latest.retry_count + 1
            budget_before = (
                persisted_call.budget_before
                if latest is None
                else latest.budget_after
            )
            attempt_call = replace(
                persisted_call,
                status=ExecutionStatus.PENDING,
                output_digest=None,
                budget_before=budget_before,
                budget_after=budget_before,
                started_at=None,
                finished_at=None,
                reason_code=None,
                error_code=None,
            )
            created_at = max(
                value
                for value in (
                    self._clock(),
                    attempt_call.created_at,
                    latest.finished_at if latest is not None else None,
                )
                if value is not None
            )
            attempt = build_attempt(
                attempt_call,
                attempt_id=self._id_factory("attempt"),
                retry_count=retry_count,
                created_at=created_at,
            )
            self._insert_attempt(attempt)
            updated = self._connection.execute(
                """
                UPDATE tool_calls
                SET budget_after_json = ?, retry_count = ?
                WHERE tool_call_id = ? AND status IN (?, ?)
                """,
                (
                    canonical_json(attempt.budget_before),
                    attempt.retry_count,
                    attempt.tool_call_id,
                    ExecutionStatus.PENDING.value,
                    ExecutionStatus.RUNNING.value,
                ),
            )
            if updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "tool call became terminal before attempt creation",
                    details={"tool_call_id": attempt.tool_call_id},
                )
            if call_created:
                self._append_ledger(self._tool_call_ledger_entry(persisted_call))
            self._append_ledger(self._attempt_ledger_entry(attempt))
            return attempt

    def start_attempt(
        self,
        attempt_id: str,
        *,
        provider_call_id: str | None = None,
    ) -> ToolAttempt:
        resolved_attempt_id = _required_text("attempt_id", attempt_id)
        resolved_provider_call_id = _optional_text(
            "provider_call_id",
            provider_call_id,
        )
        with self._transaction():
            current = self._get_attempt(resolved_attempt_id)
            tool_call = self._get_tool_call(current.tool_call_id)
            if tool_call.is_terminal:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "terminal tool calls cannot start another attempt",
                    details={"tool_call_id": tool_call.tool_call_id},
                )
            started = activate_attempt(
                current,
                started_at=max(self._clock(), current.created_at),
                provider_call_id=resolved_provider_call_id,
            )
            if started.provider_call_id is not None:
                if started.provider_name is None:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        "provider_call_id requires provider_name",
                        details={"attempt_id": started.attempt_id},
                    )
                provider_pending = replace(
                    current,
                    provider_call_id=started.provider_call_id,
                )
                self._insert_provider_call(provider_pending)
                self._append_ledger(
                    self._provider_call_ledger_entry(provider_pending)
                )
            updated = self._connection.execute(
                """
                UPDATE tool_attempts
                SET status = ?, provider_call_id = ?, started_at = ?
                WHERE attempt_id = ? AND status = ?
                """,
                (
                    started.status.value,
                    started.provider_call_id,
                    started.started_at.isoformat() if started.started_at else None,
                    started.attempt_id,
                    ExecutionStatus.PENDING.value,
                ),
            )
            if updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "tool attempt start lost its compare-and-set race",
                    details={"attempt_id": started.attempt_id},
                )
            if started.provider_call_id is not None:
                provider_started = self._connection.execute(
                    """
                    UPDATE provider_calls
                    SET status = ?, started_at = ?
                    WHERE run_id = ? AND provider_name = ?
                        AND provider_call_id = ? AND status = ?
                    """,
                    (
                        ExecutionStatus.RUNNING.value,
                        started.started_at.isoformat() if started.started_at else None,
                        started.run_id,
                        started.provider_name,
                        started.provider_call_id,
                        ExecutionStatus.PENDING.value,
                    ),
                )
                if provider_started.rowcount != 1:
                    raise ContractError(
                        ErrorCode.CAS_CONFLICT,
                        "provider call start lost its compare-and-set race",
                        details={"provider_call_id": started.provider_call_id},
                    )
                self._append_ledger(self._provider_call_ledger_entry(started))
            call_started = self._connection.execute(
                """
                UPDATE tool_calls
                SET status = ?, started_at = ?
                WHERE tool_call_id = ? AND status = ?
                """,
                (
                    started.status.value,
                    started.started_at.isoformat() if started.started_at else None,
                    started.tool_call_id,
                    ExecutionStatus.PENDING.value,
                ),
            )
            if call_started.rowcount == 1:
                started_call = replace(
                    tool_call,
                    status=ExecutionStatus.RUNNING,
                    started_at=started.started_at,
                )
                self._append_ledger(self._tool_call_ledger_entry(started_call))
            else:
                current_call = self._get_tool_call(started.tool_call_id)
                if current_call.status is not ExecutionStatus.RUNNING:
                    raise ContractError(
                        ErrorCode.CAS_CONFLICT,
                        "tool call start lost its compare-and-set race",
                        details={"tool_call_id": current_call.tool_call_id},
                    )
            self._append_ledger(self._attempt_ledger_entry(started))
            return started

    def finish_attempt(
        self,
        attempt_id: str,
        terminal: ToolAttemptTerminal,
    ) -> ToolAttempt:
        resolved_attempt_id = _required_text("attempt_id", attempt_id)
        with self._transaction():
            current = self._get_attempt(resolved_attempt_id)
            if current.is_terminal:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "tool attempt already has a terminal state",
                    details={
                        "attempt_id": current.attempt_id,
                        "status": current.status.value,
                    },
                )
            if (
                current.provider_call_id is None
                and terminal.provider_call_id is not None
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "provider_call_id cannot first appear at attempt terminal",
                    details={"attempt_id": current.attempt_id},
                )
            completed = complete_attempt(current, terminal)
            updated = self._connection.execute(
                """
                UPDATE tool_attempts
                SET status = ?, provider_call_id = ?, resource_id = ?,
                    output_digest = ?, budget_after_json = ?, lease_id = ?,
                    reason_code = ?, error_code = ?, finished_at = ?
                WHERE attempt_id = ? AND status IN (?, ?)
                """,
                (
                    completed.status.value,
                    completed.provider_call_id,
                    completed.resource_id,
                    completed.output_digest,
                    canonical_json(completed.budget_after),
                    completed.lease_id,
                    completed.reason_code,
                    completed.error_code.value if completed.error_code else None,
                    completed.finished_at.isoformat() if completed.finished_at else None,
                    completed.attempt_id,
                    ExecutionStatus.PENDING.value,
                    ExecutionStatus.RUNNING.value,
                ),
            )
            if updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "tool attempt terminal compare-and-set lost its race",
                    details={"attempt_id": completed.attempt_id},
                )
            if completed.provider_call_id is not None:
                provider_completed = self._connection.execute(
                    """
                    UPDATE provider_calls
                    SET status = ?, output_digest = ?, budget_after_json = ?,
                        lease_id = ?, resource_id = ?, reason_code = ?,
                        error_code = ?, finished_at = ?
                    WHERE run_id = ? AND provider_name = ?
                        AND provider_call_id = ? AND status = ?
                    """,
                    (
                        completed.status.value,
                        completed.output_digest,
                        canonical_json(completed.budget_after),
                        completed.lease_id,
                        completed.resource_id,
                        completed.reason_code,
                        completed.error_code.value if completed.error_code else None,
                        (
                            completed.finished_at.isoformat()
                            if completed.finished_at
                            else None
                        ),
                        completed.run_id,
                        completed.provider_name,
                        completed.provider_call_id,
                        ExecutionStatus.RUNNING.value,
                    ),
                )
                if provider_completed.rowcount != 1:
                    raise ContractError(
                        ErrorCode.DUPLICATE_TERMINAL,
                        "provider call terminal compare-and-set lost its race",
                        details={
                            "provider_call_id": completed.provider_call_id,
                        },
                    )
                self._append_ledger(
                    self._provider_call_ledger_entry(completed)
                )
            self._append_ledger(self._attempt_ledger_entry(completed))
            if completed.status in ATTEMPT_RETRYABLE_STATUSES:
                summary_updated = self._connection.execute(
                    """
                    UPDATE tool_calls
                    SET budget_after_json = ?, retry_count = ?, lease_id = ?
                    WHERE tool_call_id = ? AND status IN (?, ?)
                    """,
                    (
                        canonical_json(completed.budget_after),
                        completed.retry_count,
                        completed.lease_id,
                        completed.tool_call_id,
                        ExecutionStatus.PENDING.value,
                        ExecutionStatus.RUNNING.value,
                    ),
                )
                if summary_updated.rowcount != 1:
                    raise ContractError(
                        ErrorCode.DUPLICATE_TERMINAL,
                        "retryable attempt cannot overwrite a terminal tool call",
                        details={"tool_call_id": completed.tool_call_id},
                    )
                return completed

            tool_call = self._get_tool_call(completed.tool_call_id)
            completed_call = replace(
                tool_call,
                status=completed.status,
                output_digest=completed.output_digest,
                budget_after=completed.budget_after,
                retry_count=completed.retry_count,
                lease_id=completed.lease_id,
                finished_at=completed.finished_at,
                reason_code=completed.reason_code,
                error_code=completed.error_code,
            )
            call_updated = self._connection.execute(
                """
                UPDATE tool_calls
                SET status = ?, output_digest = ?, budget_after_json = ?,
                    retry_count = ?, lease_id = ?, reason_code = ?, error_code = ?,
                    finished_at = ?
                WHERE tool_call_id = ? AND status IN (?, ?)
                """,
                (
                    completed_call.status.value,
                    completed_call.output_digest,
                    canonical_json(completed_call.budget_after),
                    completed_call.retry_count,
                    completed_call.lease_id,
                    completed_call.reason_code,
                    (
                        completed_call.error_code.value
                        if completed_call.error_code
                        else None
                    ),
                    (
                        completed_call.finished_at.isoformat()
                        if completed_call.finished_at
                        else None
                    ),
                    completed_call.tool_call_id,
                    ExecutionStatus.PENDING.value,
                    ExecutionStatus.RUNNING.value,
                ),
            )
            if call_updated.rowcount != 1:
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "tool call terminal compare-and-set lost its race",
                    details={"tool_call_id": completed_call.tool_call_id},
                )
            self._append_ledger(self._tool_call_ledger_entry(completed_call))
            return completed

    def get_attempt(self, attempt_id: str) -> ToolAttempt:
        resolved_attempt_id = _required_text("attempt_id", attempt_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tool_attempts WHERE attempt_id = ?",
                (resolved_attempt_id,),
            ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt does not exist",
                details={"attempt_id": resolved_attempt_id},
            )
        return self._attempt_from_row(row)

    def get_tool_call(self, tool_call_id: str) -> ToolCall:
        """Return one persisted tool call without opening a write transaction."""

        resolved_tool_call_id = _required_text("tool_call_id", tool_call_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tool_calls WHERE tool_call_id = ?",
                (resolved_tool_call_id,),
            ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool call does not exist",
                details={"tool_call_id": resolved_tool_call_id},
            )
        return self._tool_call_from_row(row)

    def list_attempts(
        self,
        *,
        run_id: str | None = None,
        tool_call_id: str | None = None,
        phase_id: str | None = None,
        provider_call_id: str | None = None,
        resource_id: str | None = None,
        lease_id: str | None = None,
        status: ExecutionStatus | None = None,
    ) -> tuple[ToolAttempt, ...]:
        filters: list[str] = []
        parameters: list[object] = []
        for column, value in {
            "run_id": run_id,
            "tool_call_id": tool_call_id,
            "phase_id": phase_id,
            "provider_call_id": provider_call_id,
            "resource_id": resource_id,
            "lease_id": lease_id,
        }.items():
            if value is not None:
                filters.append(f"{column} = ?")
                parameters.append(_required_text(column, value))
        if status is not None:
            filters.append("status = ?")
            parameters.append(ExecutionStatus(status).value)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT * FROM tool_attempts{where}
                ORDER BY tool_call_id, retry_count, created_at
                """,
                parameters,
            ).fetchall()
        return tuple(self._attempt_from_row(row) for row in rows)

    def _insert_definition(
        self,
        definition: AgentDefinition,
        *,
        created_at: datetime,
    ) -> None:
        definition_json = canonical_json(definition.to_mapping())
        row = self._connection.execute(
            "SELECT * FROM agent_definitions WHERE definition_hash = ?",
            (definition.definition_hash,),
        ).fetchone()
        if row is not None:
            expected = {
                "name": definition.name,
                "version": definition.version,
                "schema_version": AGENT_DEFINITION_SCHEMA_VERSION,
                "definition_json": definition_json,
                "scope_digest": definition.scope.digest(),
                "permission_policy_id": definition.permission_policy_id,
                "model_id": definition.model_id,
                "model_version": definition.model_version,
            }
            if any(row[column] != value for column, value in expected.items()):
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "persisted agent definition conflicts with immutable contents",
                    details={"definition_hash": definition.definition_hash},
                )
            return
        try:
            self._connection.execute(
                """
                INSERT INTO agent_definitions(
                    definition_hash, name, version, schema_version, definition_json,
                    scope_digest, permission_policy_id, model_id, model_version,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    definition.definition_hash,
                    definition.name,
                    definition.version,
                    AGENT_DEFINITION_SCHEMA_VERSION,
                    definition_json,
                    definition.scope.digest(),
                    definition.permission_policy_id,
                    definition.model_id,
                    definition.model_version,
                    created_at.isoformat(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "agent definition name/version conflicts with persisted history",
                details={"name": definition.name, "version": definition.version},
            ) from exc

    def _resolve_tool_call(self, candidate: ToolCall) -> tuple[ToolCall, bool]:
        row: sqlite3.Row | None = None
        if candidate.idempotency_key is not None:
            row = self._connection.execute(
                """
                SELECT * FROM tool_calls
                WHERE run_id = ? AND idempotency_key = ?
                """,
                (candidate.run_id, candidate.idempotency_key),
            ).fetchone()
        if row is not None:
            existing = self._tool_call_from_row(row)
            if row["identity_digest"] != candidate.idempotency_digest():
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "tool idempotency key aliases different immutable input",
                    details={"idempotency_key": candidate.idempotency_key},
                )
            return existing, False

        conflicting_id = self._connection.execute(
            "SELECT * FROM tool_calls WHERE tool_call_id = ?",
            (candidate.tool_call_id,),
        ).fetchone()
        if conflicting_id is not None:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "tool_call_id already exists without a reusable idempotency match",
                details={"tool_call_id": candidate.tool_call_id},
            )
        try:
            self._connection.execute(
                """
                INSERT INTO tool_calls(
                    tool_call_id, run_id, phase, phase_id, tool_name, provider_name,
                    resource_class, resource_id, status, input_digest, output_digest,
                    schema_version, budget_ceiling_json, budget_before_json,
                    budget_after_json,
                    retry_count, lease_id, idempotent, idempotency_key,
                    identity_digest, reason_code, error_code, deadline_at,
                    created_at, started_at, finished_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    candidate.tool_call_id,
                    candidate.run_id,
                    candidate.phase.value,
                    candidate.phase_id,
                    candidate.tool_name,
                    candidate.provider_name,
                    candidate.resource_class,
                    candidate.resource_id,
                    candidate.status.value,
                    candidate.input_digest,
                    candidate.output_digest,
                    candidate.schema_version,
                    canonical_json(candidate.budget_ceiling),
                    canonical_json(candidate.budget_before),
                    canonical_json(candidate.budget_after),
                    0,
                    candidate.lease_id,
                    int(candidate.idempotent),
                    candidate.idempotency_key,
                    candidate.idempotency_digest(),
                    candidate.reason_code,
                    candidate.error_code.value if candidate.error_code else None,
                    (
                        candidate.deadline_at.isoformat()
                        if candidate.deadline_at
                        else None
                    ),
                    candidate.created_at.isoformat(),
                    candidate.started_at.isoformat() if candidate.started_at else None,
                    candidate.finished_at.isoformat() if candidate.finished_at else None,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "tool call identity conflicts with persisted history",
                details={"tool_call_id": candidate.tool_call_id},
            ) from exc
        return candidate, True

    @staticmethod
    def _validate_tool_call_budget(run: AgentRun, tool_call: ToolCall) -> None:
        run_budget = run.budget_before
        unknown_resources = set(tool_call.budget_ceiling).difference(run_budget)
        if unknown_resources:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool budget ceiling contains resources outside its AgentRun",
                details={
                    "run_id": run.run_id,
                    "resources": sorted(unknown_resources),
                },
            )
        for resource, ceiling in tool_call.budget_ceiling.items():
            if ceiling > run_budget[resource]:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool budget ceiling cannot exceed its AgentRun budget",
                    details={
                        "run_id": run.run_id,
                        "resource": resource,
                        "ceiling": ceiling,
                        "run_budget": run_budget[resource],
                    },
                )

    def _insert_attempt(self, attempt: ToolAttempt) -> None:
        try:
            self._connection.execute(
                """
                INSERT INTO tool_attempts(
                    attempt_id, tool_call_id, run_id, phase, phase_id, tool_name,
                    provider_name, provider_call_id, resource_class, resource_id,
                    status, input_digest, output_digest, schema_version,
                    budget_ceiling_json, budget_before_json, budget_after_json,
                    retry_count, lease_id, idempotent, idempotency_key,
                    reason_code, error_code, deadline_at, created_at, started_at,
                    finished_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    attempt.attempt_id,
                    attempt.tool_call_id,
                    attempt.run_id,
                    attempt.phase.value,
                    attempt.phase_id,
                    attempt.tool_name,
                    attempt.provider_name,
                    attempt.provider_call_id,
                    attempt.resource_class,
                    attempt.resource_id,
                    attempt.status.value,
                    attempt.input_digest,
                    attempt.output_digest,
                    attempt.schema_version,
                    canonical_json(attempt.budget_ceiling),
                    canonical_json(attempt.budget_before),
                    canonical_json(attempt.budget_after),
                    attempt.retry_count,
                    attempt.lease_id,
                    int(attempt.idempotent),
                    attempt.idempotency_key,
                    attempt.reason_code,
                    attempt.error_code.value if attempt.error_code else None,
                    attempt.deadline_at.isoformat() if attempt.deadline_at else None,
                    attempt.created_at.isoformat(),
                    attempt.started_at.isoformat() if attempt.started_at else None,
                    attempt.finished_at.isoformat() if attempt.finished_at else None,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "tool attempt identity conflicts with persisted history",
                details={"attempt_id": attempt.attempt_id},
            ) from exc

    def _insert_provider_call(self, attempt: ToolAttempt) -> None:
        assert attempt.provider_name is not None
        assert attempt.provider_call_id is not None
        try:
            self._connection.execute(
                """
                INSERT INTO provider_calls(
                    run_id, provider_name, provider_call_id, tool_call_id,
                    attempt_id, phase, phase_id, tool_name, resource_class,
                    resource_id, status, input_digest, output_digest,
                    schema_version, budget_ceiling_json, budget_before_json,
                    budget_after_json, retry_count, lease_id, reason_code,
                    error_code, deadline_at, created_at, started_at, finished_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    attempt.run_id,
                    attempt.provider_name,
                    attempt.provider_call_id,
                    attempt.tool_call_id,
                    attempt.attempt_id,
                    attempt.phase.value,
                    attempt.phase_id,
                    attempt.tool_name,
                    attempt.resource_class,
                    attempt.resource_id,
                    ExecutionStatus.PENDING.value,
                    attempt.input_digest,
                    None,
                    attempt.schema_version,
                    canonical_json(attempt.budget_ceiling),
                    canonical_json(attempt.budget_before),
                    canonical_json(attempt.budget_before),
                    attempt.retry_count,
                    attempt.lease_id,
                    None,
                    None,
                    attempt.deadline_at.isoformat() if attempt.deadline_at else None,
                    attempt.created_at.isoformat(),
                    None,
                    None,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "provider call identity conflicts with persisted history",
                details={
                    "run_id": attempt.run_id,
                    "provider_name": attempt.provider_name,
                    "provider_call_id": attempt.provider_call_id,
                },
            ) from exc

    def _append_ledger(self, entry: LedgerEntry) -> LedgerEntry:
        if not self._run_exists(entry.run_id):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger entry references an unknown AgentRun",
                details={"run_id": entry.run_id},
            )
        self._validate_ledger_ownership(entry)
        previous_subject = self._connection.execute(
            """
            SELECT status FROM agent_ledger
            WHERE run_id = ? AND subject_kind = ? AND subject_id = ?
            ORDER BY sequence_no DESC LIMIT 1
            """,
            (entry.run_id, entry.subject_kind.value, entry.subject_id),
        ).fetchone()
        previous_status = (
            None
            if previous_subject is None
            else ExecutionStatus(previous_subject["status"])
        )
        try:
            validate_ledger_transition(previous_status, entry.status)
        except ContractError as exc:
            exc.details.update(
                {
                    "run_id": entry.run_id,
                    "subject_kind": entry.subject_kind.value,
                    "subject_id": entry.subject_id,
                }
            )
            raise
        previous = self._connection.execute(
            """
            SELECT sequence_no, entry_digest FROM agent_ledger
            WHERE run_id = ? ORDER BY sequence_no DESC LIMIT 1
            """,
            (entry.run_id,),
        ).fetchone()
        sequence_no = 1 if previous is None else int(previous["sequence_no"]) + 1
        previous_digest = None if previous is None else previous["entry_digest"]
        persisted = entry.persist(
            sequence_no=sequence_no,
            previous_entry_digest=previous_digest,
        )
        try:
            self._insert_ledger(persisted)
        except sqlite3.IntegrityError as exc:
            if persisted.is_terminal and self._terminal_ledger_exists(persisted):
                raise ContractError(
                    ErrorCode.DUPLICATE_TERMINAL,
                    "ledger terminal conflicts with persisted history",
                    details={"entry_id": persisted.entry_id},
                ) from exc
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "ledger append conflicts with persisted history",
                details={"entry_id": persisted.entry_id},
            ) from exc
        return persisted

    def _append_transcript_entry(self, entry: TranscriptEntry) -> TranscriptEntry:
        if not self._run_exists(entry.run_id):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transcript entry references an unknown AgentRun",
                details={"run_id": entry.run_id},
            )
        run = self._get_run(entry.run_id)
        if run.trace_id != entry.trace_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transcript trace_id does not match its AgentRun",
                details={"run_id": entry.run_id, "trace_id": entry.trace_id},
            )
        if entry.parent_entry_id is not None:
            parent = self._connection.execute(
                """
                SELECT run_id, branch_id FROM transcript_entries
                WHERE transcript_entry_id = ?
                """,
                (entry.parent_entry_id,),
            ).fetchone()
            if parent is None or parent["run_id"] != entry.run_id or parent["branch_id"] != entry.branch_id:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "transcript parent does not belong to the same run branch",
                )
        previous = self._connection.execute(
            """
            SELECT sequence_no, entry_digest FROM transcript_entries
            WHERE run_id = ? AND branch_id = ?
            ORDER BY sequence_no DESC LIMIT 1
            """,
            (entry.run_id, entry.branch_id),
        ).fetchone()
        sequence_no = 1 if previous is None else int(previous["sequence_no"]) + 1
        previous_digest = None if previous is None else previous["entry_digest"]
        persisted = entry.persist(
            sequence_no=sequence_no,
            previous_entry_digest=previous_digest,
        )
        try:
            self._connection.execute(
                """
                INSERT INTO transcript_entries(
                    transcript_entry_id, run_id, trace_id, branch_id,
                    parent_entry_id, sequence_no, entry_kind, phase, phase_id,
                    decision_id, tool_call_id, attempt_id, artifact_id,
                    content_digest, schema_version, projection_version,
                    payload_json, provenance_json, coverage_gap_json,
                    redaction_version, compaction_version, error_code,
                    previous_entry_digest, entry_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    persisted.transcript_entry_id,
                    persisted.run_id,
                    persisted.trace_id,
                    persisted.branch_id,
                    persisted.parent_entry_id,
                    persisted.sequence_no,
                    persisted.entry_kind,
                    persisted.phase.value if persisted.phase else None,
                    persisted.phase_id,
                    persisted.decision_id,
                    persisted.tool_call_id,
                    persisted.attempt_id,
                    persisted.artifact_id,
                    persisted.content_digest,
                    persisted.schema_version,
                    persisted.projection_version,
                    canonical_json(persisted.payload),
                    canonical_json(persisted.provenance),
                    canonical_json(persisted.coverage_gaps),
                    persisted.redaction_version,
                    persisted.compaction_version,
                    persisted.error_code.value if persisted.error_code else None,
                    persisted.previous_entry_digest,
                    persisted.entry_digest,
                    persisted.created_at.isoformat(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "transcript append conflicts with persisted history",
                details={"entry_id": persisted.transcript_entry_id},
            ) from exc
        return persisted

    def _validate_ledger_ownership(self, entry: LedgerEntry) -> None:
        if entry.tool_call_id is not None:
            tool_call = self._connection.execute(
                "SELECT run_id FROM tool_calls WHERE tool_call_id = ?",
                (entry.tool_call_id,),
            ).fetchone()
            if tool_call is None or tool_call["run_id"] != entry.run_id:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger tool_call_id belongs to another run or is unknown",
                    details={
                        "run_id": entry.run_id,
                        "tool_call_id": entry.tool_call_id,
                    },
                )
        if entry.attempt_id is not None:
            attempt = self._connection.execute(
                """
                SELECT run_id, tool_call_id FROM tool_attempts
                WHERE attempt_id = ?
                """,
                (entry.attempt_id,),
            ).fetchone()
            if (
                attempt is None
                or attempt["run_id"] != entry.run_id
                or attempt["tool_call_id"] != entry.tool_call_id
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger attempt_id does not match its run/tool call",
                    details={
                        "run_id": entry.run_id,
                        "tool_call_id": entry.tool_call_id,
                        "attempt_id": entry.attempt_id,
                    },
                )
        if entry.provider_call_id is not None:
            provider_call = self._connection.execute(
                """
                SELECT tool_call_id, attempt_id FROM provider_calls
                WHERE run_id = ? AND provider_name = ? AND provider_call_id = ?
                """,
                (entry.run_id, entry.provider_name, entry.provider_call_id),
            ).fetchone()
            if (
                provider_call is None
                or provider_call["tool_call_id"] != entry.tool_call_id
                or provider_call["attempt_id"] != entry.attempt_id
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger provider call does not match its run/tool/attempt",
                    details={
                        "run_id": entry.run_id,
                        "provider_name": entry.provider_name,
                        "provider_call_id": entry.provider_call_id,
                    },
                )

    def _insert_ledger(self, entry: LedgerEntry) -> None:
        self._connection.execute(
            """
            INSERT INTO agent_ledger(
                entry_id, run_id, sequence_no, subject_kind, subject_id,
                event_type, status, phase, phase_id, tool_name, tool_call_id,
                attempt_id, provider_name, provider_call_id, resource_class,
                resource_id, input_digest, output_digest, schema_version,
                budget_before_json, budget_after_json, retry_count, lease_id,
                idempotency_key, reason_code, error_code, metadata_json,
                previous_entry_digest, entry_digest, created_at
            ) VALUES (
                :entry_id, :run_id, :sequence_no, :subject_kind, :subject_id,
                :event_type, :status, :phase, :phase_id, :tool_name, :tool_call_id,
                :attempt_id, :provider_name, :provider_call_id, :resource_class,
                :resource_id, :input_digest, :output_digest, :schema_version,
                :budget_before_json, :budget_after_json, :retry_count, :lease_id,
                :idempotency_key, :reason_code, :error_code, :metadata_json,
                :previous_entry_digest, :entry_digest, :created_at
            )
            """,
            {
                "entry_id": entry.entry_id,
                "run_id": entry.run_id,
                "sequence_no": entry.sequence_no,
                "subject_kind": entry.subject_kind.value,
                "subject_id": entry.subject_id,
                "event_type": entry.event_type,
                "status": entry.status.value,
                "phase": entry.phase.value if entry.phase else None,
                "phase_id": entry.phase_id,
                "tool_name": entry.tool_name,
                "tool_call_id": entry.tool_call_id,
                "attempt_id": entry.attempt_id,
                "provider_name": entry.provider_name,
                "provider_call_id": entry.provider_call_id,
                "resource_class": entry.resource_class,
                "resource_id": entry.resource_id,
                "input_digest": entry.input_digest,
                "output_digest": entry.output_digest,
                "schema_version": entry.schema_version,
                "budget_before_json": canonical_json(entry.budget_before),
                "budget_after_json": canonical_json(entry.budget_after),
                "retry_count": entry.retry_count,
                "lease_id": entry.lease_id,
                "idempotency_key": entry.idempotency_key,
                "reason_code": entry.reason_code,
                "error_code": entry.error_code.value if entry.error_code else None,
                "metadata_json": canonical_json(entry.metadata),
                "previous_entry_digest": entry.previous_entry_digest,
                "entry_digest": entry.entry_digest,
                "created_at": entry.created_at.isoformat(),
            },
        )

    def _terminal_ledger_exists(self, entry: LedgerEntry) -> bool:
        rows = self._connection.execute(
            """
            SELECT status FROM agent_ledger
            WHERE run_id = ? AND subject_kind = ? AND subject_id = ?
            """,
            (entry.run_id, entry.subject_kind.value, entry.subject_id),
        ).fetchall()
        return any(
            ExecutionStatus(row["status"]) in LEDGER_TERMINAL_STATUSES
            for row in rows
        )

    def _run_ledger_entry(self, run: AgentRun) -> LedgerEntry:
        return LedgerEntry.create(
            entry_id=self._id_factory("ledger"),
            run_id=run.run_id,
            subject_kind=LedgerSubjectKind.RUN,
            subject_id=run.run_id,
            event_type=f"run_{run.status.value}",
            status=run.status,
            input_digest=run.input_digest,
            output_digest=run.output_digest,
            schema_version=run.schema_version,
            budget_before=run.budget_before,
            budget_after=run.budget_after,
            retry_count=run.retry_count,
            lease_id=run.lease_id,
            idempotency_key=run.idempotency_key,
            reason_code=run.reason_code,
            metadata={
                "definition_hash": run.definition_hash,
                "query_snapshot_id": run.query_snapshot_id,
                "trace_id": run.trace_id,
            },
            created_at=(run.finished_at or run.started_at or run.created_at),
        )

    def _tool_call_ledger_entry(self, tool_call: ToolCall) -> LedgerEntry:
        return LedgerEntry.create(
            entry_id=self._id_factory("ledger"),
            run_id=tool_call.run_id,
            subject_kind=LedgerSubjectKind.TOOL_CALL,
            subject_id=tool_call.tool_call_id,
            event_type=f"tool_call_{tool_call.status.value}",
            status=tool_call.status,
            phase=tool_call.phase,
            phase_id=tool_call.phase_id,
            tool_name=tool_call.tool_name,
            tool_call_id=tool_call.tool_call_id,
            provider_name=tool_call.provider_name,
            resource_class=tool_call.resource_class,
            resource_id=tool_call.resource_id,
            input_digest=tool_call.input_digest,
            output_digest=tool_call.output_digest,
            schema_version=tool_call.schema_version,
            budget_before=tool_call.budget_before,
            budget_after=tool_call.budget_after,
            retry_count=tool_call.retry_count,
            lease_id=tool_call.lease_id,
            idempotency_key=tool_call.idempotency_key,
            reason_code=tool_call.reason_code,
            error_code=tool_call.error_code,
            metadata={"idempotent": tool_call.idempotent},
            created_at=(
                tool_call.finished_at
                or tool_call.started_at
                or tool_call.created_at
            ),
        )

    def _provider_call_ledger_entry(self, attempt: ToolAttempt) -> LedgerEntry:
        assert attempt.provider_name is not None
        assert attempt.provider_call_id is not None
        return LedgerEntry.create(
            entry_id=self._id_factory("ledger"),
            run_id=attempt.run_id,
            subject_kind=LedgerSubjectKind.PROVIDER_CALL,
            subject_id=attempt.provider_call_id,
            event_type=f"provider_call_{attempt.status.value}",
            status=attempt.status,
            phase=attempt.phase,
            phase_id=attempt.phase_id,
            tool_name=attempt.tool_name,
            tool_call_id=attempt.tool_call_id,
            attempt_id=attempt.attempt_id,
            provider_name=attempt.provider_name,
            provider_call_id=attempt.provider_call_id,
            resource_class=attempt.resource_class,
            resource_id=attempt.resource_id,
            input_digest=attempt.input_digest,
            output_digest=attempt.output_digest,
            schema_version=attempt.schema_version,
            budget_before=attempt.budget_before,
            budget_after=attempt.budget_after,
            retry_count=attempt.retry_count,
            lease_id=attempt.lease_id,
            idempotency_key=attempt.idempotency_key,
            reason_code=attempt.reason_code,
            error_code=attempt.error_code,
            metadata={"attempt_id": attempt.attempt_id},
            created_at=(
                attempt.finished_at or attempt.started_at or attempt.created_at
            ),
        )

    def _attempt_ledger_entry(self, attempt: ToolAttempt) -> LedgerEntry:
        return LedgerEntry.create(
            entry_id=self._id_factory("ledger"),
            run_id=attempt.run_id,
            subject_kind=LedgerSubjectKind.ATTEMPT,
            subject_id=attempt.attempt_id,
            event_type=f"attempt_{attempt.status.value}",
            status=attempt.status,
            phase=attempt.phase,
            phase_id=attempt.phase_id,
            tool_name=attempt.tool_name,
            tool_call_id=attempt.tool_call_id,
            attempt_id=attempt.attempt_id,
            provider_name=attempt.provider_name,
            provider_call_id=attempt.provider_call_id,
            resource_class=attempt.resource_class,
            resource_id=attempt.resource_id,
            input_digest=attempt.input_digest,
            output_digest=attempt.output_digest,
            schema_version=attempt.schema_version,
            budget_before=attempt.budget_before,
            budget_after=attempt.budget_after,
            retry_count=attempt.retry_count,
            lease_id=attempt.lease_id,
            idempotency_key=attempt.idempotency_key,
            reason_code=attempt.reason_code,
            error_code=attempt.error_code,
            metadata={"idempotent": attempt.idempotent},
            created_at=(
                attempt.finished_at or attempt.started_at or attempt.created_at
            ),
        )

    def _get_run(self, run_id: str) -> AgentRun:
        row = self._connection.execute(
            "SELECT * FROM agent_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "AgentRun does not exist",
                details={"run_id": run_id},
            )
        return self._run_from_row(row)

    def _get_attempt(self, attempt_id: str) -> ToolAttempt:
        row = self._connection.execute(
            "SELECT * FROM tool_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt does not exist",
                details={"attempt_id": attempt_id},
            )
        return self._attempt_from_row(row)

    def _get_tool_call(self, tool_call_id: str) -> ToolCall:
        row = self._connection.execute(
            "SELECT * FROM tool_calls WHERE tool_call_id = ?",
            (tool_call_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool call does not exist",
                details={"tool_call_id": tool_call_id},
            )
        return self._tool_call_from_row(row)

    def _run_exists(self, run_id: str) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM agent_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            is not None
        )

    @staticmethod
    def _run_identity_from_row(row: sqlite3.Row) -> RunIdentity:
        reserved_at = _timestamp(row["reserved_at"])
        assert reserved_at is not None
        return RunIdentity(
            run_id=row["run_id"],
            request_id=row["request_id"],
            idempotency_key=row["idempotency_key"],
            reserved_at=reserved_at,
            schema_version=row["schema_version"],
        )

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> AgentRun:
        created_at = _timestamp(row["created_at"])
        assert created_at is not None
        return AgentRun(
            run_id=row["run_id"],
            request_id=row["request_id"],
            idempotency_key=row["idempotency_key"],
            query_snapshot_id=row["query_snapshot_id"],
            query_snapshot_digest=row["query_snapshot_digest"],
            definition_hash=row["definition_hash"],
            definition_name=row["definition_name"],
            definition_version=row["definition_version"],
            trace_id=row["trace_id"],
            scope_digest=row["scope_digest"],
            status=ExecutionStatus(row["status"]),
            input_digest=row["input_digest"],
            output_digest=row["output_digest"],
            schema_version=row["schema_version"],
            budget_before=_json_mapping(row["budget_before_json"]),
            budget_after=_json_mapping(row["budget_after_json"]),
            retry_count=row["retry_count"],
            lease_id=row["lease_id"],
            parent_run_id=row["parent_run_id"],
            reexecutes_run_id=row["reexecutes_run_id"],
            deadline_at=_timestamp(row["deadline_at"]),
            created_at=created_at,
            started_at=_timestamp(row["started_at"]),
            heartbeat_at=_timestamp(row["heartbeat_at"]),
            cancel_requested_at=_timestamp(row["cancel_requested_at"]),
            finished_at=_timestamp(row["finished_at"]),
            reason_code=row["reason_code"],
        )

    @staticmethod
    def _tool_call_from_row(row: sqlite3.Row) -> ToolCall:
        created_at = _timestamp(row["created_at"])
        assert created_at is not None
        return ToolCall(
            tool_call_id=row["tool_call_id"],
            run_id=row["run_id"],
            phase=CausalPhase(row["phase"]),
            phase_id=row["phase_id"],
            tool_name=row["tool_name"],
            provider_name=row["provider_name"],
            resource_class=row["resource_class"],
            resource_id=row["resource_id"],
            input_digest=row["input_digest"],
            schema_version=row["schema_version"],
            budget_ceiling=_json_mapping(row["budget_ceiling_json"]),
            budget_before=_json_mapping(row["budget_before_json"]),
            budget_after=_json_mapping(row["budget_after_json"]),
            retry_count=row["retry_count"],
            lease_id=row["lease_id"],
            idempotent=bool(row["idempotent"]),
            idempotency_key=row["idempotency_key"],
            deadline_at=_timestamp(row["deadline_at"]),
            created_at=created_at,
            status=ExecutionStatus(row["status"]),
            output_digest=row["output_digest"],
            started_at=_timestamp(row["started_at"]),
            finished_at=_timestamp(row["finished_at"]),
            reason_code=row["reason_code"],
            error_code=_error_code(row["error_code"]),
        )

    @staticmethod
    def _attempt_from_row(row: sqlite3.Row) -> ToolAttempt:
        created_at = _timestamp(row["created_at"])
        assert created_at is not None
        return ToolAttempt(
            attempt_id=row["attempt_id"],
            tool_call_id=row["tool_call_id"],
            run_id=row["run_id"],
            phase=CausalPhase(row["phase"]),
            phase_id=row["phase_id"],
            tool_name=row["tool_name"],
            provider_name=row["provider_name"],
            provider_call_id=row["provider_call_id"],
            resource_class=row["resource_class"],
            resource_id=row["resource_id"],
            status=ExecutionStatus(row["status"]),
            input_digest=row["input_digest"],
            output_digest=row["output_digest"],
            schema_version=row["schema_version"],
            budget_ceiling=_json_mapping(row["budget_ceiling_json"]),
            budget_before=_json_mapping(row["budget_before_json"]),
            budget_after=_json_mapping(row["budget_after_json"]),
            retry_count=row["retry_count"],
            lease_id=row["lease_id"],
            idempotent=bool(row["idempotent"]),
            idempotency_key=row["idempotency_key"],
            deadline_at=_timestamp(row["deadline_at"]),
            created_at=created_at,
            started_at=_timestamp(row["started_at"]),
            finished_at=_timestamp(row["finished_at"]),
            reason_code=row["reason_code"],
            error_code=_error_code(row["error_code"]),
        )

    @staticmethod
    def _ledger_from_row(row: sqlite3.Row) -> LedgerEntry:
        created_at = _timestamp(row["created_at"])
        assert created_at is not None
        return LedgerEntry(
            entry_id=row["entry_id"],
            run_id=row["run_id"],
            subject_kind=LedgerSubjectKind(row["subject_kind"]),
            subject_id=row["subject_id"],
            event_type=row["event_type"],
            status=ExecutionStatus(row["status"]),
            input_digest=row["input_digest"],
            schema_version=row["schema_version"],
            budget_before=_json_mapping(row["budget_before_json"]),
            budget_after=_json_mapping(row["budget_after_json"]),
            retry_count=row["retry_count"],
            created_at=created_at,
            sequence_no=row["sequence_no"],
            phase=None if row["phase"] is None else CausalPhase(row["phase"]),
            phase_id=row["phase_id"],
            tool_name=row["tool_name"],
            tool_call_id=row["tool_call_id"],
            attempt_id=row["attempt_id"],
            provider_name=row["provider_name"],
            provider_call_id=row["provider_call_id"],
            resource_class=row["resource_class"],
            resource_id=row["resource_id"],
            output_digest=row["output_digest"],
            lease_id=row["lease_id"],
            idempotency_key=row["idempotency_key"],
            reason_code=row["reason_code"],
            error_code=_error_code(row["error_code"]),
            metadata=_json_mapping(row["metadata_json"]),
            previous_entry_digest=row["previous_entry_digest"],
            entry_digest=row["entry_digest"],
        )

    @staticmethod
    def _transcript_from_row(row: sqlite3.Row) -> TranscriptEntry:
        payload = _json_mapping(row["payload_json"])
        provenance = tuple(json.loads(row["provenance_json"]))
        coverage_gaps = tuple(json.loads(row["coverage_gap_json"] or "[]"))
        created_at = _timestamp(row["created_at"])
        assert created_at is not None
        return TranscriptEntry(
            transcript_entry_id=row["transcript_entry_id"],
            run_id=row["run_id"],
            trace_id=row["trace_id"],
            branch_id=row["branch_id"],
            parent_entry_id=row["parent_entry_id"],
            sequence_no=row["sequence_no"],
            entry_kind=row["entry_kind"],
            phase=None if row["phase"] is None else CausalPhase(row["phase"]),
            phase_id=row["phase_id"],
            decision_id=row["decision_id"],
            tool_call_id=row["tool_call_id"],
            attempt_id=row["attempt_id"],
            artifact_id=row["artifact_id"],
            content_digest=row["content_digest"],
            schema_version=row["schema_version"],
            projection_version=row["projection_version"],
            payload=payload,
            provenance=provenance,
            coverage_gaps=coverage_gaps,
            redaction_version=row["redaction_version"],
            compaction_version=row["compaction_version"],
            error_code=_error_code(row["error_code"]),
            previous_entry_digest=row["previous_entry_digest"],
            entry_digest=row["entry_digest"],
            created_at=created_at,
        )


__all__ = ["SQLiteRuntimeRepository"]
