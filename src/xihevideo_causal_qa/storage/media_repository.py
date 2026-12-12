from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from typing import Callable, Iterable, Iterator

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.media.timeline import (
    MediaRevisionRecord,
    MediaRevisionStatus,
    OriginalPtsMapping,
    PhysicalSegment,
    PtsMappingRow,
    TimestampPair,
    TimelineContext,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    ScopeContext,
)
from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
    ArtifactRetentionSnapshot,
)
from xihevideo_causal_qa.storage.mapping_provenance import decode_group, encode_compact


def _require_repository_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _fraction_storage(value: Fraction | int) -> str:
    try:
        resolved = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "fractional media metadata must be finite and exact",
        ) from exc
    return f"{resolved.numerator}/{resolved.denominator}"


def _fraction_from_storage(value: object) -> Fraction:
    if value is None or isinstance(value, bool):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "stored fractional media metadata is missing",
        )
    try:
        return Fraction(str(value))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "stored fractional media metadata is invalid",
            details={"value": value},
        ) from exc


def _named_row(cursor: sqlite3.Cursor, row: object) -> object:
    if row is None or hasattr(row, "keys"):
        return row
    description = cursor.description or ()
    return {
        str(column[0]): value
        for column, value in zip(description, row)
    }


def _row_value(row: object, key: str, index: int) -> object:
    if hasattr(row, "keys"):
        return row[key]  # type: ignore[index]
    return row[index]  # type: ignore[index]


def _timestamp_payload(timestamp: RawTimestamp) -> dict[str, object]:
    return {
        "stream_index": timestamp.stream_index,
        "pts": timestamp.pts,
        "time_base": timestamp.time_base,
        "duration_pts": timestamp.duration_pts,
    }


def _pair_payload(pair: TimestampPair) -> dict[str, object]:
    return {
        "local": _timestamp_payload(pair.local),
        "original": _timestamp_payload(pair.original),
        "source_checksum": pair.source_checksum,
        "mapping_error_ms": _fraction_storage(pair.mapping_error_ms),
    }


def _mapping_row_payload(row: PtsMappingRow) -> dict[str, object]:
    return {
        "local_pts": row.local_pts,
        "local_timebase": row.local_timebase,
        "original_pts": row.original_pts,
        "source_timebase": row.source_timebase,
        "source_checksum": row.source_checksum,
        "local_ms": _fraction_storage(row.local_ms),
        "global_ms": _fraction_storage(row.global_ms),
        "requested_start_ms": row.requested_start_ms,
        "actual_first_decode_pts_ms": _fraction_storage(
            row.actual_first_decode_pts_ms
        ),
        "mapping_error_ms": _fraction_storage(row.mapping_error_ms),
        "timestamp_mapping_version": row.timestamp_mapping_version,
        "mapping_status": row.mapping_status,
        "is_boundary": row.is_boundary,
    }


def _mapping_provenance(
    mapping: OriginalPtsMapping,
    row: PtsMappingRow,
) -> str:
    """Legacy representation, retained for compatibility tools and fixtures."""
    return canonical_json(
        {
            "schema_version": "original_pts_mapping.v1",
            "mapping": {
                "source_origin_ms": _fraction_storage(mapping.source_origin_ms),
                "requested_start_ms": mapping.requested_start_ms,
                "timestamp_order": mapping.timestamp_order,
                "mapping_status": mapping.mapping_status,
                "failure_reasons": mapping.failure_reasons,
                "timestamps": tuple(
                    _pair_payload(pair) for pair in mapping.timestamps
                ),
            },
            "row": _mapping_row_payload(row),
        }
    )


def _mapping_row_identity(row: PtsMappingRow) -> tuple[object, ...]:
    payload = _mapping_row_payload(row)
    return tuple(payload[key] for key in payload)


_REVISION_SELECT = """
SELECT
    revisions.revision_id,
    revisions.tenant_id,
    revisions.organization_id,
    revisions.video_id,
    revisions.source_checksum,
    revisions.storage_checksum,
    revisions.media_fingerprint,
    revisions.timeline_version,
    revisions.policy_snapshot_id,
    revisions.policy_config_hash,
    revisions.sampling_profile_hash,
    revisions.storage_key,
    revisions.duration_ms,
    revisions.source_timebase,
    revisions.status,
    revisions.stale_reason_code,
    revisions.provenance_json,
    revisions.created_at,
    policies.config_hash,
    policies.sampling_profile_hash
FROM original_video_revisions AS revisions
LEFT JOIN processing_policy_snapshots AS policies
    ON policies.policy_snapshot_id = revisions.policy_snapshot_id
"""


@dataclass(frozen=True, slots=True)
class RevisionInsertOutcome:
    record: MediaRevisionRecord
    created: bool


@dataclass(frozen=True, slots=True)
class RepositoryPublishOutcome:
    published: bool
    active_revision_id: str | None
    previous_revision_id: str | None


@dataclass(frozen=True, slots=True)
class _StoredRevision:
    record: MediaRevisionRecord
    tenant_id: str
    organization_id: str
    storage_checksum: str
    status: MediaRevisionStatus
    stale_reason_code: str | None


@dataclass(frozen=True, slots=True)
class RevisionMetadata:
    record: MediaRevisionRecord
    tenant_id: str
    organization_id: str
    storage_checksum: str
    status: MediaRevisionStatus
    stale_reason_code: str | None


@dataclass(frozen=True, slots=True)
class StoredPtsMapping:
    revision_id: str
    source_checksum: str
    timeline_version: str
    timestamp_mapping_version: str
    rows: tuple[PtsMappingRow, ...]
    source_origin_ms: Fraction
    requested_start_ms: int
    timestamp_order: str
    mapping_status: str
    failure_reasons: tuple[str, ...]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ArtifactIntegrityResult:
    valid: bool
    artifact_count: int
    reasons: tuple[str, ...]


class MediaRepository:
    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        storage_checksum_reader: Callable[[str], str],
    ) -> None:
        self._ensure_foreign_keys(connection)
        self._connection = connection
        self._storage_checksum_reader = storage_checksum_reader

    @staticmethod
    def _ensure_foreign_keys(connection: sqlite3.Connection) -> None:
        try:
            row = connection.execute("PRAGMA foreign_keys").fetchone()
        except sqlite3.DatabaseError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "media repository requires SQLite foreign key enforcement",
                details={
                    "foreign_keys": None,
                    "in_transaction": connection.in_transaction,
                },
            ) from exc

        foreign_keys = 0 if row is None else int(row[0])
        if foreign_keys != 1 and not connection.in_transaction:
            try:
                connection.execute("PRAGMA foreign_keys = ON")
                row = connection.execute("PRAGMA foreign_keys").fetchone()
            except sqlite3.DatabaseError as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "media repository requires SQLite foreign key enforcement",
                    details={
                        "foreign_keys": foreign_keys,
                        "in_transaction": connection.in_transaction,
                    },
                ) from exc
            foreign_keys = 0 if row is None else int(row[0])

        if foreign_keys != 1:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "media repository requires SQLite foreign key enforcement",
                details={
                    "foreign_keys": foreign_keys,
                    "in_transaction": connection.in_transaction,
                },
            )

    def read_storage_checksum(self, storage_key: str) -> str:
        return self._storage_checksum_reader(storage_key)

    def get_revision_metadata(self, revision_id: str) -> RevisionMetadata:
        """Return revision identity and lifecycle metadata without probing storage."""
        _require_repository_text("revision_id", revision_id)
        stored = self._require_revision(revision_id)
        return RevisionMetadata(
            record=stored.record,
            tenant_id=stored.tenant_id,
            organization_id=stored.organization_id,
            storage_checksum=stored.storage_checksum,
            status=stored.status,
            stale_reason_code=stored.stale_reason_code,
        )

    def check_revision_storage(
        self,
        revision_id: str,
    ) -> tuple[str, str | None]:
        """Check source bytes while preserving retryable storage failures."""
        metadata = self.get_revision_metadata(revision_id)
        try:
            actual_checksum = self.read_storage_checksum(
                metadata.record.storage_key
            )
        except Exception as exc:
            return "failed_retryable", f"storage_checksum_read_failed:{type(exc).__name__}"
        expected = {
            metadata.storage_checksum,
            metadata.record.revision.source_checksum,
        }
        if expected != {actual_checksum}:
            return "invalid", "storage_checksum_mismatch"
        return "ready", None

    def find_source_revision(
        self,
        *,
        tenant_id: str,
        organization_id: str,
        video_id: str,
        source_checksum: str,
    ) -> MediaRevisionRecord | None:
        stored = self._find_source_revision(
            tenant_id=tenant_id,
            organization_id=organization_id,
            video_id=video_id,
            source_checksum=source_checksum,
        )
        if stored is None:
            return None
        self._revalidate_storage(stored)
        return stored.record

    def insert_source_revision(
        self,
        *,
        tenant_id: str,
        organization_id: str,
        record: MediaRevisionRecord,
        policy: ProcessingPolicySnapshot,
        storage_checksum: str,
    ) -> RevisionInsertOutcome:
        timestamp = record.created_at.isoformat()
        created = False
        stored: _StoredRevision | None = None
        with self._write_transaction():
            self._ensure_policy_snapshot(policy, created_at=timestamp)
            self._connection.execute(
                """
                INSERT INTO original_videos(
                    tenant_id,
                    organization_id,
                    video_id,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, organization_id, video_id) DO NOTHING
                """,
                (
                    tenant_id,
                    organization_id,
                    record.revision.video_id,
                    timestamp,
                    timestamp,
                ),
            )
            cursor = self._connection.execute(
                """
                INSERT INTO original_video_revisions(
                    revision_id,
                    tenant_id,
                    organization_id,
                    video_id,
                    source_checksum,
                    storage_checksum,
                    media_fingerprint,
                    timeline_version,
                    policy_snapshot_id,
                    policy_config_hash,
                    sampling_profile_hash,
                    storage_key,
                    duration_ms,
                    source_timebase,
                    status,
                    stale_reason_code,
                    provenance_json,
                    created_at,
                    status_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    tenant_id,
                    organization_id,
                    video_id,
                    source_checksum
                ) DO NOTHING
                """,
                (
                    record.revision.revision_id,
                    tenant_id,
                    organization_id,
                    record.revision.video_id,
                    record.revision.source_checksum,
                    storage_checksum,
                    record.revision.media_fingerprint,
                    record.revision.timeline_version,
                    record.policy_snapshot_id,
                    record.policy_config_hash,
                    record.sampling_profile_hash,
                    record.storage_key,
                    record.duration_ms,
                    record.source_timebase,
                    MediaRevisionStatus.STAGED.value,
                    None,
                    canonical_json(record.revision.provenance),
                    timestamp,
                    timestamp,
                ),
            )
            created = cursor.rowcount == 1
            stored = self._find_source_revision(
                tenant_id=tenant_id,
                organization_id=organization_id,
                video_id=record.revision.video_id,
                source_checksum=record.revision.source_checksum,
            )
            if stored is None:
                raise RuntimeError("source revision insert did not produce a row")

        if not created:
            self._revalidate_storage(stored)
        return RevisionInsertOutcome(record=stored.record, created=created)

    def get_revision(self, scope: ScopeContext) -> MediaRevisionRecord:
        stored = self._find_scoped_revision(
            tenant_id=scope.tenant_id,
            organization_id=scope.organization_id,
            video_id=scope.video_id,
            revision_id=scope.revision_id,
        )
        if stored is None:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "media revision does not exist in the requested scope",
                details={
                    "revision_id": scope.revision_id,
                    "mismatched_fields": ("revision_id",),
                },
            )
        TimelineContext(
            revision_id=stored.record.revision.revision_id,
            source_checksum=stored.record.revision.source_checksum,
            timeline_version=stored.record.revision.timeline_version,
        ).require(
            revision_id=scope.revision_id,
            source_checksum=scope.source_checksum,
            timeline_version=scope.timeline_version,
        )
        self._revalidate_storage(stored)
        return stored.record

    def commit_pts_mapping(
        self,
        mapping: OriginalPtsMapping,
        *,
        committed_at: datetime,
    ) -> None:
        """Append one validated mapping version without replacing history."""
        if not isinstance(mapping, OriginalPtsMapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "PTS mapping persistence requires OriginalPtsMapping",
            )
        if committed_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "mapping commit time must be timezone-aware",
            )
        metadata = self.get_revision_metadata(mapping.revision.revision_id)
        revision = metadata.record.revision
        mismatched = tuple(
            field
            for field, expected, actual in (
                ("source_checksum", revision.source_checksum, mapping.revision.source_checksum),
                ("timeline_version", revision.timeline_version, mapping.revision.timeline_version),
                ("video_id", revision.video_id, mapping.revision.video_id),
            )
            if expected != actual
        )
        if mismatched:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "PTS mapping does not match the immutable revision identity",
                details={"mismatched_fields": mismatched},
            )
        if not mapping.rows:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "cannot persist an empty PTS mapping",
            )

        timestamp = committed_at.isoformat()
        row_payloads = tuple(_mapping_row_payload(row) for row in mapping.rows)
        mapping_meta = {
            'source_origin_ms': _fraction_storage(mapping.source_origin_ms),
            'requested_start_ms': mapping.requested_start_ms,
            'timestamp_order': mapping.timestamp_order,
            'mapping_status': mapping.mapping_status,
            'failure_reasons': mapping.failure_reasons,
            'timestamps': tuple(_pair_payload(pair) for pair in mapping.timestamps),
        }
        provenance = encode_compact({
            'tenant_id': metadata.tenant_id, 'organization_id': metadata.organization_id,
            'video_id': revision.video_id, 'original_video_revision_id': revision.revision_id,
            'source_checksum': revision.source_checksum, 'timeline_version': revision.timeline_version,
            'timestamp_mapping_version': mapping.timestamp_mapping_version,
        }, mapping_meta, row_payloads)
        mapping_ids = tuple('pts-row-' + sha256_digest({
            'revision_id': revision.revision_id,
            'timestamp_mapping_version': mapping.timestamp_mapping_version,
            'row_index': index, 'row': row,
        }).split(':', 1)[1][:24] for index, row in enumerate(row_payloads))
        def read_group():
            cursor = self._connection.execute(
                """
                SELECT * FROM original_pts_mappings
                WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
                  AND original_video_revision_id = ?
                  AND timestamp_mapping_version = ?
                ORDER BY local_pts, pts_mapping_id
                """,
                (
                    metadata.tenant_id,
                    metadata.organization_id,
                    revision.video_id,
                    revision.revision_id,
                    mapping.timestamp_mapping_version,
                ),
            )
            return tuple(dict(_named_row(cursor, row)) for row in cursor.fetchall())

        existing_rows = read_group()
        if existing_rows:
            existing = self._decode_stored_mapping(existing_rows, revision_id=revision.revision_id,
                source_checksum=revision.source_checksum, timeline_version=revision.timeline_version)
            shared, stored_payloads = None, []
            for _, shared_meta, row_meta in decode_group(existing_rows):
                if shared is None:
                    shared = shared_meta
                elif shared != shared_meta:
                    raise ContractError(ErrorCode.MAPPING_INVALID, 'stored mapping shared content differs')
                stored_payloads.append(row_meta)
            if (tuple(_mapping_row_identity(row) for row in existing.rows)
                    != tuple(_mapping_row_identity(row) for row in mapping.rows)
                    or canonical_json(shared) != canonical_json(mapping_meta)
                    or canonical_json(stored_payloads) != canonical_json(row_payloads)):
                raise RevisionMismatchError(
                    ErrorCode.MAPPING_INVALID,
                    "timestamp_mapping_version is already bound to different content",
                    details={
                        "revision_id": revision.revision_id,
                        "timestamp_mapping_version": mapping.timestamp_mapping_version,
                    },
                )
        with self._write_transaction():
            if read_group() != existing_rows:
                raise ContractError(ErrorCode.CAS_CONFLICT, 'stored mapping changed during commit')
            if existing_rows:
                return
            for index, row in enumerate(mapping.rows):
                mapping_id = mapping_ids[index]
                self._connection.execute(
                    """
                    INSERT INTO original_pts_mappings(
                        pts_mapping_id, tenant_id, organization_id, video_id,
                        original_video_revision_id, source_checksum, timeline_version,
                        physical_segment_id, analysis_window_id, local_pts,
                        local_timebase, original_pts, source_timebase, local_ms,
                        global_ms, requested_start_ms, actual_first_decode_pts_ms,
                        mapping_error_ms, timestamp_mapping_version, mapping_status,
                        provenance_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mapping_id,
                        metadata.tenant_id,
                        metadata.organization_id,
                        revision.video_id,
                        revision.revision_id,
                        revision.source_checksum,
                        revision.timeline_version,
                        row.local_pts,
                        row.local_timebase,
                        row.original_pts,
                        row.source_timebase,
                        _fraction_storage(row.local_ms),
                        _fraction_storage(row.global_ms),
                        row.requested_start_ms,
                        _fraction_storage(row.actual_first_decode_pts_ms),
                        _fraction_storage(row.mapping_error_ms),
                        mapping.timestamp_mapping_version,
                        row.mapping_status,
                        provenance[index],
                        timestamp,
                    ),
                )

    def list_pts_mappings(self, revision_id: str) -> tuple[StoredPtsMapping, ...]:
        """Read all immutable mapping versions for a revision."""
        metadata = self.get_revision_metadata(revision_id)
        cursor = self._connection.execute(
            """
            SELECT * FROM original_pts_mappings
            WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
              AND original_video_revision_id = ?
            ORDER BY created_at, timestamp_mapping_version, local_pts, pts_mapping_id
            """,
            (
                metadata.tenant_id,
                metadata.organization_id,
                metadata.record.revision.video_id,
                revision_id,
            ),
        )
        grouped: dict[str, list[object]] = {}
        for row in cursor.fetchall():
            named = _named_row(cursor, row)
            version = str(named["timestamp_mapping_version"])
            grouped.setdefault(version, []).append(named)
        return tuple(
            self._decode_stored_mapping(
                tuple(rows),
                revision_id=revision_id,
                source_checksum=metadata.record.revision.source_checksum,
                timeline_version=metadata.record.revision.timeline_version,
            )
            for _, rows in sorted(grouped.items())
        )

    def artifact_integrity_for_revision(
        self,
        revision_id: str,
    ) -> ArtifactIntegrityResult:
        """Validate stored artifact metadata without loading media bytes."""
        metadata = self.get_revision_metadata(revision_id)
        revision = metadata.record.revision
        reasons: list[str] = []
        artifacts_cursor = self._connection.execute(
            """
            SELECT * FROM physical_artifacts
            WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
              AND original_video_revision_id = ?
            ORDER BY artifact_id
            """,
            (
                metadata.tenant_id,
                metadata.organization_id,
                revision.video_id,
                revision_id,
            ),
        )
        artifacts = tuple(
            _named_row(artifacts_cursor, row)
            for row in artifacts_cursor.fetchall()
        )
        artifact_ids: set[str] = set()
        for artifact in artifacts:
            artifact_id = str(artifact["artifact_id"])
            artifact_ids.add(artifact_id)
            if any(
                str(artifact[field]) != expected
                for field, expected in (
                    ("tenant_id", metadata.tenant_id),
                    ("organization_id", metadata.organization_id),
                    ("video_id", revision.video_id),
                    ("original_video_revision_id", revision_id),
                    ("source_checksum", revision.source_checksum),
                    ("timeline_version", revision.timeline_version),
                )
            ):
                reasons.append(f"artifact_scope_mismatch:{artifact_id}")
            if (
                not str(artifact["storage_key"]).strip()
                or not str(artifact["content_digest"]).strip()
                or int(artifact["size_bytes"]) < 0
            ):
                reasons.append(f"artifact_metadata_invalid:{artifact_id}")
            try:
                source_refs = json.loads(str(artifact["source_refs_json"]))
                provenance = json.loads(str(artifact["provenance_json"]))
            except (TypeError, json.JSONDecodeError):
                reasons.append(f"artifact_provenance_invalid:{artifact_id}")
            else:
                refs_well_formed = (isinstance(source_refs, list) and bool(source_refs)
                                   and all(isinstance(ref, str) and ref.strip() for ref in source_refs))
                source_refs_valid = refs_well_formed and {
                    revision_id, revision.source_checksum,
                }.issubset(source_refs)
                if str(artifact["artifact_kind"]) == ArtifactKind.RUNTIME_OBSERVATION.value:
                    # Runtime observations reference evidence/tool receipts, not
                    # necessarily the raw source roots. Their canonical ID binds
                    # the complete revision scope and immutable metadata. Verify
                    # that identity so legacy query history stays valid without
                    # rewriting references or relaxing scope/deletion checks.
                    source_refs_valid = False
                    if refs_well_formed:
                        try:
                            scope = ScopeContext(metadata.tenant_id, metadata.organization_id,
                                revision.video_id, revision.source_checksum, revision_id,
                                revision.timeline_version, revision.provenance)
                            self._artifact_from_row(artifact, scope)
                        except (ContractError, KeyError, TypeError, ValueError):
                            pass
                        else:
                            source_refs_valid = True
                if not source_refs_valid:
                    reasons.append(f"artifact_source_refs_invalid:{artifact_id}")
                if not isinstance(provenance, (list, dict)):
                    reasons.append(f"artifact_provenance_invalid:{artifact_id}")
            if str(artifact["cleanup_status"]) == "deleted":
                reasons.append(f"artifact_deleted:{artifact_id}")

        segments_cursor = self._connection.execute(
            """
            SELECT segments.*, artifacts.content_digest AS artifact_content_digest
            FROM physical_segments AS segments
            LEFT JOIN physical_artifacts AS artifacts
              ON artifacts.artifact_id = segments.artifact_id
            WHERE segments.tenant_id = ? AND segments.organization_id = ?
              AND segments.video_id = ?
              AND segments.original_video_revision_id = ?
            ORDER BY segments.physical_segment_id
            """,
            (
                metadata.tenant_id,
                metadata.organization_id,
                revision.video_id,
                revision_id,
            ),
        )
        segments = tuple(
            _named_row(segments_cursor, row)
            for row in segments_cursor.fetchall()
        )
        mapping_versions = {
            mapping.timestamp_mapping_version
            for mapping in self.list_pts_mappings(revision_id)
        }
        for segment in segments:
            segment_id = str(segment["physical_segment_id"])
            identity_fields = (
                ("tenant_id", metadata.tenant_id),
                ("organization_id", metadata.organization_id),
                ("video_id", revision.video_id),
                ("original_video_revision_id", revision_id),
                ("source_checksum", revision.source_checksum),
                ("timeline_version", revision.timeline_version),
            )
            if any(str(segment[field]) != expected for field, expected in identity_fields):
                reasons.append(f"segment_scope_mismatch:{segment_id}")
            if str(segment["cache_status"]) != "ready":
                reasons.append(f"segment_not_ready:{segment_id}")
            if segment["artifact_id"] is None or str(segment["artifact_id"]) not in artifact_ids:
                reasons.append(f"segment_artifact_missing:{segment_id}")
            if (
                segment["actual_first_pts_ms"] is None
                or segment["actual_last_pts_ms"] is None
                or int(segment["actual_last_pts_ms"]) <= int(segment["actual_first_pts_ms"])
            ):
                reasons.append(f"segment_coverage_invalid:{segment_id}")
            if (
                segment["artifact_content_digest"] is None
                or segment["content_hash"] != segment["artifact_content_digest"]
            ):
                reasons.append(f"segment_digest_mismatch:{segment_id}")
            if str(segment["timestamp_mapping_version"]) not in mapping_versions:
                reasons.append(f"segment_mapping_missing:{segment_id}")
            try:
                _fraction_from_storage(segment["timeline_origin_ms"])
                json.loads(str(segment["provenance_json"]))
            except (ContractError, TypeError, json.JSONDecodeError):
                reasons.append(f"segment_metadata_invalid:{segment_id}")

        return ArtifactIntegrityResult(
            valid=not reasons,
            artifact_count=len(artifacts),
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def _decode_stored_mapping(
        self,
        rows: tuple[object, ...],
        *,
        revision_id: str,
        source_checksum: str,
        timeline_version: str,
    ) -> StoredPtsMapping:
        if not rows:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "stored PTS mapping has no rows",
            )
        decoded_rows: list[PtsMappingRow] = []
        source_origin_ms: Fraction | None = None
        requested_start_ms: int | None = None
        timestamp_order: str | None = None
        mapping_status: str | None = None
        failure_reasons: tuple[str, ...] = ()
        created_at: datetime | None = None
        version = str(rows[0]["timestamp_mapping_version"])
        for row, mapping_meta, row_meta in decode_group(rows):
            if str(row["timestamp_mapping_version"]) != version:
                raise ContractError(
                    ErrorCode.MAPPING_INVALID,
                    "stored mapping version group is inconsistent",
                )
            try:
                source_origin = _fraction_from_storage(
                    mapping_meta["source_origin_ms"]
                )
                current_requested_start = int(mapping_meta["requested_start_ms"])
                current_order = str(mapping_meta["timestamp_order"])
                current_mapping_status = str(mapping_meta["mapping_status"])
                current_failures = tuple(mapping_meta.get("failure_reasons", ()))
                is_boundary = bool(row_meta["is_boundary"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ContractError(
                    ErrorCode.MAPPING_INVALID,
                    "stored PTS mapping provenance is invalid",
                ) from exc
            current_created_at = datetime.fromisoformat(str(row["created_at"]))
            if source_origin_ms is None:
                source_origin_ms = source_origin
                requested_start_ms = current_requested_start
                timestamp_order = current_order
                mapping_status = current_mapping_status
                failure_reasons = current_failures
                created_at = current_created_at
            elif (
                source_origin_ms != source_origin
                or requested_start_ms != current_requested_start
                or timestamp_order != current_order
                or mapping_status != current_mapping_status
                or failure_reasons != current_failures
            ):
                raise ContractError(
                    ErrorCode.MAPPING_INVALID,
                    "stored PTS mapping metadata is inconsistent",
                )
            decoded_rows.append(
                PtsMappingRow(
                    local_pts=int(row["local_pts"]),
                    local_timebase=str(row["local_timebase"]),
                    original_pts=int(row["original_pts"]),
                    source_timebase=str(row["source_timebase"]),
                    source_checksum=str(row["source_checksum"]),
                    local_ms=_fraction_from_storage(row["local_ms"]),
                    global_ms=_fraction_from_storage(row["global_ms"]),
                    requested_start_ms=int(row["requested_start_ms"]),
                    actual_first_decode_pts_ms=_fraction_from_storage(
                        row["actual_first_decode_pts_ms"]
                    ),
                    mapping_error_ms=_fraction_from_storage(row["mapping_error_ms"]),
                    timestamp_mapping_version=version,
                    mapping_status=str(row["mapping_status"]),
                    is_boundary=is_boundary,
                )
            )
        if source_origin_ms is None or requested_start_ms is None or timestamp_order is None:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "stored PTS mapping metadata is missing",
            )
        if any(
            row.source_checksum != source_checksum
            or row.mapping_status != mapping_status
            for row in decoded_rows
        ):
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "stored PTS mapping row identity is inconsistent",
                details={"revision_id": revision_id},
            )
        if any(
            str(row["timeline_version"]) != timeline_version
            for row in rows
        ):
            raise RevisionMismatchError(
                ErrorCode.TIMELINE_MISMATCH,
                "stored PTS mapping timeline identity is inconsistent",
                details={"revision_id": revision_id},
            )
        decoded_rows.sort(key=lambda item: (item.local_ms, item.local_pts))
        return StoredPtsMapping(
            revision_id=revision_id,
            source_checksum=source_checksum,
            timeline_version=timeline_version,
            timestamp_mapping_version=version,
            rows=tuple(decoded_rows),
            source_origin_ms=source_origin_ms,
            requested_start_ms=requested_start_ms,
            timestamp_order=timestamp_order,
            mapping_status=mapping_status or "invalid",
            failure_reasons=failure_reasons,
            created_at=created_at or datetime.fromisoformat(str(rows[0]["created_at"])),
        )

    def active_revision_for(self, revision_id: str) -> str | None:
        stored = self._require_revision(revision_id)
        row = self._connection.execute(
            """
            SELECT active_original_revision_id
            FROM original_videos
            WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
            """,
            (
                stored.tenant_id,
                stored.organization_id,
                stored.record.revision.video_id,
            ),
        ).fetchone()
        if row is None:
            raise RuntimeError("media revision has no stable video identity row")
        return row[0]

    def publish_revision(
        self,
        revision_id: str,
        expected_active_revision_id: str | None,
        *,
        published_at: datetime,
    ) -> RepositoryPublishOutcome:
        published_at_text = published_at.isoformat()
        outcome: RepositoryPublishOutcome | None = None
        with self._write_transaction():
            stored = self._require_revision(revision_id)
            identity = (
                stored.tenant_id,
                stored.organization_id,
                stored.record.revision.video_id,
            )
            pointer = self._connection.execute(
                """
                SELECT active_original_revision_id, expected_previous_revision_id
                FROM original_videos
                WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
                """,
                identity,
            ).fetchone()
            if pointer is None:
                raise RuntimeError("media revision has no stable video identity row")
            current_active = pointer[0]
            if current_active != expected_active_revision_id:
                outcome = RepositoryPublishOutcome(
                    published=False,
                    active_revision_id=current_active,
                    previous_revision_id=current_active,
                )
            elif current_active == revision_id:
                outcome = RepositoryPublishOutcome(
                    published=True,
                    active_revision_id=revision_id,
                    previous_revision_id=pointer[1],
                )
            else:
                if expected_active_revision_id is None:
                    cursor = self._connection.execute(
                        """
                        UPDATE original_videos
                        SET active_original_revision_id = ?,
                            expected_previous_revision_id = NULL,
                            updated_at = ?
                        WHERE tenant_id = ?
                          AND organization_id = ?
                          AND video_id = ?
                          AND active_original_revision_id IS NULL
                        """,
                        (revision_id, published_at_text, *identity),
                    )
                else:
                    cursor = self._connection.execute(
                        """
                        UPDATE original_videos
                        SET active_original_revision_id = ?,
                            expected_previous_revision_id = ?,
                            updated_at = ?
                        WHERE tenant_id = ?
                          AND organization_id = ?
                          AND video_id = ?
                          AND active_original_revision_id = ?
                        """,
                        (
                            revision_id,
                            expected_active_revision_id,
                            published_at_text,
                            *identity,
                            expected_active_revision_id,
                        ),
                    )
                if cursor.rowcount != 1:
                    current = self._connection.execute(
                        """
                        SELECT active_original_revision_id
                        FROM original_videos
                        WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
                        """,
                        identity,
                    ).fetchone()
                    active_revision_id = None if current is None else current[0]
                    outcome = RepositoryPublishOutcome(
                        published=False,
                        active_revision_id=active_revision_id,
                        previous_revision_id=active_revision_id,
                    )
                else:
                    if current_active is not None:
                        self._connection.execute(
                            """
                            UPDATE original_video_revisions
                            SET status = ?, stale_reason_code = ?, status_updated_at = ?
                            WHERE revision_id = ?
                            """,
                            (
                                MediaRevisionStatus.STALE.value,
                                "superseded",
                                published_at_text,
                                current_active,
                            ),
                        )
                    self._connection.execute(
                        """
                        UPDATE original_video_revisions
                        SET status = ?, stale_reason_code = NULL, status_updated_at = ?
                        WHERE revision_id = ?
                        """,
                        (
                            MediaRevisionStatus.ACTIVE.value,
                            published_at_text,
                            revision_id,
                        ),
                    )
                    sequence = self._connection.execute(
                        "SELECT COALESCE(MAX(publication_sequence), 0) + 1 "
                        "FROM media_revision_publications"
                    ).fetchone()[0]
                    publication_digest = sha256_digest(
                        {
                            "sequence": sequence,
                            "tenant_id": identity[0],
                            "organization_id": identity[1],
                            "video_id": identity[2],
                            "previous_revision_id": current_active,
                            "active_revision_id": revision_id,
                            "published_at": published_at,
                        }
                    )
                    publication_id = (
                        f"publication-{publication_digest.split(':', 1)[1][:24]}"
                    )
                    self._connection.execute(
                        """
                        INSERT INTO media_revision_publications(
                            publication_id,
                            publication_sequence,
                            tenant_id,
                            organization_id,
                            video_id,
                            expected_previous_revision_id,
                            previous_revision_id,
                            active_revision_id,
                            published_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            publication_id,
                            sequence,
                            *identity,
                            expected_active_revision_id,
                            current_active,
                            revision_id,
                            published_at_text,
                        ),
                    )
                    outcome = RepositoryPublishOutcome(
                        published=True,
                        active_revision_id=revision_id,
                        previous_revision_id=current_active,
                    )

        if outcome is None:
            raise RuntimeError("publication transaction produced no outcome")
        return outcome

    def mark_revision_stale(
        self,
        revision_id: str,
        reason_code: str,
        *,
        marked_at: datetime,
    ) -> None:
        with self._write_transaction():
            self._require_revision(revision_id)
            self._connection.execute(
                """
                UPDATE original_video_revisions
                SET status = ?, stale_reason_code = ?, status_updated_at = ?
                WHERE revision_id = ?
                """,
                (
                    MediaRevisionStatus.STALE.value,
                    reason_code,
                    marked_at.isoformat(),
                    revision_id,
                ),
            )

    def save_processing_policy_snapshot(self, policy: ProcessingPolicySnapshot, *, created_at: datetime) -> None:
        """Register a reprocessing policy without changing the immutable source revision."""
        if not isinstance(policy, ProcessingPolicySnapshot):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "a frozen processing policy is required")
        if not isinstance(created_at, datetime) or created_at.tzinfo is None or created_at.utcoffset() is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "policy creation time must be timezone-aware")
        with self._write_transaction():
            self._ensure_policy_snapshot(policy, created_at=created_at.isoformat())

    def _ensure_policy_snapshot(
        self,
        policy: ProcessingPolicySnapshot,
        *,
        created_at: str,
    ) -> None:
        settings_json = canonical_json(policy.settings)
        self._connection.execute(
            """
            INSERT INTO processing_policy_snapshots(
                policy_snapshot_id,
                policy_version,
                settings_json,
                config_hash,
                sampling_profile_hash,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(policy_snapshot_id) DO NOTHING
            """,
            (
                policy.policy_snapshot_id,
                policy.policy_version,
                settings_json,
                policy.config_hash,
                policy.sampling_profile_hash,
                created_at,
            ),
        )
        existing = self._connection.execute(
            """
            SELECT policy_version, settings_json, config_hash, sampling_profile_hash
            FROM processing_policy_snapshots
            WHERE policy_snapshot_id = ?
            """,
            (policy.policy_snapshot_id,),
        ).fetchone()
        expected = (
            policy.policy_version,
            settings_json,
            policy.config_hash,
            policy.sampling_profile_hash,
        )
        if existing != expected:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "policy_snapshot_id cannot be reused for different policy content",
                details={
                    "policy_snapshot_id": policy.policy_snapshot_id,
                    "mismatched_fields": ("processing_policy_snapshot",),
                },
            )

    def _find_source_revision(
        self,
        *,
        tenant_id: str,
        organization_id: str,
        video_id: str,
        source_checksum: str,
    ) -> _StoredRevision | None:
        row = self._connection.execute(
            _REVISION_SELECT
            + """
            WHERE revisions.tenant_id = ?
              AND revisions.organization_id = ?
              AND revisions.video_id = ?
              AND revisions.source_checksum = ?
            """,
            (tenant_id, organization_id, video_id, source_checksum),
        ).fetchone()
        return None if row is None else self._decode_revision(row)

    def _find_scoped_revision(
        self,
        *,
        tenant_id: str,
        organization_id: str,
        video_id: str,
        revision_id: str,
    ) -> _StoredRevision | None:
        row = self._connection.execute(
            _REVISION_SELECT
            + """
            WHERE revisions.tenant_id = ?
              AND revisions.organization_id = ?
              AND revisions.video_id = ?
              AND revisions.revision_id = ?
            """,
            (tenant_id, organization_id, video_id, revision_id),
        ).fetchone()
        return None if row is None else self._decode_revision(row)

    def _require_revision(self, revision_id: str) -> _StoredRevision:
        row = self._connection.execute(
            _REVISION_SELECT + " WHERE revisions.revision_id = ?",
            (revision_id,),
        ).fetchone()
        if row is None:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "media revision does not exist",
                details={
                    "revision_id": revision_id,
                    "mismatched_fields": ("revision_id",),
                },
            )
        return self._decode_revision(row)

    def _decode_revision(self, row: tuple[object, ...]) -> _StoredRevision:
        policy_mismatches = []
        if row[18] != row[9]:
            policy_mismatches.append("policy_config_hash")
        if row[19] != row[10]:
            policy_mismatches.append("sampling_profile_hash")
        if policy_mismatches:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "stored media revision does not match its policy snapshot",
                details={"mismatched_fields": tuple(policy_mismatches)},
            )
        try:
            provenance_value = json.loads(str(row[16]))
        except json.JSONDecodeError as exc:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "stored media revision provenance is invalid",
                details={"mismatched_fields": ("provenance",)},
            ) from exc
        if not isinstance(provenance_value, list):
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "stored media revision provenance is invalid",
                details={"mismatched_fields": ("provenance",)},
            )
        revision = OriginalVideoRevision(
            revision_id=str(row[0]),
            video_id=str(row[3]),
            source_checksum=str(row[4]),
            media_fingerprint=str(row[6]),
            timeline_version=str(row[7]),
            provenance=tuple(provenance_value),
        )
        record = MediaRevisionRecord(
            revision=revision,
            policy_snapshot_id=str(row[8]),
            policy_config_hash=str(row[9]),
            sampling_profile_hash=str(row[10]),
            storage_key=str(row[11]),
            duration_ms=int(row[12]),
            source_timebase=str(row[13]),
            created_at=datetime.fromisoformat(str(row[17])),
        )
        return _StoredRevision(
            record=record,
            tenant_id=str(row[1]),
            organization_id=str(row[2]),
            storage_checksum=str(row[5]),
            status=MediaRevisionStatus(str(row[14])),
            stale_reason_code=None if row[15] is None else str(row[15]),
        )

    # ------------------------------------------------------------------
    # Derived physical-segment and artifact lifecycle persistence.
    # ------------------------------------------------------------------

    def get_physical_segment(self, key: object) -> PhysicalSegment | None:
        """Load a ready segment by its complete revision-aware cache key."""
        scope = getattr(key, "scope", None)
        requested_range = getattr(key, "requested_range", None)
        policy_hash = getattr(key, "policy_config_hash", None)
        mapping_version = getattr(key, "timestamp_mapping_version", None)
        if not isinstance(scope, ScopeContext) or requested_range is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "physical segment lookup requires a revision-aware key",
            )
        cursor = self._connection.execute(
            """
            SELECT
                segments.*, policies.config_hash,
                artifacts.artifact_kind, artifacts.source_refs_json,
                artifacts.provenance_json AS artifact_provenance_json,
                artifacts.content_digest AS artifact_content_digest,
                artifacts.size_bytes, artifacts.media_type,
                artifacts.created_at AS artifact_created_at
            FROM physical_segments AS segments
            JOIN processing_policy_snapshots AS policies
              ON policies.policy_snapshot_id = segments.policy_snapshot_id
            LEFT JOIN physical_artifacts AS artifacts
              ON artifacts.artifact_id = segments.artifact_id
            WHERE segments.tenant_id = ?
              AND segments.organization_id = ?
              AND segments.video_id = ?
              AND segments.original_video_revision_id = ?
              AND segments.source_checksum = ?
              AND segments.timeline_version = ?
              AND policies.config_hash = ?
              AND segments.plan_version = ?
              AND segments.requested_start_ms = ?
              AND segments.requested_end_ms = ?
              AND segments.timestamp_mapping_version = ?
            ORDER BY segments.created_at DESC
            LIMIT 1
            """,
            (
                scope.tenant_id,
                scope.organization_id,
                scope.video_id,
                scope.revision_id,
                scope.source_checksum,
                scope.timeline_version,
                policy_hash,
                getattr(key, "plan_version", None),
                requested_range.start_ms,
                requested_range.end_ms,
                mapping_version,
            ),
        )
        row = _named_row(cursor, cursor.fetchone())
        if row is not None and row["cache_status"] == "ready" and row["artifact_id"] is not None:
            return self._physical_segment_from_row(row, scope)
        if row is not None:
            return None

        conflict_cursor = self._connection.execute(
            """
            SELECT segments.timestamp_mapping_version, policies.config_hash
            FROM physical_segments AS segments
            JOIN processing_policy_snapshots AS policies
              ON policies.policy_snapshot_id = segments.policy_snapshot_id
            WHERE segments.tenant_id = ?
              AND segments.organization_id = ?
              AND segments.video_id = ?
              AND segments.original_video_revision_id = ?
              AND segments.source_checksum = ?
              AND segments.timeline_version = ?
              AND segments.plan_version = ?
              AND segments.requested_start_ms = ?
              AND segments.requested_end_ms = ?
              AND segments.cache_status = 'ready'
            ORDER BY segments.created_at DESC
            """,
            (
                scope.tenant_id,
                scope.organization_id,
                scope.video_id,
                scope.revision_id,
                scope.source_checksum,
                scope.timeline_version,
                getattr(key, "plan_version", None),
                requested_range.start_ms,
                requested_range.end_ms,
            ),
        )
        conflicting_rows = tuple(
            _named_row(conflict_cursor, candidate)
            for candidate in conflict_cursor.fetchall()
        )
        for candidate in conflicting_rows:
            if str(candidate["config_hash"]) != str(policy_hash):
                raise ContractError(
                    ErrorCode.REVISION_MISMATCH,
                    "physical segment policy identity does not match cache key",
                    details={
                        "expected_policy_config_hash": policy_hash,
                        "actual_policy_config_hash": candidate["config_hash"],
                    },
                )
            if str(candidate["timestamp_mapping_version"]) != str(mapping_version):
                raise ContractError(
                    ErrorCode.MAPPING_INVALID,
                    "physical segment mapping identity does not match cache key",
                    details={
                        "expected_mapping_version": mapping_version,
                        "actual_mapping_version": candidate["timestamp_mapping_version"],
                    },
                )
        return None

    def save_physical_segment(
        self,
        key: object,
        segment: PhysicalSegment,
    ) -> PhysicalSegment:
        """Persist an immutable artifact reference and mutable cache metadata."""
        scope = getattr(key, "scope", None)
        if not isinstance(scope, ScopeContext) or not isinstance(segment, PhysicalSegment):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "physical segment persistence requires a typed key and segment",
            )
        if (
            segment.artifact.scope != scope
            or segment.requested_range != getattr(key, "requested_range", None)
            or segment.policy_config_hash != getattr(key, "policy_config_hash", None)
            or segment.timestamp_mapping_version
            != getattr(key, "timestamp_mapping_version", None)
        ):
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment does not match its cache identity",
            )
        created_at = segment.artifact.created_at.isoformat()
        policy_snapshot_id = self._policy_snapshot_id_for_hash(
            getattr(key, "policy_config_hash", None)
        )
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO physical_artifacts(
                    artifact_id, artifact_kind, tenant_id, organization_id, video_id,
                    original_video_revision_id, source_checksum, timeline_version,
                    storage_key, content_digest, size_bytes, media_type,
                    source_refs_json, provenance_json, ref_count, retention_until,
                    cleanup_status, created_at, status_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id) DO NOTHING
                """,
                (
                    segment.artifact.artifact_id,
                    segment.artifact.kind.value,
                    scope.tenant_id,
                    scope.organization_id,
                    scope.video_id,
                    scope.revision_id,
                    scope.source_checksum,
                    scope.timeline_version,
                    segment.artifact.storage_key,
                    segment.artifact.content_digest,
                    segment.artifact.size_bytes,
                    segment.artifact.media_type,
                    canonical_json(segment.artifact.source_refs),
                    canonical_json(
                        {
                            "artifact": segment.artifact.provenance,
                            "scope": scope.provenance,
                        }
                    ),
                    segment.ref_count,
                    segment.expires_at.isoformat() if segment.expires_at else None,
                    "ready",
                    created_at,
                    created_at,
                ),
            )
            artifact_row = self._connection.execute(
                "SELECT storage_key, content_digest, source_checksum, timeline_version "
                "FROM physical_artifacts WHERE artifact_id = ?",
                (segment.artifact.artifact_id,),
            ).fetchone()
            if artifact_row is None or tuple(artifact_row) != (
                segment.artifact.storage_key,
                segment.artifact.content_digest,
                scope.source_checksum,
                scope.timeline_version,
            ):
                raise ContractError(
                    ErrorCode.REVISION_MISMATCH,
                    "artifact identity conflicts with immutable metadata",
                    details={"artifact_id": segment.artifact.artifact_id},
                )

            existing = self._connection.execute(
                """
                SELECT physical_segment_id
                FROM physical_segments
                WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
                  AND original_video_revision_id = ?
                  AND policy_snapshot_id = ? AND plan_version = ?
                  AND source_checksum = ? AND timeline_version = ?
                  AND requested_start_ms = ? AND requested_end_ms = ?
                  AND timestamp_mapping_version = ?
                """,
                (
                    scope.tenant_id,
                    scope.organization_id,
                    scope.video_id,
                    scope.revision_id,
                    policy_snapshot_id,
                    getattr(key, "plan_version", None),
                    scope.source_checksum,
                    scope.timeline_version,
                    segment.requested_range.start_ms,
                    segment.requested_range.end_ms,
                    segment.timestamp_mapping_version,
                ),
            ).fetchone()
            values = (
                segment.artifact.artifact_id,
                segment.actual_range.start_ms,
                segment.actual_range.end_ms,
                _fraction_storage(segment.timeline_origin_ms),
                segment.source_timebase,
                segment.timestamp_mapping_version,
                segment.content_hash,
                segment.ref_count,
                segment.expires_at.isoformat() if segment.expires_at else None,
                segment.cache_status,
                canonical_json(segment.provenance),
                created_at,
            )
            if existing is None:
                self._connection.execute(
                    """
                    INSERT INTO physical_segments(
                        physical_segment_id, artifact_id, tenant_id, organization_id,
                        video_id, original_video_revision_id, policy_snapshot_id,
                        plan_version, source_checksum, timeline_version, storage_key,
                        requested_start_ms, requested_end_ms, actual_first_pts_ms,
                        actual_last_pts_ms, timeline_origin_ms, source_timebase,
                        timestamp_mapping_version, content_hash, ref_count, expires_at,
                        cache_status, provenance_json, created_at, status_updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment.physical_segment_id,
                        *values[:1],
                        scope.tenant_id,
                        scope.organization_id,
                        scope.video_id,
                        scope.revision_id,
                        policy_snapshot_id,
                        getattr(key, "plan_version", None),
                        scope.source_checksum,
                        scope.timeline_version,
                        segment.artifact.storage_key,
                        segment.requested_range.start_ms,
                        segment.requested_range.end_ms,
                        *values[1:],
                        created_at,
                    ),
                )
            else:
                self._connection.execute(
                    """
                    UPDATE physical_segments
                    SET artifact_id = ?, actual_first_pts_ms = ?, actual_last_pts_ms = ?,
                        timeline_origin_ms = ?, source_timebase = ?,
                        timestamp_mapping_version = ?, content_hash = ?, ref_count = ?,
                        expires_at = ?, cache_status = ?, provenance_json = ?,
                        storage_key = ?, status_updated_at = ?
                    WHERE physical_segment_id = ?
                    """,
                    (
                        values[0], values[1], values[2], values[3], values[4],
                        values[5], values[6], values[7], values[8], values[9],
                        values[10], segment.artifact.storage_key, created_at,
                        existing[0],
                    ),
                )
        return segment

    def record_failed_physical_segment(
        self,
        key: object,
        *,
        reason_code: str,
        marked_at: datetime,
    ) -> None:
        scope = getattr(key, "scope", None)
        if not isinstance(scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "failed segment records require a revision-aware key",
            )
        policy_snapshot_id = self._policy_snapshot_id_for_hash(
            getattr(key, "policy_config_hash", None)
        )
        _require_repository_text("reason_code", reason_code)
        timestamp = marked_at.isoformat()
        with self._write_transaction():
            existing = self._connection.execute(
                """
                SELECT physical_segment_id FROM physical_segments
                WHERE tenant_id = ? AND organization_id = ? AND video_id = ?
                  AND original_video_revision_id = ? AND policy_snapshot_id = ?
                  AND plan_version = ? AND source_checksum = ? AND timeline_version = ?
                  AND requested_start_ms = ? AND requested_end_ms = ?
                  AND timestamp_mapping_version = ?
                """,
                (
                    scope.tenant_id, scope.organization_id, scope.video_id,
                    scope.revision_id, policy_snapshot_id, getattr(key, "plan_version", None),
                    scope.source_checksum, scope.timeline_version,
                    getattr(key, "requested_range").start_ms,
                    getattr(key, "requested_range").end_ms,
                    getattr(key, "timestamp_mapping_version", None),
                ),
            ).fetchone()
            provenance = canonical_json((f"failure:{reason_code}",))
            if existing is None:
                self._connection.execute(
                    """
                    INSERT INTO physical_segments(
                        physical_segment_id, artifact_id, tenant_id, organization_id,
                        video_id, original_video_revision_id, policy_snapshot_id,
                        plan_version, source_checksum, timeline_version, storage_key,
                        requested_start_ms, requested_end_ms, source_timebase,
                        timestamp_mapping_version, cache_status, provenance_json,
                        created_at, status_updated_at
                    ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        getattr(key, "physical_segment_id"),
                        scope.tenant_id, scope.organization_id, scope.video_id,
                        scope.revision_id, policy_snapshot_id, getattr(key, "plan_version", None),
                        scope.source_checksum, scope.timeline_version,
                        getattr(key, "storage_key"),
                        getattr(key, "requested_range").start_ms,
                        getattr(key, "requested_range").end_ms,
                        getattr(key, "source_timebase"),
                        getattr(key, "timestamp_mapping_version"),
                        "failed_retryable", provenance, timestamp, timestamp,
                    ),
                )
            else:
                self._connection.execute(
                    "UPDATE physical_segments SET cache_status = ?, provenance_json = ?, "
                    "status_updated_at = ? WHERE physical_segment_id = ?",
                    ("failed_retryable", provenance, timestamp, existing[0]),
                )

    def acquire_artifact_lease(self, lease: ArtifactLease) -> ArtifactLease:
        if not isinstance(lease, ArtifactLease):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease persistence requires ArtifactLease",
            )
        with self._write_transaction():
            artifact = self._connection.execute(
                "SELECT tenant_id, organization_id, video_id FROM physical_artifacts "
                "WHERE artifact_id = ?",
                (lease.artifact_id,),
            ).fetchone()
            if artifact is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "cannot lease an unknown artifact",
                    details={"artifact_id": lease.artifact_id},
                )
            existing = self._connection.execute(
                "SELECT * FROM artifact_leases WHERE lease_id = ?",
                (lease.lease_id,),
            ).fetchone()
            if existing is not None:
                return self._lease_from_row(existing)
            self._connection.execute(
                """
                INSERT INTO artifact_leases(
                    lease_id, tenant_id, organization_id, video_id, artifact_id,
                    owner_id, acquired_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lease.lease_id, artifact[0], artifact[1], artifact[2],
                    lease.artifact_id, lease.owner_id, lease.acquired_at.isoformat(),
                    lease.expires_at.isoformat(),
                ),
            )
            self._connection.execute(
                "UPDATE physical_artifacts SET ref_count = ref_count + 1 WHERE artifact_id = ?",
                (lease.artifact_id,),
            )
            return lease

    def release_artifact_lease(
        self,
        lease: ArtifactLease,
        *,
        released_at: datetime,
    ) -> ArtifactLease:
        if not isinstance(lease, ArtifactLease) or released_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease release requires a typed lease and timestamp",
            )
        with self._write_transaction():
            row = self._connection.execute(
                "SELECT * FROM artifact_leases WHERE lease_id = ?",
                (lease.lease_id,),
            ).fetchone()
            if row is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "artifact lease does not exist",
                    details={"lease_id": lease.lease_id},
                )
            current = self._lease_from_row(row)
            if current.released_at is not None:
                return current
            self._connection.execute(
                "UPDATE artifact_leases SET released_at = ? WHERE lease_id = ? AND released_at IS NULL",
                (released_at.isoformat(), lease.lease_id),
            )
            self._connection.execute(
                "UPDATE physical_artifacts SET ref_count = MAX(ref_count - 1, 0) WHERE artifact_id = ?",
                (lease.artifact_id,),
            )
            return replace(current, released_at=released_at)

    def add_active_artifact_reference(
        self,
        artifact_id: str,
        *,
        reference_type: str,
        owner_id: str,
        created_at: datetime,
    ) -> str:
        return self.add_active_artifact_references(
            (artifact_id,), reference_type=reference_type, owner_id=owner_id, created_at=created_at,
        )[0]

    def add_active_artifact_references(
        self,
        artifact_ids: Iterable[str],
        *,
        reference_type: str,
        owner_id: str,
        created_at: datetime,
    ) -> tuple[str, ...]:
        """Atomically protect a manifest using one owned write transaction."""
        if isinstance(artifact_ids, (str, bytes)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "artifact ids must be an iterable of ids")
        try:
            ids = tuple(artifact_ids)
        except TypeError as exc:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "artifact ids must be an iterable of ids") from exc
        for artifact_id in ids:
            _require_repository_text("artifact_id", artifact_id)
        _require_repository_text("reference_type", reference_type)
        _require_repository_text("owner_id", owner_id)
        if created_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "reference time must be timezone-aware")
        if not ids:
            return ()
        with self._write_transaction():
            return tuple(self._add_active_artifact_reference(
                artifact_id, reference_type=reference_type, owner_id=owner_id, created_at=created_at,
            ) for artifact_id in ids)

    def _add_active_artifact_reference(
        self,
        artifact_id: str,
        *,
        reference_type: str,
        owner_id: str,
        created_at: datetime,
    ) -> str:
        """Insert a validated reference inside the caller-owned transaction."""
        reference_id = "artifact-ref-" + sha256_digest(
            {"artifact_id": artifact_id, "reference_type": reference_type, "owner_id": owner_id}
        ).split(":", 1)[1][:24]
        artifact = self._connection.execute(
            "SELECT tenant_id, organization_id, video_id FROM physical_artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        if artifact is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cannot reference an unknown artifact")
        existing = self._connection.execute(
            "SELECT released_at FROM active_artifact_references WHERE reference_id = ?",
            (reference_id,),
        ).fetchone()
        if existing is not None:
            return reference_id
        self._connection.execute(
            """
            INSERT INTO active_artifact_references(
                reference_id, tenant_id, organization_id, video_id,
                artifact_id, reference_type, owner_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reference_id, artifact[0], artifact[1], artifact[2], artifact_id,
                reference_type, owner_id, created_at.isoformat(),
            ),
        )
        self._connection.execute(
            "UPDATE physical_artifacts SET ref_count = ref_count + 1 WHERE artifact_id = ?",
            (artifact_id,),
        )
        return reference_id

    def release_active_artifact_reference(
        self,
        reference_id: str,
        *,
        released_at: datetime,
    ) -> None:
        _require_repository_text("reference_id", reference_id)
        if released_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "reference time must be timezone-aware")
        with self._write_transaction():
            row = self._connection.execute(
                "SELECT artifact_id, released_at FROM active_artifact_references WHERE reference_id = ?",
                (reference_id,),
            ).fetchone()
            if row is None:
                raise ContractError(ErrorCode.CONTRACT_INVALID, "artifact reference does not exist")
            if row[1] is not None:
                return
            self._connection.execute(
                "UPDATE active_artifact_references SET released_at = ? WHERE reference_id = ?",
                (released_at.isoformat(), reference_id),
            )
            self._connection.execute(
                "UPDATE physical_artifacts SET ref_count = MAX(ref_count - 1, 0) WHERE artifact_id = ?",
                (row[0],),
            )

    def list_expired_artifact_retention(
        self,
        observed_at: datetime,
    ) -> tuple[tuple[ArtifactRef, ArtifactRetentionSnapshot], ...]:
        if observed_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "retention time must be timezone-aware")
        retention_cursor = self._connection.execute(
            """
            SELECT artifacts.*
            FROM physical_artifacts AS artifacts
            WHERE artifacts.cleanup_status != 'deleted'
              AND (
                    (artifacts.retention_until IS NOT NULL AND artifacts.retention_until <= ?)
                    OR EXISTS (
                        SELECT 1 FROM physical_segments AS segments
                        WHERE segments.artifact_id = artifacts.artifact_id
                          AND segments.expires_at IS NOT NULL
                          AND segments.expires_at <= ?
                    )
              )
            ORDER BY artifacts.created_at, artifacts.artifact_id
            """,
            (observed_at.isoformat(), observed_at.isoformat()),
        )
        rows = tuple(
            _named_row(retention_cursor, row)
            for row in retention_cursor.fetchall()
        )
        results: list[tuple[ArtifactRef, ArtifactRetentionSnapshot]] = []
        for row in rows:
            scope = ScopeContext(
                tenant_id=row["tenant_id"],
                organization_id=row["organization_id"],
                video_id=row["video_id"],
                source_checksum=row["source_checksum"],
                revision_id=row["original_video_revision_id"],
                timeline_version=row["timeline_version"],
                provenance=("repository:artifact",),
            )
            artifact = self._artifact_from_row(row, scope)
            scope = artifact.scope
            lease_rows = self._connection.execute(
                "SELECT lease_id, expires_at FROM artifact_leases "
                "WHERE artifact_id = ? AND released_at IS NULL ORDER BY lease_id",
                (artifact.artifact_id,),
            ).fetchall()
            leases = tuple(
                item[0]
                for item in lease_rows
                if datetime.fromisoformat(str(item[1])) > observed_at
            )
            references = self._connection.execute(
                "SELECT reference_id, reference_type FROM active_artifact_references "
                "WHERE artifact_id = ? AND released_at IS NULL ORDER BY reference_id",
                (artifact.artifact_id,),
            ).fetchall()
            answer_refs = tuple(
                item[0] for item in references
                if "answer" in str(item[1]).lower() or "trace" in str(item[1]).lower()
            )
            audit_refs = tuple(
                item[0] for item in references
                if "audit" in str(item[1]).lower() or "freeze" in str(item[1]).lower()
            )
            active_reference_count = len(references)
            active_lease_count = len(leases)
            base_ref_count = max(
                0,
                int(row["ref_count"])
                - len(lease_rows)
                - active_reference_count,
            )
            retention_until = (
                None
                if row["retention_until"] is None
                else datetime.fromisoformat(str(row["retention_until"]))
            )
            snapshot = ArtifactRetentionSnapshot(
                artifact_id=artifact.artifact_id,
                scope=scope,
                ref_count=base_ref_count + active_lease_count + active_reference_count,
                active_lease_ids=leases,
                answer_reference_ids=answer_refs,
                audit_freeze_ids=audit_refs,
                retention_until=retention_until,
                observed_at=observed_at,
                provenance=("repository:retention",),
            )
            results.append((artifact, snapshot))
        return tuple(results)

    def mark_artifact_cleanup_failed(self, artifact_id: str, *, marked_at: datetime) -> None:
        self._set_artifact_cleanup_status(artifact_id, "cleanup_failed", marked_at)

    def mark_artifact_deleted(self, artifact_id: str, *, marked_at: datetime) -> None:
        self._set_artifact_cleanup_status(artifact_id, "deleted", marked_at)

    def _set_artifact_cleanup_status(
        self,
        artifact_id: str,
        status: str,
        marked_at: datetime,
    ) -> None:
        _require_repository_text("artifact_id", artifact_id)
        with self._write_transaction():
            self._connection.execute(
                "UPDATE physical_artifacts SET cleanup_status = ?, status_updated_at = ? WHERE artifact_id = ?",
                (status, marked_at.isoformat(), artifact_id),
            )

    def _policy_snapshot_id_for_hash(self, config_hash: object) -> str:
        _require_repository_text("policy_config_hash", config_hash)
        row = self._connection.execute(
            "SELECT policy_snapshot_id FROM processing_policy_snapshots WHERE config_hash = ? "
            "ORDER BY created_at, policy_snapshot_id LIMIT 1",
            (config_hash,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment policy snapshot is not registered",
                details={"policy_config_hash": config_hash},
            )
        return str(row[0])

    def _physical_segment_from_row(
        self,
        row: sqlite3.Row,
        scope: ScopeContext,
    ) -> PhysicalSegment:
        artifact = self._artifact_from_row(row, scope)
        actual_start = row["actual_first_pts_ms"]
        actual_end = row["actual_last_pts_ms"]
        if actual_start is None or actual_end is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ready physical segments require actual coverage",
            )
        return PhysicalSegment(
            physical_segment_id=str(row["physical_segment_id"]),
            artifact=artifact,
            requested_range=GlobalTimeSpan(
                int(row["requested_start_ms"]), int(row["requested_end_ms"])
            ),
            actual_range=GlobalTimeSpan(int(actual_start), int(actual_end)),
            timeline_origin_ms=_fraction_from_storage(row["timeline_origin_ms"]),
            source_timebase=str(row["source_timebase"]),
            timestamp_mapping_version=str(row["timestamp_mapping_version"]),
            policy_config_hash=str(row["config_hash"]),
            content_hash=str(row["content_hash"]),
            provenance=tuple(json.loads(str(row["provenance_json"]))),
            ref_count=int(row["ref_count"]),
            expires_at=(
                None if row["expires_at"] is None
                else datetime.fromisoformat(str(row["expires_at"]))
            ),
            cache_status=str(row["cache_status"]),
        )

    def _artifact_from_row(
        self,
        row: sqlite3.Row,
        scope: ScopeContext,
    ) -> ArtifactRef:
        source_refs_key = "source_refs_json" if "source_refs_json" in row.keys() else None
        provenance_key = (
            "artifact_provenance_json"
            if "artifact_provenance_json" in row.keys()
            else "provenance_json"
        )
        source_refs = (
            tuple(json.loads(str(row[source_refs_key])))
            if source_refs_key is not None and row[source_refs_key] is not None
            else (scope.revision_id, scope.source_checksum)
        )
        raw_provenance = json.loads(str(row[provenance_key]))
        if isinstance(raw_provenance, dict):
            provenance = tuple(raw_provenance.get("artifact", ()))
            scope_provenance = tuple(raw_provenance.get("scope", ()))
            if scope_provenance:
                scope = replace(scope, provenance=scope_provenance)
        else:
            provenance = tuple(raw_provenance)
        return ArtifactRef(
            artifact_id=str(row["artifact_id"]),
            kind=ArtifactKind(str(row["artifact_kind"])),
            scope=scope,
            storage_key=str(row["storage_key"]),
            content_digest=str(
                row["artifact_content_digest"]
                if "artifact_content_digest" in row.keys()
                else row["content_digest"]
            ),
            size_bytes=int(row["size_bytes"]),
            media_type=str(row["media_type"]),
            source_refs=source_refs,
            provenance=provenance,
            created_at=datetime.fromisoformat(
                str(
                    row["artifact_created_at"]
                    if "artifact_created_at" in row.keys()
                    else row["created_at"]
                )
            ),
        )

    @staticmethod
    def _lease_from_row(row: sqlite3.Row) -> ArtifactLease:
        return ArtifactLease(
            lease_id=str(_row_value(row, "lease_id", 0)),
            artifact_id=str(_row_value(row, "artifact_id", 4)),
            owner_id=str(_row_value(row, "owner_id", 5)),
            acquired_at=datetime.fromisoformat(str(_row_value(row, "acquired_at", 6))),
            expires_at=datetime.fromisoformat(str(_row_value(row, "expires_at", 7))),
            released_at=(
                None
                if _row_value(row, "released_at", 8) is None
                else datetime.fromisoformat(str(_row_value(row, "released_at", 8)))
            ),
        )

    def _revalidate_storage(self, stored: _StoredRevision) -> None:
        actual_checksum = self.read_storage_checksum(stored.record.storage_key)
        expected_checksums = {
            stored.storage_checksum,
            stored.record.revision.source_checksum,
        }
        if expected_checksums != {actual_checksum}:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "stored media bytes do not match the immutable revision",
                details={
                    "revision_id": stored.record.revision.revision_id,
                    "mismatched_fields": ("storage_checksum",),
                    "expected_storage_checksum": stored.storage_checksum,
                    "expected_source_checksum": stored.record.revision.source_checksum,
                    "actual_storage_checksum": actual_checksum,
                },
            )

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        if self._connection.in_transaction:
            raise sqlite3.OperationalError(
                "media repository writes require an owned transaction boundary"
            )
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.rollback()
            raise
        else:
            self._connection.commit()


__all__ = ["MediaRepository"]
