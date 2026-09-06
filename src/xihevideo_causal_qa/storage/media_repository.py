from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterator

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.media.timeline import (
    MediaRevisionRecord,
    MediaRevisionStatus,
    TimelineContext,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    ScopeContext,
)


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
