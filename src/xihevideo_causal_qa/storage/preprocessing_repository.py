from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Sequence

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.frames.contracts import FrameSelectionBatch
from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    MotionPeakGroup,
    ProcessingShard,
    ScanManifest,
    ScanStatus,
    SegmentPlan,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def _range_payload(span: GlobalTimeSpan) -> dict[str, int]:
    return {"start_ms": span.start_ms, "end_ms": span.end_ms}


def _range_from_payload(payload: dict[str, object]) -> GlobalTimeSpan:
    return GlobalTimeSpan(int(payload["start_ms"]), int(payload["end_ms"]))


def _manifest_payload(manifest: ScanManifest) -> dict[str, object]:
    return {
        "scan_manifest_id": manifest.scan_manifest_id,
        "original_video_revision_id": manifest.original_video_revision_id,
        "source_checksum": manifest.source_checksum,
        "timeline_version": manifest.timeline_version,
        "scan_version": manifest.scan_version,
        "scan_resolution": manifest.scan_resolution,
        "scan_step_ms": manifest.scan_step_ms,
        "motion_peak_method": manifest.motion_peak_method.value,
        "algorithm_version": manifest.algorithm_version,
        "normalization_version": manifest.normalization_version,
        "motion_peak_percentile": manifest.motion_peak_percentile,
        "motion_peak_z_threshold": manifest.motion_peak_z_threshold,
        "motion_peak_min_distance_seconds": manifest.motion_peak_min_distance_seconds,
        "motion_peak_merge_window_seconds": manifest.motion_peak_merge_window_seconds,
        "motion_score_median": manifest.motion_score_median,
        "motion_score_mad": manifest.motion_score_mad,
        "motion_score_p95": manifest.motion_score_p95,
        "sample_count": manifest.sample_count,
        "motion_peak_groups": [
            {
                "peak_group_id": group.peak_group_id,
                "member_timestamps_ms": list(group.member_timestamps_ms),
                "span": _range_payload(group.span),
                "representative_timestamp_ms": group.representative_timestamp_ms,
                "scan_motion_score": group.scan_motion_score,
                "percentile": group.percentile,
                "robust_z_score": group.robust_z_score,
                "merge_reason": group.merge_reason,
                "suppress_reason": group.suppress_reason,
            }
            for group in manifest.motion_peak_groups
        ],
        "scene_ranges": [_range_payload(span) for span in manifest.scene_ranges],
        "silence_ranges": [_range_payload(span) for span in manifest.silence_ranges],
        "black_ranges": [_range_payload(span) for span in manifest.black_ranges],
        "coverage_ranges": [_range_payload(span) for span in manifest.coverage_ranges],
        "gap_ranges": [_range_payload(span) for span in manifest.gap_ranges],
        "status": manifest.status.value,
        "fallback_reason": manifest.fallback_reason,
        "degraded_reasons": list(manifest.degraded_reasons),
        "config_hash": manifest.config_hash,
        "provenance": list(manifest.provenance),
    }


def _manifest_from_payload(payload: dict[str, object]) -> ScanManifest:
    return ScanManifest(
        scan_manifest_id=str(payload["scan_manifest_id"]),
        original_video_revision_id=str(payload["original_video_revision_id"]),
        source_checksum=str(payload["source_checksum"]),
        timeline_version=str(payload["timeline_version"]),
        scan_version=str(payload["scan_version"]),
        scan_resolution=str(payload["scan_resolution"]),
        scan_step_ms=int(payload["scan_step_ms"]),
        motion_peak_method=str(payload["motion_peak_method"]),
        algorithm_version=str(payload["algorithm_version"]),
        normalization_version=str(payload["normalization_version"]),
        motion_peak_percentile=float(payload["motion_peak_percentile"]),
        motion_peak_z_threshold=float(payload["motion_peak_z_threshold"]),
        motion_peak_min_distance_seconds=float(
            payload["motion_peak_min_distance_seconds"]
        ),
        motion_peak_merge_window_seconds=float(
            payload["motion_peak_merge_window_seconds"]
        ),
        motion_score_median=float(payload["motion_score_median"]),
        motion_score_mad=float(payload["motion_score_mad"]),
        motion_score_p95=float(payload["motion_score_p95"]),
        sample_count=int(payload["sample_count"]),
        motion_peak_groups=tuple(
            MotionPeakGroup(
                peak_group_id=str(group["peak_group_id"]),
                member_timestamps_ms=tuple(int(value) for value in group["member_timestamps_ms"]),
                span=_range_from_payload(group["span"]),
                representative_timestamp_ms=int(group["representative_timestamp_ms"]),
                scan_motion_score=float(group["scan_motion_score"]),
                percentile=float(group["percentile"]),
                robust_z_score=(
                    None
                    if group["robust_z_score"] is None
                    else float(group["robust_z_score"])
                ),
                merge_reason=str(group["merge_reason"]),
                suppress_reason=(
                    None
                    if group["suppress_reason"] is None
                    else str(group["suppress_reason"])
                ),
            )
            for group in payload["motion_peak_groups"]
        ),
        scene_ranges=tuple(_range_from_payload(item) for item in payload["scene_ranges"]),
        silence_ranges=tuple(
            _range_from_payload(item) for item in payload["silence_ranges"]
        ),
        black_ranges=tuple(_range_from_payload(item) for item in payload["black_ranges"]),
        coverage_ranges=tuple(
            _range_from_payload(item) for item in payload["coverage_ranges"]
        ),
        gap_ranges=tuple(_range_from_payload(item) for item in payload["gap_ranges"]),
        status=ScanStatus(str(payload["status"])),
        fallback_reason=(
            None if payload["fallback_reason"] is None else str(payload["fallback_reason"])
        ),
        degraded_reasons=tuple(str(item) for item in payload["degraded_reasons"]),
        config_hash=str(payload["config_hash"]),
        provenance=tuple(str(item) for item in payload["provenance"]),
    )


class PreprocessingRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def load_scan_manifest(
        self,
        revision_id: str,
        scan_version: str,
        config_hash: str,
    ) -> ScanManifest | None:
        row = self._connection.execute(
            "SELECT payload_json FROM preprocessing_scan_manifests "
            "WHERE original_video_revision_id = ? AND scan_version = ? "
            "AND config_hash = ?",
            (revision_id, scan_version, config_hash),
        ).fetchone()
        if row is None:
            return None
        return _manifest_from_payload(json.loads(str(row[0])))

    def save_scan_manifest(self, manifest: ScanManifest) -> ScanManifest:
        if not isinstance(manifest, ScanManifest):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed scan manifest",
            )
        existing = self.load_scan_manifest(
            manifest.original_video_revision_id,
            manifest.scan_version,
            manifest.config_hash,
        )
        if existing is not None:
            if existing.digest() != manifest.digest():
                raise ContractError(
                    ErrorCode.MANIFEST_INVALID,
                    "scan idempotency key already refers to different immutable data",
                    details={"reason_code": "scan_idempotency_conflict"},
                )
            return existing
        payload_json = canonical_json(_manifest_payload(manifest))
        now = datetime.now(timezone.utc).isoformat()
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            self._connection.execute(
                """
                INSERT INTO preprocessing_scan_manifests(
                    scan_manifest_id, original_video_revision_id, source_checksum,
                    timeline_version, scan_version, config_hash, status,
                    manifest_digest, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.scan_manifest_id,
                    manifest.original_video_revision_id,
                    manifest.source_checksum,
                    manifest.timeline_version,
                    manifest.scan_version,
                    manifest.config_hash,
                    manifest.status.value,
                    manifest.digest(),
                    payload_json,
                    now,
                ),
            )
            for group in manifest.motion_peak_groups:
                self._connection.execute(
                    """
                    INSERT INTO preprocessing_motion_peak_groups(
                        peak_group_id, scan_manifest_id, representative_timestamp_ms,
                        scan_motion_score, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        group.peak_group_id,
                        manifest.scan_manifest_id,
                        group.representative_timestamp_ms,
                        group.scan_motion_score,
                        canonical_json(group),
                    ),
                )
        except BaseException:
            self._connection.rollback()
            raise
        else:
            self._connection.commit()
        return manifest

    def save_segment_plan(self, plan: SegmentPlan) -> SegmentPlan:
        if not isinstance(plan, SegmentPlan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed segment plan",
            )
        payload = canonical_json(plan)
        digest = plan.digest()
        existing = self._connection.execute(
            "SELECT plan_digest, payload_json FROM preprocessing_segment_plans "
            "WHERE segment_plan_id = ?",
            (plan.segment_plan_id,),
        ).fetchone()
        if existing is not None:
            if tuple(existing) != (digest, payload):
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "segment plan identity already refers to different content",
                    details={"reason_code": "segment_plan_idempotency_conflict"},
                )
            return plan
        now = datetime.now(timezone.utc).isoformat()
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO preprocessing_segment_plans(
                    segment_plan_id, original_video_revision_id, scan_manifest_id,
                    plan_version, plan_digest, status, reason_codes_json,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan.segment_plan_id,
                    plan.revision_id,
                    plan.scan_manifest_id,
                    plan.plan_version,
                    digest,
                    plan.status,
                    canonical_json(plan.reason_codes),
                    payload,
                    now,
                ),
            )
            for segment in plan.segments:
                self._connection.execute(
                    """
                    INSERT INTO preprocessing_segments(
                        segment_id, segment_plan_id, ordinal, start_ms, end_ms,
                        payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment.segment_id,
                        plan.segment_plan_id,
                        segment.ordinal,
                        segment.span.start_ms,
                        segment.span.end_ms,
                        canonical_json(segment),
                    ),
                )
        return plan

    def save_processing_shards(
        self,
        segment_plan_id: str,
        shards: Sequence[ProcessingShard],
    ) -> tuple[ProcessingShard, ...]:
        resolved = tuple(shards)
        if any(not isinstance(item, ProcessingShard) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires typed processing shards",
            )
        with self._write_transaction():
            for shard in resolved:
                payload = canonical_json(shard)
                existing = self._connection.execute(
                    "SELECT segment_plan_id, payload_json FROM processing_shards "
                    "WHERE processing_shard_id = ?",
                    (shard.processing_shard_id,),
                ).fetchone()
                if existing is not None:
                    if tuple(existing) != (segment_plan_id, payload):
                        raise ContractError(
                            ErrorCode.CAS_CONFLICT,
                            "processing shard identity already refers to different content",
                            details={"reason_code": "processing_shard_idempotency_conflict"},
                        )
                    continue
                self._connection.execute(
                    """
                    INSERT INTO processing_shards(
                        processing_shard_id, segment_plan_id, segment_id, ordinal,
                        start_ms, end_ms, status, checkpoint_ref,
                        idempotency_key, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shard.processing_shard_id,
                        segment_plan_id,
                        shard.segment_id,
                        shard.ordinal,
                        shard.span.start_ms,
                        shard.span.end_ms,
                        shard.status.value,
                        shard.checkpoint_ref,
                        shard.idempotency_key,
                        payload,
                    ),
                )
        return resolved

    def save_analysis_windows(
        self,
        windows: Sequence[AnalysisWindow],
    ) -> tuple[AnalysisWindow, ...]:
        resolved = tuple(windows)
        if any(not isinstance(item, AnalysisWindow) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires typed analysis windows",
            )
        with self._write_transaction():
            for window in resolved:
                payload = canonical_json(window)
                existing = self._connection.execute(
                    "SELECT payload_json FROM analysis_windows "
                    "WHERE analysis_window_id = ?",
                    (window.analysis_window_id,),
                ).fetchone()
                if existing is not None:
                    if str(existing[0]) != payload:
                        raise ContractError(
                            ErrorCode.CAS_CONFLICT,
                            "analysis window identity already refers to different content",
                            details={"reason_code": "analysis_window_idempotency_conflict"},
                        )
                    continue
                self._connection.execute(
                    """
                    INSERT INTO analysis_windows(
                        analysis_window_id, processing_shard_id, start_ms, end_ms,
                        context_before_ms, context_after_ms, mapping_status,
                        payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        window.analysis_window_id,
                        window.shard_id,
                        window.span.start_ms,
                        window.span.end_ms,
                        window.context_before_ms,
                        window.context_after_ms,
                        window.mapping_status,
                        payload,
                    ),
                )
        return resolved

    def save_frame_selection_batch(
        self,
        batch: FrameSelectionBatch,
    ) -> FrameSelectionBatch:
        if not isinstance(batch, FrameSelectionBatch):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed frame selection batch",
            )
        payload = canonical_json(batch)
        existing = self._connection.execute(
            "SELECT payload_json FROM frame_selection_batches "
            "WHERE frame_selection_batch_id = ?",
            (batch.frame_selection_batch_id,),
        ).fetchone()
        if existing is not None:
            if str(existing[0]) != payload:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "frame batch identity already refers to different content",
                    details={"reason_code": "frame_batch_idempotency_conflict"},
                )
            return batch
        now = datetime.now(timezone.utc).isoformat()
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO frame_selection_batches(
                    frame_selection_batch_id, analysis_window_id,
                    requested_strategy_name, effective_strategy_name,
                    strategy_version, strategy_profile_hash, checkpoint_identity,
                    status, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch.frame_selection_batch_id,
                    batch.analysis_window_id,
                    batch.requested_strategy_name,
                    batch.effective_strategy_name,
                    batch.strategy_version,
                    batch.strategy_profile_hash,
                    batch.checkpoint_identity,
                    batch.status,
                    payload,
                    now,
                ),
            )
            for selection in batch.selections:
                self._connection.execute(
                    """
                    INSERT INTO frame_selections(
                        frame_id, frame_selection_batch_id, timestamp_ms, pts,
                        source, quality_state, score, frame_motion_score,
                        payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        selection.frame_id,
                        batch.frame_selection_batch_id,
                        selection.timestamp_ms,
                        selection.pts,
                        selection.source.value,
                        selection.quality_state,
                        selection.score,
                        selection.frame_motion_score,
                        canonical_json(selection),
                    ),
                )
        return batch

    def create_preprocessing_job(self, job: object) -> object:
        from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingJob

        if not isinstance(job, PreprocessingJob):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed job",
            )
        existing = self._connection.execute(
            "SELECT original_video_revision_id, policy_snapshot_id, policy_hash "
            "FROM preprocessing_jobs WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()
        if existing is not None:
            expected = (
                job.original_video_revision_id,
                job.policy_snapshot_id,
                job.policy_hash,
            )
            if tuple(existing) != expected:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "preprocessing job identity already refers to a different scope",
                    details={"reason_code": "preprocessing_job_idempotency_conflict"},
                )
            return self.load_preprocessing_job(job.job_id)
        self._connection.execute(
            """
            INSERT INTO preprocessing_jobs(
                job_id, original_video_revision_id, policy_snapshot_id,
                policy_hash, status, basic_ready, stage_status_json,
                gap_ranges_json, reason_codes_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job.job_id,
                job.original_video_revision_id,
                job.policy_snapshot_id,
                job.policy_hash,
                job.status,
                int(job.basic_ready),
                canonical_json(job.stage_status),
                canonical_json(tuple(_range_payload(item) for item in job.gap_ranges)),
                canonical_json(job.reason_codes),
                job.created_at.isoformat(),
                job.updated_at.isoformat(),
            ),
        )
        self._connection.commit()
        return job

    def update_preprocessing_job(self, job: object) -> object:
        from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingJob

        if not isinstance(job, PreprocessingJob):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed job",
            )
        existing = self.load_preprocessing_job(job.job_id)
        immutable = (
            "original_video_revision_id",
            "policy_snapshot_id",
            "policy_hash",
            "created_at",
        )
        if any(getattr(existing, name) != getattr(job, name) for name in immutable):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "preprocessing job immutable identity cannot change",
                details={"reason_code": "preprocessing_job_identity_changed"},
            )
        self._connection.execute(
            """
            UPDATE preprocessing_jobs
            SET status = ?, basic_ready = ?, stage_status_json = ?,
                gap_ranges_json = ?, reason_codes_json = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (
                job.status,
                int(job.basic_ready),
                canonical_json(job.stage_status),
                canonical_json(tuple(_range_payload(item) for item in job.gap_ranges)),
                canonical_json(job.reason_codes),
                job.updated_at.isoformat(),
                job.job_id,
            ),
        )
        self._connection.commit()
        return job

    def load_preprocessing_job(self, job_id: str) -> object:
        from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingJob

        row = self._connection.execute(
            """
            SELECT job_id, original_video_revision_id, policy_snapshot_id,
                   policy_hash, status, basic_ready, stage_status_json,
                   gap_ranges_json, reason_codes_json, created_at, updated_at
            FROM preprocessing_jobs WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing job does not exist",
                details={"job_id": job_id},
            )
        gaps = tuple(
            _range_from_payload(item) for item in json.loads(str(row[7]))
        )
        return PreprocessingJob(
            job_id=str(row[0]),
            original_video_revision_id=str(row[1]),
            policy_snapshot_id=str(row[2]),
            policy_hash=str(row[3]),
            status=str(row[4]),
            basic_ready=bool(row[5]),
            stage_status=json.loads(str(row[6])),
            gap_ranges=gaps,
            reason_codes=tuple(json.loads(str(row[8]))),
            created_at=datetime.fromisoformat(str(row[9])),
            updated_at=datetime.fromisoformat(str(row[10])),
        )

    def save_preprocessing_checkpoint(self, checkpoint: object) -> object:
        from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingCheckpoint

        if not isinstance(checkpoint, PreprocessingCheckpoint):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing repository requires a typed checkpoint",
            )
        existing = self._connection.execute(
            "SELECT checkpoint_digest FROM preprocessing_checkpoints "
            "WHERE checkpoint_id = ?",
            (checkpoint.checkpoint_id,),
        ).fetchone()
        if existing is not None:
            if str(existing[0]) != checkpoint.checkpoint_digest:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "checkpoint identity already refers to different content",
                    details={"reason_code": "checkpoint_idempotency_conflict"},
                )
            return self.load_preprocessing_checkpoint(checkpoint.checkpoint_id)
        self._connection.execute(
            """
            INSERT INTO preprocessing_checkpoints(
                checkpoint_id, job_id, original_video_revision_id, policy_hash,
                manifest_digest, plan_digest, stage,
                processed_shard_ordinals_json, strategy_hash, attempt,
                artifact_refs_json, checkpoint_digest, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                checkpoint.checkpoint_id,
                checkpoint.job_id,
                checkpoint.original_video_revision_id,
                checkpoint.policy_hash,
                checkpoint.manifest_digest,
                checkpoint.plan_digest,
                checkpoint.stage,
                canonical_json(checkpoint.processed_shard_ordinals),
                checkpoint.strategy_hash,
                checkpoint.attempt,
                canonical_json(checkpoint.artifact_refs),
                checkpoint.checkpoint_digest,
                checkpoint.created_at.isoformat(),
            ),
        )
        self._connection.commit()
        return checkpoint

    def load_preprocessing_checkpoint(self, checkpoint_id: str) -> object:
        from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingCheckpoint

        row = self._connection.execute(
            """
            SELECT checkpoint_id, job_id, original_video_revision_id,
                   policy_hash, manifest_digest, plan_digest, stage,
                   processed_shard_ordinals_json, strategy_hash, attempt,
                   artifact_refs_json, checkpoint_digest, created_at
            FROM preprocessing_checkpoints WHERE checkpoint_id = ?
            """,
            (checkpoint_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing checkpoint does not exist",
                details={"checkpoint_id": checkpoint_id},
            )
        return PreprocessingCheckpoint(
            checkpoint_id=str(row[0]),
            job_id=str(row[1]),
            original_video_revision_id=str(row[2]),
            policy_hash=str(row[3]),
            manifest_digest=str(row[4]),
            plan_digest=str(row[5]),
            stage=str(row[6]),
            processed_shard_ordinals=tuple(json.loads(str(row[7]))),
            strategy_hash=str(row[8]),
            attempt=int(row[9]),
            artifact_refs=tuple(json.loads(str(row[10]))),
            checkpoint_digest=str(row[11]),
            created_at=datetime.fromisoformat(str(row[12])),
        )

    def count_scan_manifests(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM preprocessing_scan_manifests"
        ).fetchone()
        return int(row[0])

    def count_frame_selection_batches(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM frame_selection_batches"
        ).fetchone()
        return int(row[0])

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        if self._connection.in_transaction:
            raise sqlite3.OperationalError(
                "preprocessing repository writes require an owned transaction boundary"
            )
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.rollback()
            raise
        else:
            self._connection.commit()


__all__ = ["PreprocessingRepository"]
