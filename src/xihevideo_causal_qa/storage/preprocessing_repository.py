from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.preprocessing.contracts import (
    MotionPeakGroup,
    ScanManifest,
    ScanStatus,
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

    def count_scan_manifests(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM preprocessing_scan_manifests"
        ).fetchone()
        return int(row[0])


__all__ = ["PreprocessingRepository"]
