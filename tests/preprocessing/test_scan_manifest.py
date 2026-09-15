from __future__ import annotations

from dataclasses import fields, replace

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
)
from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    BoundaryDecision,
    MotionPeakGroup,
    ProcessingShard,
    ScanManifest,
    ScanStatus,
    Segment,
    SegmentPlan,
    scan_config_hash,
)


def make_revision() -> OriginalVideoRevision:
    return OriginalVideoRevision(
        revision_id="revision-1",
        video_id="video-1",
        source_checksum=f"sha256:{'1' * 64}",
        media_fingerprint=f"sha256:{'2' * 64}",
        timeline_version="timeline-v1",
        provenance=("upload:video-1",),
    )


def make_policy(**overrides: object) -> ProcessingPolicySnapshot:
    settings: dict[str, object] = {
        "frame_sampling_method": "fps_change",
        "scan_version": "scan-v1",
        "scan_resolution": "320x180",
        "scan_step_ms": 500,
        "motion_peak_method": "normalized_gray_diff",
        "motion_peak_percentile": 0.95,
        "motion_peak_z_threshold": 3.0,
        "motion_peak_min_distance_seconds": 2,
        "motion_peak_merge_window_seconds": 1,
    }
    settings.update(overrides)
    return ProcessingPolicySnapshot.freeze(settings, policy_snapshot_id="policy-1")


def make_manifest(**overrides: object) -> ScanManifest:
    revision = make_revision()
    policy = make_policy()
    values: dict[str, object] = {
        "scan_manifest_id": "scan-manifest-1",
        "original_video_revision_id": revision.revision_id,
        "source_checksum": revision.source_checksum,
        "timeline_version": revision.timeline_version,
        "scan_version": "scan-v1",
        "scan_resolution": "320x180",
        "scan_step_ms": 500,
        "motion_peak_method": "normalized_gray_diff",
        "algorithm_version": "motion-peaks-v1",
        "normalization_version": "gray-diff-v1",
        "motion_peak_percentile": 0.95,
        "motion_peak_z_threshold": 3.0,
        "motion_peak_min_distance_seconds": 2,
        "motion_peak_merge_window_seconds": 1,
        "motion_score_median": 0.1,
        "motion_score_mad": 0.02,
        "motion_score_p95": 0.4,
        "sample_count": 120,
        "motion_peak_groups": (
            MotionPeakGroup(
                peak_group_id="peak-1",
                member_timestamps_ms=(10_000,),
                span=GlobalTimeSpan(10_000, 10_001),
                representative_timestamp_ms=10_000,
                scan_motion_score=0.8,
                percentile=0.99,
                robust_z_score=4.0,
                merge_reason="single_candidate",
                suppress_reason=None,
            ),
        ),
        "scene_ranges": (),
        "silence_ranges": (),
        "black_ranges": (),
        "coverage_ranges": (GlobalTimeSpan(0, 60_000),),
        "gap_ranges": (),
        "status": ScanStatus.SUCCEEDED,
        "fallback_reason": None,
        "degraded_reasons": (),
        "config_hash": scan_config_hash(policy),
        "provenance": ("scanner:test",),
    }
    values.update(overrides)
    return ScanManifest(**values)  # type: ignore[arg-type]


def test_scan_manifest_rejects_wrong_revision_checksum() -> None:
    manifest = make_manifest(source_checksum=f"sha256:{'9' * 64}")

    with pytest.raises(ContractError) as exc_info:
        manifest.validate_for(make_revision(), make_policy())

    assert exc_info.value.code is ErrorCode.MANIFEST_INVALID
    assert exc_info.value.details["reason_code"] == "manifest_incompatible"
    assert exc_info.value.details["mismatched_fields"] == ("source_checksum",)


def test_segment_plan_rejects_overlap_and_gap() -> None:
    manifest = make_manifest()
    plan = SegmentPlan(
        segment_plan_id="plan-1",
        revision_id=manifest.original_video_revision_id,
        scan_manifest_id=manifest.scan_manifest_id,
        plan_version="planner-v1",
        segments=(
            Segment("segment-1", 0, GlobalTimeSpan(0, 20_000)),
            Segment("segment-2", 1, GlobalTimeSpan(19_000, 30_000)),
            Segment("segment-3", 2, GlobalTimeSpan(35_000, 60_000)),
        ),
        boundary_decisions=(
            BoundaryDecision("peak-1", "ignored", "outside_selected_boundary"),
        ),
        motion_peak_refs=("peak-1",),
        coverage_ranges=manifest.coverage_ranges,
        gap_ranges=manifest.gap_ranges,
        status="invalid",
        reason_codes=("coverage_invalid",),
        provenance=("planner:test",),
    )

    validation = plan.validate_coverage(60_000)

    assert not validation.valid
    assert validation.reason_codes == ("segment_overlap", "segment_gap")
    assert validation.gap_ranges == (GlobalTimeSpan(30_000, 35_000),)


def test_analysis_window_is_clamped_to_original_duration() -> None:
    first = ProcessingShard(
        processing_shard_id="shard-1",
        segment_id="segment-1",
        ordinal=0,
        span=GlobalTimeSpan(0, 10_000),
        status="pending",
        checkpoint_ref=None,
        idempotency_key="revision-1:plan-v1:0",
    )
    last = replace(
        first,
        processing_shard_id="shard-2",
        ordinal=1,
        span=GlobalTimeSpan(50_000, 60_000),
        idempotency_key="revision-1:plan-v1:1",
    )

    first_window = AnalysisWindow.from_shard(first, 3_000, 2_000, 60_000)
    last_window = AnalysisWindow.from_shard(last, 3_000, 2_000, 60_000)

    assert first_window.span == GlobalTimeSpan(0, 12_000)
    assert first_window.context_before_ms == 0
    assert first_window.context_after_ms == 2_000
    assert last_window.span == GlobalTimeSpan(47_000, 60_000)
    assert last_window.context_before_ms == 3_000
    assert last_window.context_after_ms == 0


def test_scan_and_frame_motion_namespaces_are_distinct() -> None:
    manifest_fields = {field.name for field in fields(ScanManifest)}
    peak_fields = {field.name for field in fields(MotionPeakGroup)}

    assert "motion_score_p95" in manifest_fields
    assert "scan_motion_score" in peak_fields
    assert "frame_motion_score" not in manifest_fields | peak_fields
