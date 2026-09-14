from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import (
    BoundaryDecision,
    BoundaryDecisionKind,
    ScanManifest,
    ScanStatus,
    Segment,
    SegmentPlan,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ProcessingPolicySnapshot,
)


@dataclass(frozen=True, slots=True)
class _BoundaryCandidate:
    timestamp_ms: int
    weight: int
    source: str
    source_ref: str


def _positive_int(
    policy: ProcessingPolicySnapshot,
    name: str,
    default: int,
) -> int:
    value = policy.settings.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a positive integer",
            details={"field": name},
        )
    return value


def _midpoint(span: GlobalTimeSpan) -> int:
    return span.start_ms + (span.end_ms - span.start_ms) // 2


def _boundary_candidates(manifest: ScanManifest) -> tuple[_BoundaryCandidate, ...]:
    candidates: list[_BoundaryCandidate] = []
    for index, span in enumerate(manifest.scene_ranges):
        candidates.append(
            _BoundaryCandidate(_midpoint(span), 100, "scene", f"scene:{index}")
        )
    for index, span in enumerate(manifest.black_ranges):
        candidates.append(
            _BoundaryCandidate(_midpoint(span), 90, "black", f"black:{index}")
        )
    for index, span in enumerate(manifest.silence_ranges):
        candidates.append(
            _BoundaryCandidate(_midpoint(span), 80, "silence", f"silence:{index}")
        )
    for group in manifest.motion_peak_groups:
        candidates.append(
            _BoundaryCandidate(
                group.representative_timestamp_ms,
                40,
                "motion_peak",
                group.peak_group_id,
            )
        )
    return tuple(
        sorted(
            candidates,
            key=lambda item: (item.timestamp_ms, -item.weight, item.source_ref),
        )
    )


def record_boundary_decision(
    manifest_peak_id: str,
    decision: str | BoundaryDecisionKind,
    reason: str,
) -> BoundaryDecision:
    return BoundaryDecision(manifest_peak_id, BoundaryDecisionKind(decision), reason)


def _choose_boundaries(
    candidates: tuple[_BoundaryCandidate, ...],
    *,
    duration_ms: int,
    minimum_ms: int,
    target_ms: int,
    maximum_ms: int,
) -> tuple[int, ...]:
    boundaries: list[int] = []
    cursor = 0
    while duration_ms - cursor > maximum_ms:
        minimum_boundary = cursor + minimum_ms
        maximum_boundary = min(cursor + maximum_ms, duration_ms - minimum_ms)
        target_boundary = min(cursor + target_ms, maximum_boundary)
        viable = tuple(
            candidate
            for candidate in candidates
            if minimum_boundary <= candidate.timestamp_ms <= maximum_boundary
        )
        if viable:
            selected = min(
                viable,
                key=lambda item: (
                    -item.weight,
                    abs(item.timestamp_ms - target_boundary),
                    item.timestamp_ms,
                    item.source_ref,
                ),
            ).timestamp_ms
        else:
            selected = target_boundary
        if selected <= cursor:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "segment planner failed to make forward progress",
                details={"reason_code": "segmentation_failed"},
            )
        boundaries.append(selected)
        cursor = selected
    boundaries.append(duration_ms)
    return tuple(boundaries)


def plan_segments(
    manifest: ScanManifest,
    policy: ProcessingPolicySnapshot,
    duration_ms: int,
) -> SegmentPlan:
    if not isinstance(manifest, ScanManifest) or not isinstance(
        policy, ProcessingPolicySnapshot
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "smart segmentation requires typed manifest and policy contracts",
        )
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "segment duration must be a positive integer",
        )
    minimum_ms = _positive_int(policy, "segment_min_duration_ms", 30_000)
    target_ms = _positive_int(policy, "segment_target_duration_ms", 120_000)
    maximum_ms = _positive_int(policy, "segment_max_duration_ms", 600_000)
    if not minimum_ms <= target_ms <= maximum_ms:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "segment duration constraints must satisfy min <= target <= max",
            details={"reason_code": "segmentation_constraints_invalid"},
        )
    plan_version = str(policy.settings.get("segment_plan_version", "smart-segment-v1"))
    candidates = _boundary_candidates(manifest)
    boundaries = _choose_boundaries(
        candidates,
        duration_ms=duration_ms,
        minimum_ms=minimum_ms,
        target_ms=target_ms,
        maximum_ms=maximum_ms,
    )
    segments: list[Segment] = []
    start_ms = 0
    for ordinal, end_ms in enumerate(boundaries):
        segment_identity = {
            "revision_id": manifest.original_video_revision_id,
            "scan_manifest_id": manifest.scan_manifest_id,
            "plan_version": plan_version,
            "ordinal": ordinal,
            "start_ms": start_ms,
            "end_ms": end_ms,
        }
        digest = sha256_digest(segment_identity).split(":", 1)[1][:24]
        segments.append(
            Segment(
                segment_id=f"segment-{digest}",
                ordinal=ordinal,
                span=GlobalTimeSpan(start_ms, end_ms),
            )
        )
        start_ms = end_ms

    selected_boundaries = set(boundaries[:-1])
    merge_window_ms = int(manifest.motion_peak_merge_window_seconds * 1_000)
    decisions: list[BoundaryDecision] = []
    for group in manifest.motion_peak_groups:
        timestamp_ms = group.representative_timestamp_ms
        if timestamp_ms in selected_boundaries:
            decisions.append(
                record_boundary_decision(
                    group.peak_group_id,
                    BoundaryDecisionKind.ADOPTED,
                    "motion_peak_selected_as_weighted_boundary",
                )
            )
        elif any(abs(timestamp_ms - boundary) <= merge_window_ms for boundary in selected_boundaries):
            decisions.append(
                record_boundary_decision(
                    group.peak_group_id,
                    BoundaryDecisionKind.MERGED,
                    "motion_peak_merged_with_stronger_structural_boundary",
                )
            )
        else:
            decisions.append(
                record_boundary_decision(
                    group.peak_group_id,
                    BoundaryDecisionKind.IGNORED,
                    "motion_peak_outside_selected_boundary_constraints",
                )
            )

    reasons: list[str] = []
    status = "ready"
    if manifest.gap_ranges:
        status = "partial"
        reasons.append("scan_coverage_gap")
    if manifest.status is not ScanStatus.SUCCEEDED:
        status = "partial"
        reasons.append(f"scan_status_{manifest.status.value}")
    plan_identity = {
        "revision_id": manifest.original_video_revision_id,
        "scan_manifest_id": manifest.scan_manifest_id,
        "plan_version": plan_version,
        "segments": tuple((item.span.start_ms, item.span.end_ms) for item in segments),
        "boundary_decisions": tuple(decisions),
        "gap_ranges": manifest.gap_ranges,
    }
    plan_digest = sha256_digest(plan_identity).split(":", 1)[1][:24]
    plan = SegmentPlan(
        segment_plan_id=f"segment-plan-{plan_digest}",
        revision_id=manifest.original_video_revision_id,
        scan_manifest_id=manifest.scan_manifest_id,
        plan_version=plan_version,
        segments=tuple(segments),
        boundary_decisions=tuple(decisions),
        motion_peak_refs=tuple(group.peak_group_id for group in manifest.motion_peak_groups),
        coverage_ranges=manifest.coverage_ranges,
        gap_ranges=manifest.gap_ranges,
        status=status,
        reason_codes=tuple(dict.fromkeys(reasons)),
        provenance=(
            f"segment-planner:{plan_version}",
            f"scan-manifest:{manifest.scan_manifest_id}",
        ),
    )
    validation = plan.validate_coverage(duration_ms)
    if not validation.valid:
        raise ContractError(
            ErrorCode.MANIFEST_INVALID,
            "smart segment planner emitted invalid coverage",
            details={
                "reason_code": "segmentation_failed",
                "coverage_reasons": validation.reason_codes,
            },
        )
    return plan


__all__ = ["plan_segments", "record_boundary_decision"]
