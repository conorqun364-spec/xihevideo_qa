from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.preprocessing.contracts import ScanStatus
from xihevideo_causal_qa.preprocessing.segment_planner import plan_segments
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from tests.preprocessing.test_scan_manifest import make_manifest, make_policy


def planner_policy(**overrides: object):
    values: dict[str, object] = {
        "segment_min_duration_ms": 20_000,
        "segment_target_duration_ms": 30_000,
        "segment_max_duration_ms": 40_000,
        "segment_plan_version": "smart-segment-v1",
    }
    values.update(overrides)
    return make_policy(**values)


def planning_manifest(**overrides: object):
    base = make_manifest(
        scene_ranges=(GlobalTimeSpan(29_900, 30_100), GlobalTimeSpan(59_900, 60_100)),
        silence_ranges=(GlobalTimeSpan(58_000, 60_000),),
        black_ranges=(),
        coverage_ranges=(GlobalTimeSpan(0, 90_000),),
    )
    return replace(base, **overrides)


def test_planner_consumes_peaks_without_using_peak_as_event_boundary() -> None:
    manifest = planning_manifest()

    plan = plan_segments(manifest, planner_policy(), 90_000)

    boundaries = tuple(segment.span.end_ms for segment in plan.segments[:-1])
    assert boundaries == (30_000, 60_000)
    assert plan.motion_peak_refs == ("peak-1",)
    assert plan.boundary_decisions[0].manifest_peak_id == "peak-1"
    assert plan.boundary_decisions[0].decision.value == "ignored"
    assert "event" not in plan.boundary_decisions[0].reason


def test_planner_satisfies_min_max_duration_and_full_coverage() -> None:
    plan = plan_segments(planning_manifest(), planner_policy(), 90_000)

    assert [(segment.span.start_ms, segment.span.end_ms) for segment in plan.segments] == [
        (0, 30_000),
        (30_000, 60_000),
        (60_000, 90_000),
    ]
    assert all(20_000 <= segment.span.end_ms - segment.span.start_ms <= 40_000 for segment in plan.segments)
    assert plan.validate_coverage(90_000).valid
    assert plan.exhaustive_ready


def test_partial_scan_gap_blocks_exhaustive_plan_readiness() -> None:
    manifest = planning_manifest(
        status=ScanStatus.PARTIAL,
        coverage_ranges=(GlobalTimeSpan(0, 40_000), GlobalTimeSpan(50_000, 90_000)),
        gap_ranges=(GlobalTimeSpan(40_000, 50_000),),
        degraded_reasons=("decoder_timeout",),
    )

    plan = plan_segments(manifest, planner_policy(), 90_000)

    assert not plan.exhaustive_ready
    assert plan.status == "partial"
    assert plan.gap_ranges == (GlobalTimeSpan(40_000, 50_000),)
    assert "scan_coverage_gap" in plan.reason_codes


def test_plan_replay_has_same_boundaries_and_decision_reasons() -> None:
    first = plan_segments(planning_manifest(), planner_policy(), 90_000)
    second = plan_segments(planning_manifest(), planner_policy(), 90_000)

    assert second == first
    assert second.digest() == first.digest()
    assert second.boundary_decisions == first.boundary_decisions

