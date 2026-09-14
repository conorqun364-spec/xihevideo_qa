from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.preprocessing.contracts import (
    MotionPeakMethod,
    MotionSample,
    ScanStatus,
)
from xihevideo_causal_qa.preprocessing.motion_peaks import (
    MotionPeakPolicy,
    analyze_motion_peaks,
    detect_motion_peak_groups,
)
from xihevideo_causal_qa.preprocessing.scanner import (
    ScanFrame,
    SyntheticScanDecoder,
    scan_revision,
)
from tests.preprocessing.test_scan_manifest import make_policy, make_revision


def samples(*values: tuple[int, float]) -> tuple[MotionSample, ...]:
    return tuple(MotionSample(timestamp_ms, score) for timestamp_ms, score in values)


def make_peak_policy(**overrides: object) -> MotionPeakPolicy:
    values: dict[str, object] = {
        "percentile": 0.95,
        "robust_z_threshold": 3.0,
        "min_distance_ms": 2_000,
        "merge_window_ms": 1_000,
        "minimum_samples": 5,
    }
    values.update(overrides)
    return MotionPeakPolicy(**values)  # type: ignore[arg-type]


def test_static_video_has_no_fake_peak_and_complete_coverage() -> None:
    decoder = SyntheticScanDecoder(
        duration_ms=5_000,
        frames=tuple(
            ScanFrame(timestamp_ms=value, gray_values=(64, 64, 64, 64))
            for value in range(0, 5_001, 500)
        ),
    )

    manifest = scan_revision(make_revision(), make_policy(), decoder)

    assert manifest.status is ScanStatus.SUCCEEDED
    assert manifest.sample_count == 10
    assert manifest.motion_score_p95 == 0.0
    assert manifest.motion_peak_groups == ()
    assert [(item.start_ms, item.end_ms) for item in manifest.coverage_ranges] == [
        (0, 5_000)
    ]
    assert manifest.gap_ranges == ()


def test_bursty_motion_uses_video_local_p95() -> None:
    result = analyze_motion_peaks(
        samples(
            (0, 0.01),
            (500, 0.02),
            (1_000, 0.01),
            (1_500, 0.03),
            (2_000, 0.02),
            (2_500, 0.04),
            (3_000, 0.02),
            (3_500, 0.80),
            (4_000, 0.02),
            (4_500, 0.01),
            (5_000, 0.02),
            (5_500, 0.01),
            (6_000, 0.02),
            (6_500, 0.01),
            (7_000, 0.02),
            (7_500, 0.01),
            (8_000, 0.02),
            (8_500, 0.01),
            (9_000, 0.02),
            (9_500, 0.01),
        ),
        make_peak_policy(),
    )

    assert 0.04 <= result.p95 < 0.80
    assert [group.representative_timestamp_ms for group in result.groups] == [3_500]
    assert result.groups[0].scan_motion_score == 0.80
    assert result.groups[0].percentile == 1.0


def test_mad_zero_uses_percentile_and_records_degraded_reason() -> None:
    result = analyze_motion_peaks(
        samples(
            *((index * 500, 0.0) for index in range(10)),
            (5_000, 1.0),
            *((5_500 + index * 500, 0.0) for index in range(10)),
        ),
        make_peak_policy(),
    )

    assert result.mad == 0.0
    assert result.degraded_reasons == ("mad_zero_percentile_only",)
    assert [group.representative_timestamp_ms for group in result.groups] == [5_000]
    assert result.groups[0].robust_z_score is None


def test_candidates_within_one_second_merge_to_one_group() -> None:
    groups = detect_motion_peak_groups(
        samples(
            (0, 0.0),
            (1_000, 0.9),
            (1_400, 0.1),
            (1_800, 0.8),
            (2_400, 0.0),
            (4_000, 0.0),
        ),
        make_peak_policy(percentile=0.70),
    )

    assert len(groups) == 1
    assert groups[0].member_timestamps_ms == (1_000, 1_800)
    assert groups[0].representative_timestamp_ms == 1_000
    assert groups[0].merge_reason == "candidates_within_merge_window"


def test_groups_obey_two_second_nms_with_deterministic_tie_break() -> None:
    groups = detect_motion_peak_groups(
        samples(
            (0, 0.0),
            (1_000, 0.9),
            (1_500, 0.0),
            (2_600, 0.9),
            (3_200, 0.0),
            (5_000, 0.0),
        ),
        make_peak_policy(percentile=0.70),
    )

    assert len(groups) == 1
    assert groups[0].representative_timestamp_ms == 1_000


def test_insufficient_samples_is_partial_not_event_absent() -> None:
    decoder = SyntheticScanDecoder(
        duration_ms=1_000,
        frames=(
            ScanFrame(timestamp_ms=0, gray_values=(0,)),
            ScanFrame(timestamp_ms=500, gray_values=(255,)),
            ScanFrame(timestamp_ms=1_000, gray_values=(0,)),
        ),
    )

    manifest = scan_revision(
        make_revision(),
        make_policy(minimum_scan_samples=5),
        decoder,
    )

    assert manifest.status is ScanStatus.PARTIAL
    assert "insufficient_scan_samples" in manifest.degraded_reasons
    assert manifest.motion_peak_groups == ()
    assert "event_absent" not in manifest.degraded_reasons


def test_change_threshold_does_not_change_scan_peak_digest() -> None:
    frames = tuple(
        ScanFrame(timestamp_ms=index * 500, gray_values=(value, value))
        for index, value in enumerate((0, 0, 10, 10, 240, 240, 10, 10, 0, 0, 0))
    )
    first_policy = make_policy(change_threshold=0.1)
    second_policy = make_policy(change_threshold=999.0)

    first = scan_revision(
        make_revision(),
        first_policy,
        SyntheticScanDecoder(duration_ms=5_000, frames=frames),
    )
    second = scan_revision(
        make_revision(),
        second_policy,
        SyntheticScanDecoder(duration_ms=5_000, frames=frames),
    )

    assert first.config_hash == second.config_hash
    assert first.digest() == second.digest()


def test_optical_flow_score_uses_normalized_mean_flow_magnitude() -> None:
    decoder = SyntheticScanDecoder(
        duration_ms=1_000,
        frames=(
            ScanFrame(timestamp_ms=0, gray_values=(0, 0)),
            ScanFrame(
                timestamp_ms=500,
                gray_values=(0, 0),
                flow_magnitudes=(0.25, 0.75),
            ),
            ScanFrame(
                timestamp_ms=1_000,
                gray_values=(0, 0),
                flow_magnitudes=(0.0, 0.0),
            ),
        ),
    )

    manifest = scan_revision(
        make_revision(),
        make_policy(
            motion_peak_method=MotionPeakMethod.OPTICAL_FLOW_MEAN.value,
            minimum_scan_samples=2,
        ),
        decoder,
    )

    assert manifest.motion_score_p95 == 0.475

