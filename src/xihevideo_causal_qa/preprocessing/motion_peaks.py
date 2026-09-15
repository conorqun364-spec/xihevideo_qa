from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import MotionPeakGroup, MotionSample
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


@dataclass(frozen=True, slots=True)
class MotionPeakPolicy:
    percentile: float = 0.95
    robust_z_threshold: float = 3.0
    min_distance_ms: int = 2_000
    merge_window_ms: int = 1_000
    minimum_samples: int = 5

    def __post_init__(self) -> None:
        if (
            isinstance(self.percentile, bool)
            or not isinstance(self.percentile, (int, float))
            or not math.isfinite(float(self.percentile))
            or not 0.0 < float(self.percentile) <= 1.0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak percentile must be in (0, 1]",
            )
        if (
            isinstance(self.robust_z_threshold, bool)
            or not isinstance(self.robust_z_threshold, (int, float))
            or not math.isfinite(float(self.robust_z_threshold))
            or float(self.robust_z_threshold) < 0.0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak robust z threshold must be non-negative",
            )
        for name in ("min_distance_ms", "merge_window_ms", "minimum_samples"):
            value = getattr(self, name)
            minimum = 1 if name == "minimum_samples" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must be an integer greater than or equal to {minimum}",
                    details={"field": name},
                )


@dataclass(frozen=True, slots=True)
class MotionPeakAnalysis:
    median: float
    mad: float
    p95: float
    groups: tuple[MotionPeakGroup, ...]
    sample_count: int
    degraded_reasons: tuple[str, ...]


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _empirical_percentile(values: Sequence[float], score: float) -> float:
    if not values:
        return 0.0
    return sum(value <= score for value in values) / len(values)


def _local_maxima(samples: Sequence[MotionSample]) -> tuple[MotionSample, ...]:
    if len(samples) < 3:
        return ()
    candidates: list[MotionSample] = []
    for index in range(1, len(samples) - 1):
        previous = samples[index - 1].scan_motion_score
        current = samples[index].scan_motion_score
        following = samples[index + 1].scan_motion_score
        if current <= 0.0:
            continue
        if current >= previous and current >= following and (
            current > previous or current > following
        ):
            candidates.append(samples[index])
    return tuple(candidates)


def analyze_motion_peaks(
    samples: Sequence[MotionSample],
    policy: MotionPeakPolicy,
) -> MotionPeakAnalysis:
    ordered = tuple(sorted(samples, key=lambda item: (item.timestamp_ms, item.scan_motion_score)))
    if len({item.timestamp_ms for item in ordered}) != len(ordered):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "motion samples require unique timestamps",
        )
    scores = tuple(item.scan_motion_score for item in ordered)
    median = float(statistics.median(scores)) if scores else 0.0
    deviations = tuple(abs(score - median) for score in scores)
    mad = float(statistics.median(deviations)) if deviations else 0.0
    p95 = _percentile(scores, policy.percentile)
    degraded: list[str] = []
    if len(ordered) < policy.minimum_samples:
        degraded.append("insufficient_scan_samples")
        return MotionPeakAnalysis(
            median=median,
            mad=mad,
            p95=p95,
            groups=(),
            sample_count=len(ordered),
            degraded_reasons=tuple(degraded),
        )
    if mad == 0.0:
        degraded.append("mad_zero_percentile_only")

    qualified: list[tuple[MotionSample, float | None, float]] = []
    for sample in _local_maxima(ordered):
        robust_z = None if mad == 0.0 else (sample.scan_motion_score - median) / (1.4826 * mad)
        if sample.scan_motion_score >= p95 or (
            robust_z is not None and robust_z >= policy.robust_z_threshold
        ):
            qualified.append(
                (
                    sample,
                    robust_z,
                    _empirical_percentile(scores, sample.scan_motion_score),
                )
            )

    merged: list[list[tuple[MotionSample, float | None, float]]] = []
    for candidate in qualified:
        if not merged or (
            candidate[0].timestamp_ms - merged[-1][-1][0].timestamp_ms
            > policy.merge_window_ms
        ):
            merged.append([candidate])
        else:
            merged[-1].append(candidate)

    provisional: list[MotionPeakGroup] = []
    for members in merged:
        representative = min(
            members,
            key=lambda item: (-item[0].scan_motion_score, item[0].timestamp_ms),
        )
        timestamps = tuple(item[0].timestamp_ms for item in members)
        identity = {
            "member_timestamps_ms": timestamps,
            "representative_timestamp_ms": representative[0].timestamp_ms,
            "score": representative[0].scan_motion_score,
        }
        group_digest = sha256_digest(identity).split(":", 1)[1][:24]
        provisional.append(
            MotionPeakGroup(
                peak_group_id=f"motion-peak-{group_digest}",
                member_timestamps_ms=timestamps,
                span=GlobalTimeSpan(min(timestamps), max(timestamps) + 1),
                representative_timestamp_ms=representative[0].timestamp_ms,
                scan_motion_score=representative[0].scan_motion_score,
                percentile=representative[2],
                robust_z_score=representative[1],
                merge_reason=(
                    "single_candidate"
                    if len(members) == 1
                    else "candidates_within_merge_window"
                ),
                suppress_reason=None,
            )
        )

    kept: list[MotionPeakGroup] = []
    ranked = sorted(
        provisional,
        key=lambda group: (
            -group.scan_motion_score,
            group.representative_timestamp_ms,
            group.peak_group_id,
        ),
    )
    for group in ranked:
        if any(
            abs(group.representative_timestamp_ms - item.representative_timestamp_ms)
            < policy.min_distance_ms
            for item in kept
        ):
            continue
        kept.append(group)
    kept.sort(key=lambda group: (group.representative_timestamp_ms, group.peak_group_id))
    return MotionPeakAnalysis(
        median=median,
        mad=mad,
        p95=p95,
        groups=tuple(kept),
        sample_count=len(ordered),
        degraded_reasons=tuple(degraded),
    )


def detect_motion_peak_groups(
    samples: Sequence[MotionSample],
    policy: MotionPeakPolicy,
) -> tuple[MotionPeakGroup, ...]:
    return analyze_motion_peaks(samples, policy).groups


__all__ = [
    "MotionPeakAnalysis",
    "MotionPeakPolicy",
    "analyze_motion_peaks",
    "detect_motion_peak_groups",
]
