from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import (
    MotionPeakMethod,
    MotionSample,
    ScanManifest,
    ScanStatus,
    scan_config_hash,
)
from xihevideo_causal_qa.preprocessing.motion_peaks import (
    MotionPeakPolicy,
    analyze_motion_peaks,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
)


@dataclass(frozen=True, slots=True)
class ScanFrame:
    timestamp_ms: int
    gray_values: tuple[int, ...]
    flow_magnitudes: tuple[float, ...] = ()
    scene_change: bool = False
    silence: bool = False
    black: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan frame timestamp must be a non-negative integer",
            )
        gray = tuple(self.gray_values)
        if not gray or any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255
            for value in gray
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan frame gray values must be bytes",
            )
        flow = tuple(float(value) for value in self.flow_magnitudes)
        if any(not math.isfinite(value) or value < 0.0 for value in flow):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan flow magnitudes must be finite and non-negative",
            )
        object.__setattr__(self, "gray_values", gray)
        object.__setattr__(self, "flow_magnitudes", flow)
        for name in ("scene_change", "silence", "black"):
            if not isinstance(getattr(self, name), bool):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must be boolean",
                )


@dataclass(frozen=True, slots=True)
class ScanGap:
    start_ms: int
    end_ms: int
    reason_code: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_ms, bool)
            or isinstance(self.end_ms, bool)
            or not isinstance(self.start_ms, int)
            or not isinstance(self.end_ms, int)
            or self.start_ms < 0
            or self.end_ms <= self.start_ms
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan gaps must be non-empty half-open ranges",
            )
        if not isinstance(self.reason_code, str) or not self.reason_code.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan gap reason code must be non-empty",
            )


class ScanDecoder(Protocol):
    duration_ms: int

    def iter_scan_frames(
        self,
        revision: OriginalVideoRevision,
        policy: ProcessingPolicySnapshot,
    ) -> Iterable[ScanFrame | ScanGap]: ...


class SyntheticScanDecoder:
    def __init__(
        self,
        *,
        duration_ms: int,
        frames: Sequence[ScanFrame | ScanGap],
    ) -> None:
        self.duration_ms = duration_ms
        self.frames = tuple(frames)
        self.pass_count = 0

    def iter_scan_frames(
        self,
        revision: OriginalVideoRevision,
        policy: ProcessingPolicySnapshot,
    ) -> Iterable[ScanFrame | ScanGap]:
        self.pass_count += 1
        yield from self.frames


def motion_score_from_pair(
    previous: ScanFrame,
    current: ScanFrame,
    method: MotionPeakMethod,
    normalization_version: str,
) -> float:
    if not normalization_version:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "motion score normalization version is required",
        )
    resolved = MotionPeakMethod(method)
    if resolved is MotionPeakMethod.OPTICAL_FLOW_MEAN and current.flow_magnitudes:
        return sum(current.flow_magnitudes) / len(current.flow_magnitudes)
    if len(previous.gray_values) != len(current.gray_values):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "scan frame pairs require equal normalized dimensions",
        )
    return sum(
        abs(current_value - previous_value)
        for previous_value, current_value in zip(previous.gray_values, current.gray_values)
    ) / (255.0 * len(current.gray_values))


def _coalesce_gaps(gaps: Sequence[ScanGap], duration_ms: int) -> tuple[ScanGap, ...]:
    ordered = sorted(
        (
            ScanGap(max(0, gap.start_ms), min(duration_ms, gap.end_ms), gap.reason_code)
            for gap in gaps
            if gap.start_ms < duration_ms and gap.end_ms > 0
        ),
        key=lambda item: (item.start_ms, item.end_ms, item.reason_code),
    )
    merged: list[ScanGap] = []
    for gap in ordered:
        if not merged or gap.start_ms > merged[-1].end_ms:
            merged.append(gap)
            continue
        previous = merged[-1]
        reasons = tuple(sorted(set(previous.reason_code.split("+") + gap.reason_code.split("+"))))
        merged[-1] = ScanGap(
            previous.start_ms,
            max(previous.end_ms, gap.end_ms),
            "+".join(reasons),
        )
    return tuple(merged)


def _coverage_from_gaps(
    gaps: Sequence[ScanGap], duration_ms: int
) -> tuple[GlobalTimeSpan, ...]:
    if duration_ms <= 0:
        return ()
    cursor = 0
    coverage: list[GlobalTimeSpan] = []
    for gap in gaps:
        if cursor < gap.start_ms:
            coverage.append(GlobalTimeSpan(cursor, gap.start_ms))
        cursor = max(cursor, gap.end_ms)
    if cursor < duration_ms:
        coverage.append(GlobalTimeSpan(cursor, duration_ms))
    return tuple(coverage)


def _flag_ranges(
    frames: Sequence[ScanFrame],
    attribute: str,
    scan_step_ms: int,
    duration_ms: int,
) -> tuple[GlobalTimeSpan, ...]:
    raw: list[tuple[int, int]] = []
    for frame in frames:
        if getattr(frame, attribute) and frame.timestamp_ms < duration_ms:
            raw.append(
                (
                    frame.timestamp_ms,
                    min(duration_ms, frame.timestamp_ms + scan_step_ms),
                )
            )
    merged: list[GlobalTimeSpan] = []
    for start_ms, end_ms in raw:
        if end_ms <= start_ms:
            continue
        if merged and start_ms <= merged[-1].end_ms:
            previous = merged[-1]
            merged[-1] = GlobalTimeSpan(previous.start_ms, max(previous.end_ms, end_ms))
        else:
            merged.append(GlobalTimeSpan(start_ms, end_ms))
    return tuple(merged)


def _setting(policy: ProcessingPolicySnapshot, name: str, default: object) -> object:
    return policy.settings.get(name, default)


def scan_revision(
    revision: OriginalVideoRevision,
    policy: ProcessingPolicySnapshot,
    decoder: ScanDecoder,
) -> ScanManifest:
    if not isinstance(revision, OriginalVideoRevision) or not isinstance(
        policy, ProcessingPolicySnapshot
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "lightweight scan requires typed revision and policy contracts",
        )
    duration_ms = int(decoder.duration_ms)
    if duration_ms <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "scan decoder duration must be positive",
        )
    scan_step_ms = int(_setting(policy, "scan_step_ms", 500))
    method = MotionPeakMethod(
        str(_setting(policy, "motion_peak_method", MotionPeakMethod.NORMALIZED_GRAY_DIFF.value))
    )
    algorithm_version = str(
        _setting(policy, "motion_peak_algorithm_version", "motion-peaks-v1")
    )
    normalization_version = str(
        _setting(
            policy,
            "motion_normalization_version",
            "optical-flow-v1"
            if method is MotionPeakMethod.OPTICAL_FLOW_MEAN
            else "gray-diff-v1",
        )
    )
    peak_policy = MotionPeakPolicy(
        percentile=float(_setting(policy, "motion_peak_percentile", 0.95)),
        robust_z_threshold=float(_setting(policy, "motion_peak_z_threshold", 3.0)),
        min_distance_ms=int(
            float(_setting(policy, "motion_peak_min_distance_seconds", 2.0)) * 1_000
        ),
        merge_window_ms=int(
            float(_setting(policy, "motion_peak_merge_window_seconds", 1.0)) * 1_000
        ),
        minimum_samples=int(_setting(policy, "minimum_scan_samples", 5)),
    )

    decoded: list[ScanFrame | ScanGap] = []
    decoder_failure: str | None = None
    try:
        decoded.extend(decoder.iter_scan_frames(revision, policy))
    except Exception as exc:  # Decoder failures are represented as coverage, not negatives.
        decoder_failure = type(exc).__name__

    frames = sorted(
        (item for item in decoded if isinstance(item, ScanFrame)),
        key=lambda item: item.timestamp_ms,
    )
    gaps = [item for item in decoded if isinstance(item, ScanGap)]
    if decoder_failure is not None:
        gaps.append(ScanGap(0, duration_ms, "decoder_failure"))
    normalized_gaps = _coalesce_gaps(gaps, duration_ms)

    samples: list[MotionSample] = []
    previous: ScanFrame | None = None
    for frame in frames:
        if frame.timestamp_ms > duration_ms:
            continue
        if previous is not None:
            crosses_gap = any(
                previous.timestamp_ms < gap.end_ms and frame.timestamp_ms > gap.start_ms
                for gap in normalized_gaps
            )
            if not crosses_gap:
                samples.append(
                    MotionSample(
                        timestamp_ms=frame.timestamp_ms,
                        scan_motion_score=motion_score_from_pair(
                            previous,
                            frame,
                            method,
                            normalization_version,
                        ),
                    )
                )
        previous = frame
    peak_analysis = analyze_motion_peaks(samples, peak_policy)
    degraded = list(peak_analysis.degraded_reasons)
    for gap in normalized_gaps:
        degraded.extend(gap.reason_code.split("+"))
    degraded = list(dict.fromkeys(degraded))
    coverage = _coverage_from_gaps(normalized_gaps, duration_ms)
    if not coverage:
        status = ScanStatus.FAILED
    elif normalized_gaps or "insufficient_scan_samples" in degraded:
        status = ScanStatus.PARTIAL
    else:
        status = ScanStatus.SUCCEEDED
    config_hash = scan_config_hash(policy)
    scan_version = str(_setting(policy, "scan_version", "scan-v1"))
    identity = {
        "original_video_revision_id": revision.revision_id,
        "scan_version": scan_version,
        "config_hash": config_hash,
    }
    manifest_id = "scan-manifest-" + sha256_digest(identity).split(":", 1)[1][:24]
    return ScanManifest(
        scan_manifest_id=manifest_id,
        original_video_revision_id=revision.revision_id,
        source_checksum=revision.source_checksum,
        timeline_version=revision.timeline_version,
        scan_version=scan_version,
        scan_resolution=str(_setting(policy, "scan_resolution", "320x180")),
        scan_step_ms=scan_step_ms,
        motion_peak_method=method,
        algorithm_version=algorithm_version,
        normalization_version=normalization_version,
        motion_peak_percentile=peak_policy.percentile,
        motion_peak_z_threshold=peak_policy.robust_z_threshold,
        motion_peak_min_distance_seconds=peak_policy.min_distance_ms / 1_000,
        motion_peak_merge_window_seconds=peak_policy.merge_window_ms / 1_000,
        motion_score_median=peak_analysis.median,
        motion_score_mad=peak_analysis.mad,
        motion_score_p95=peak_analysis.p95,
        sample_count=peak_analysis.sample_count,
        motion_peak_groups=peak_analysis.groups,
        scene_ranges=_flag_ranges(frames, "scene_change", scan_step_ms, duration_ms),
        silence_ranges=_flag_ranges(frames, "silence", scan_step_ms, duration_ms),
        black_ranges=_flag_ranges(frames, "black", scan_step_ms, duration_ms),
        coverage_ranges=coverage,
        gap_ranges=tuple(
            GlobalTimeSpan(gap.start_ms, gap.end_ms) for gap in normalized_gaps
        ),
        status=status,
        fallback_reason=None,
        degraded_reasons=tuple(degraded),
        config_hash=config_hash,
        provenance=(
            f"scanner:{algorithm_version}",
            f"normalization:{normalization_version}",
        ),
    )


class LightweightScanner:
    def __init__(self, repository: object) -> None:
        self._repository = repository

    def load_or_run_scan(
        self,
        revision: OriginalVideoRevision,
        policy: ProcessingPolicySnapshot,
        decoder: ScanDecoder,
    ) -> ScanManifest:
        config_hash = scan_config_hash(policy)
        scan_version = str(policy.settings.get("scan_version", "scan-v1"))
        existing = self._repository.load_scan_manifest(
            revision.revision_id,
            scan_version,
            config_hash,
        )
        if existing is not None:
            existing.validate_for(revision, policy)
            return existing
        manifest = scan_revision(revision, policy, decoder)
        return self._repository.save_scan_manifest(manifest)


__all__ = [
    "LightweightScanner",
    "ScanDecoder",
    "ScanFrame",
    "ScanGap",
    "SyntheticScanDecoder",
    "motion_score_from_pair",
    "scan_revision",
]
