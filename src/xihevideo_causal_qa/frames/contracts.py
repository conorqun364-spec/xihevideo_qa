from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Protocol, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import AnalysisWindow, ScanManifest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot


FRAME_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _finite(name: str, value: object, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a finite number",
            details={"field": name},
        )
    resolved = float(value)
    if not math.isfinite(resolved) or (minimum is not None and resolved < minimum):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a finite number",
            details={"field": name},
        )
    return resolved


class FrameSource(str, Enum):
    BASE = "base"
    CHANGE = "change"
    SCENE = "scene"
    CURVATURE = "curvature"


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    timestamp_ms: int
    pts: int
    is_base_sample: bool
    frame_change_score: float
    scene_score: float
    frame_motion_score: float
    curvature_score: float
    payload_ref: str
    quality_state: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "decoded frame timestamp must be a non-negative integer",
            )
        if isinstance(self.pts, bool) or not isinstance(self.pts, int):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "decoded frame PTS must be an integer",
            )
        if not isinstance(self.is_base_sample, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "decoded frame base sample marker must be boolean",
            )
        for name in (
            "frame_change_score",
            "scene_score",
            "frame_motion_score",
            "curvature_score",
        ):
            object.__setattr__(self, name, _finite(name, getattr(self, name), minimum=0.0))
        _require_text("payload_ref", self.payload_ref)
        _require_text("quality_state", self.quality_state)


@dataclass(frozen=True, slots=True)
class FrameSelection:
    frame_id: str
    timestamp_ms: int
    pts: int
    strategy_name: str
    strategy_version: str
    source: FrameSource
    quality_state: str
    score: float
    frame_motion_score: float
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("frame_id", "strategy_name", "strategy_version", "quality_state"):
            _require_text(name, getattr(self, name))
        if (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
            or isinstance(self.pts, bool)
            or not isinstance(self.pts, int)
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame selections require integer timestamp and PTS",
            )
        try:
            object.__setattr__(self, "source", FrameSource(self.source))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame selection source is not recognized",
            ) from exc
        object.__setattr__(self, "score", _finite("score", self.score, minimum=0.0))
        object.__setattr__(
            self,
            "frame_motion_score",
            _finite("frame_motion_score", self.frame_motion_score, minimum=0.0),
        )
        provenance = tuple(self.provenance)
        if not provenance or any(not isinstance(item, str) or not item.strip() for item in provenance):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame selection provenance is required",
            )
        object.__setattr__(self, "provenance", provenance)


@dataclass(frozen=True, slots=True)
class DiscardedFrame:
    timestamp_ms: int
    pts: int
    source: FrameSource
    reason: str
    score: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
            or isinstance(self.pts, bool)
            or not isinstance(self.pts, int)
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "discarded frames require integer timestamp and PTS",
            )
        object.__setattr__(self, "source", FrameSource(self.source))
        _require_text("reason", self.reason)
        object.__setattr__(self, "score", _finite("score", self.score, minimum=0.0))


@dataclass(frozen=True, slots=True)
class FrameSelectionBatch:
    frame_selection_batch_id: str
    analysis_window_id: str
    requested_strategy_name: str
    effective_strategy_name: str
    strategy_version: str
    strategy_profile_hash: str
    selections: tuple[FrameSelection, ...]
    discarded: tuple[DiscardedFrame, ...]
    status: str
    fallback_reason: str | None
    checkpoint_identity: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "frame_selection_batch_id",
            "analysis_window_id",
            "requested_strategy_name",
            "effective_strategy_name",
            "strategy_version",
            "strategy_profile_hash",
            "status",
            "checkpoint_identity",
        ):
            _require_text(name, getattr(self, name))
        _require_text("fallback_reason", self.fallback_reason, optional=True)
        object.__setattr__(self, "selections", tuple(self.selections))
        object.__setattr__(self, "discarded", tuple(self.discarded))
        provenance = tuple(self.provenance)
        if not provenance or any(not isinstance(item, str) or not item.strip() for item in provenance):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame batch provenance is required",
            )
        object.__setattr__(self, "provenance", provenance)

    def validate(self, max_frames: int, min_interval_ms: int) -> None:
        if (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames <= 0
            or isinstance(min_interval_ms, bool)
            or not isinstance(min_interval_ms, int)
            or min_interval_ms < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame strategy limits are invalid",
                details={"reason_code": "frame_strategy_invalid"},
            )
        reasons: list[str] = []
        if len(self.selections) > max_frames:
            reasons.append("max_frames_exceeded")
        timestamps = tuple(item.timestamp_ms for item in self.selections)
        if timestamps != tuple(sorted(timestamps)) or len(timestamps) != len(set(timestamps)):
            reasons.append("timestamps_not_strictly_monotonic")
        if any(
            right - left < min_interval_ms
            for left, right in zip(timestamps, timestamps[1:])
        ):
            reasons.append("min_interval_violated")
        if any(
            selection.strategy_name != self.effective_strategy_name
            or selection.strategy_version != self.strategy_version
            or not selection.provenance
            for selection in self.selections
        ):
            reasons.append("strategy_provenance_mismatch")
        if reasons:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame strategy output failed closed validation",
                details={
                    "reason_code": "frame_strategy_invalid",
                    "validation_reasons": tuple(reasons),
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


class FrameStrategy(Protocol):
    def extract(
        self,
        segment: AnalysisWindow,
        snapshot: ProcessingPolicySnapshot,
        scan_manifest: ScanManifest,
    ) -> FrameSelectionBatch: ...


class SegmentFrameDecoder(Protocol):
    def decode(self, segment: AnalysisWindow) -> Iterable[DecodedFrame]: ...


class SyntheticFrameDecoder:
    def __init__(self, frames: Sequence[DecodedFrame]) -> None:
        self._frames = tuple(frames)
        self.decode_count = 0
        self._decoded_window_ids: list[str] = []

    @property
    def decoded_window_ids(self) -> tuple[str, ...]:
        return tuple(self._decoded_window_ids)

    def decode(self, segment: AnalysisWindow) -> Iterable[DecodedFrame]:
        self.decode_count += 1
        self._decoded_window_ids.append(segment.analysis_window_id)
        return tuple(
            frame
            for frame in self._frames
            if segment.span.start_ms <= frame.timestamp_ms < segment.span.end_ms
        )


FRAME_SCHEMA_DIGEST = sha256_digest(
    {
        "version": FRAME_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (DecodedFrame, FrameSelection, DiscardedFrame, FrameSelectionBatch)
        },
        "sources": tuple(source.value for source in FrameSource),
    }
)


__all__ = [
    "DecodedFrame",
    "DiscardedFrame",
    "FRAME_SCHEMA_DIGEST",
    "FRAME_SCHEMA_VERSION",
    "FrameSelection",
    "FrameSelectionBatch",
    "FrameSource",
    "FrameStrategy",
    "SegmentFrameDecoder",
    "SyntheticFrameDecoder",
]
