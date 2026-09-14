from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.frames.contracts import (
    DecodedFrame,
    DiscardedFrame,
    FrameSelection,
    FrameSelectionBatch,
    FrameSource,
    SegmentFrameDecoder,
)
from xihevideo_causal_qa.preprocessing.contracts import AnalysisWindow, ScanManifest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot


FPS_CHANGE_VERSION = "fps-change-v1"


@dataclass(frozen=True, slots=True)
class _Candidate:
    frame: DecodedFrame
    source: FrameSource
    score: float


def _positive_int(snapshot: ProcessingPolicySnapshot, name: str, default: int) -> int:
    value = snapshot.settings.get(name, default)
    minimum = 0 if name == "min_interval_ms" else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be an integer greater than or equal to {minimum}",
            details={"reason_code": "frame_strategy_invalid", "field": name},
        )
    return value


def _threshold(snapshot: ProcessingPolicySnapshot, name: str, default: float) -> float:
    value = snapshot.settings.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be numeric",
            details={"reason_code": "frame_strategy_invalid", "field": name},
        )
    return float(value)


def fps_change_profile_hash(snapshot: ProcessingPolicySnapshot) -> str:
    names = (
        "base_fps",
        "max_frames",
        "min_interval_ms",
        "change_threshold",
        "scene_threshold",
        "change_supplement_limit",
    )
    return sha256_digest(
        {
            "strategy": "fps_change",
            "version": FPS_CHANGE_VERSION,
            "settings": {
                name: snapshot.settings.get(name)
                for name in names
                if name in snapshot.settings
            },
        }
    )


class FpsChangeStrategy:
    def __init__(self, decoder: SegmentFrameDecoder) -> None:
        self._decoder = decoder

    def extract(
        self,
        segment: AnalysisWindow,
        snapshot: ProcessingPolicySnapshot,
        scan_manifest: ScanManifest,
    ) -> FrameSelectionBatch:
        if not isinstance(segment, AnalysisWindow) or not isinstance(
            snapshot, ProcessingPolicySnapshot
        ) or not isinstance(scan_manifest, ScanManifest):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "fps_change requires typed window, policy, and scan manifest contracts",
            )
        max_frames = _positive_int(snapshot, "max_frames", 120)
        min_interval_ms = _positive_int(snapshot, "min_interval_ms", 500)
        supplement_limit = _positive_int(snapshot, "change_supplement_limit", max_frames)
        change_threshold = _threshold(snapshot, "change_threshold", 18.0)
        scene_threshold = _threshold(snapshot, "scene_threshold", 0.8)
        profile_hash = fps_change_profile_hash(snapshot)
        decoded = tuple(sorted(self._decoder.decode(segment), key=lambda frame: (frame.timestamp_ms, frame.pts)))

        candidates: list[_Candidate] = []
        discarded: list[DiscardedFrame] = []
        supplement_count = 0
        for frame in decoded:
            if frame.scene_score >= scene_threshold:
                source = FrameSource.SCENE
                score = frame.scene_score
            elif frame.frame_change_score >= change_threshold:
                source = FrameSource.CHANGE
                score = frame.frame_change_score
            elif frame.is_base_sample:
                source = FrameSource.BASE
                score = 0.0
            else:
                continue
            if source is not FrameSource.BASE:
                if supplement_count >= supplement_limit:
                    discarded.append(
                        DiscardedFrame(
                            frame.timestamp_ms,
                            frame.pts,
                            source,
                            "change_supplement_limit",
                            score,
                        )
                    )
                    continue
                supplement_count += 1
            candidates.append(_Candidate(frame, source, score))

        selected: list[FrameSelection] = []
        for candidate in candidates:
            if len(selected) >= max_frames:
                discarded.append(
                    DiscardedFrame(
                        candidate.frame.timestamp_ms,
                        candidate.frame.pts,
                        candidate.source,
                        "max_frames",
                        candidate.score,
                    )
                )
                continue
            if selected and candidate.frame.timestamp_ms - selected[-1].timestamp_ms < min_interval_ms:
                discarded.append(
                    DiscardedFrame(
                        candidate.frame.timestamp_ms,
                        candidate.frame.pts,
                        candidate.source,
                        "min_interval",
                        candidate.score,
                    )
                )
                continue
            identity = {
                "analysis_window_id": segment.analysis_window_id,
                "timestamp_ms": candidate.frame.timestamp_ms,
                "pts": candidate.frame.pts,
                "strategy": "fps_change",
                "strategy_version": FPS_CHANGE_VERSION,
                "profile_hash": profile_hash,
            }
            digest = sha256_digest(identity).split(":", 1)[1][:24]
            selected.append(
                FrameSelection(
                    frame_id=f"frame-{digest}",
                    timestamp_ms=candidate.frame.timestamp_ms,
                    pts=candidate.frame.pts,
                    strategy_name="fps_change",
                    strategy_version=FPS_CHANGE_VERSION,
                    source=candidate.source,
                    quality_state=candidate.frame.quality_state,
                    score=candidate.score,
                    frame_motion_score=candidate.frame.frame_motion_score,
                    provenance=(
                        f"decoded:{candidate.frame.payload_ref}",
                        f"scan-manifest:{scan_manifest.scan_manifest_id}",
                        f"selection-source:{candidate.source.value}",
                    ),
                )
            )
        checkpoint_identity = sha256_digest(
            {
                "analysis_window_id": segment.analysis_window_id,
                "strategy": "fps_change",
                "profile_hash": profile_hash,
                "scan_manifest_digest": scan_manifest.digest(),
            }
        )
        batch_identity = {
            "analysis_window_id": segment.analysis_window_id,
            "profile_hash": profile_hash,
            "checkpoint_identity": checkpoint_identity,
            "frame_ids": tuple(item.frame_id for item in selected),
        }
        batch_digest = sha256_digest(batch_identity).split(":", 1)[1][:24]
        batch = FrameSelectionBatch(
            frame_selection_batch_id=f"frame-batch-{batch_digest}",
            analysis_window_id=segment.analysis_window_id,
            requested_strategy_name="fps_change",
            effective_strategy_name="fps_change",
            strategy_version=FPS_CHANGE_VERSION,
            strategy_profile_hash=profile_hash,
            selections=tuple(selected),
            discarded=tuple(discarded),
            status="succeeded",
            fallback_reason=None,
            checkpoint_identity=checkpoint_identity,
            provenance=(
                f"frame-strategy:{FPS_CHANGE_VERSION}",
                f"policy:{snapshot.policy_snapshot_id}",
            ),
        )
        batch.validate(max_frames=max_frames, min_interval_ms=min_interval_ms)
        return batch


__all__ = ["FPS_CHANGE_VERSION", "FpsChangeStrategy", "fps_change_profile_hash"]
