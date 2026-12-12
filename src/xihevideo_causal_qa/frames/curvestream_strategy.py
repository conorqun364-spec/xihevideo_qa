from __future__ import annotations

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.frames.contracts import (
    DiscardedFrame,
    FrameSelection,
    FrameSelectionBatch,
    FrameSource,
    SegmentFrameDecoder,
)
from xihevideo_causal_qa.preprocessing.contracts import AnalysisWindow, ScanManifest
from xihevideo_causal_qa.providers.curvestream_sampler import (
    CURVESTREAM_PROFILE_VERSION,
    CurveState,
    CurveStreamProfile,
    CurveStreamSampler,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot


CURVESTREAM_VERSION = "curvestream-v2"


def curvestream_profile_hash(snapshot: ProcessingPolicySnapshot) -> str:
    return CurveStreamProfile.from_snapshot(snapshot).digest()


def _score(value: float) -> str:
    return format(value, ".12g")


class CurveStreamStrategy:
    def __init__(
        self,
        decoder: SegmentFrameDecoder,
        *,
        sampler: CurveStreamSampler | None = None,
    ) -> None:
        self._decoder = decoder
        self._sampler = sampler or CurveStreamSampler()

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
                "curvestream requires typed window, policy, and scan manifest contracts",
            )
        if snapshot.settings.get("frame_sampling_method") != "curvestream":
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream cannot execute under a different requested strategy",
                details={"reason_code": "frame_strategy_mismatch"},
            )

        profile = CurveStreamProfile.from_snapshot(snapshot)
        profile_hash = profile.digest()
        decoded = tuple(self._decoder.decode(segment))
        decisions = self._sampler.sample(decoded, profile)
        selections: list[FrameSelection] = []
        discarded: list[DiscardedFrame] = []
        for decision in decisions:
            if not decision.retained:
                discarded.append(
                    DiscardedFrame(
                        timestamp_ms=decision.frame.timestamp_ms,
                        pts=decision.frame.pts,
                        source=FrameSource.CURVATURE,
                        reason=decision.discard_reason or "state_discard",
                        score=decision.score,
                    )
                )
                continue
            identity = {
                "analysis_window_id": segment.analysis_window_id,
                "timestamp_ms": decision.frame.timestamp_ms,
                "pts": decision.frame.pts,
                "strategy": "curvestream",
                "strategy_version": CURVESTREAM_VERSION,
                "profile_hash": profile_hash,
            }
            digest = sha256_digest(identity).split(":", 1)[1][:24]
            selections.append(
                FrameSelection(
                    frame_id=f"frame-{digest}",
                    timestamp_ms=decision.frame.timestamp_ms,
                    pts=decision.frame.pts,
                    strategy_name="curvestream",
                    strategy_version=CURVESTREAM_VERSION,
                    source=FrameSource.CURVATURE,
                    quality_state=decision.state.value,
                    score=decision.score,
                    frame_motion_score=decision.motion_score,
                    provenance=(
                        f"decoded:{decision.frame.payload_ref}",
                        f"scan-manifest:{scan_manifest.scan_manifest_id}",
                        f"motion-score:{_score(decision.motion_score)}",
                        f"curvature-score:{_score(decision.curvature_score)}",
                        f"combined-score:{_score(decision.score)}",
                        f"curvestream-state:{decision.state.value}",
                        f"threshold-low:{_score(decision.threshold_low)}",
                        f"threshold-high:{_score(decision.threshold_high)}",
                        f"queue-size:{profile.queue_size}",
                        f"queue-depth:{decision.queue_depth}",
                        f"strategy-profile:{profile_hash}",
                    ),
                )
            )

        checkpoint_identity = sha256_digest(
            {
                "analysis_window_id": segment.analysis_window_id,
                "strategy": "curvestream",
                "profile_hash": profile_hash,
                "scan_manifest_digest": scan_manifest.digest(),
            }
        )
        batch_digest = sha256_digest(
            {
                "analysis_window_id": segment.analysis_window_id,
                "profile_hash": profile_hash,
                "checkpoint_identity": checkpoint_identity,
                "frame_ids": tuple(item.frame_id for item in selections),
            }
        ).split(":", 1)[1][:24]
        batch = FrameSelectionBatch(
            frame_selection_batch_id=f"frame-batch-{batch_digest}",
            analysis_window_id=segment.analysis_window_id,
            requested_strategy_name="curvestream",
            effective_strategy_name="curvestream",
            strategy_version=CURVESTREAM_VERSION,
            strategy_profile_hash=profile_hash,
            selections=tuple(selections),
            discarded=tuple(discarded),
            status="succeeded",
            fallback_reason=None,
            checkpoint_identity=checkpoint_identity,
            provenance=(
                f"frame-strategy:{CURVESTREAM_VERSION}",
                f"profile-version:{CURVESTREAM_PROFILE_VERSION}",
                f"policy:{snapshot.policy_snapshot_id}",
            ),
        )
        batch.validate(
            max_frames=profile.max_frames,
            min_interval_ms=profile.min_interval_ms,
        )
        if any(
            item.state is CurveState.DISCARD and item.retained for item in decisions
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream retained a discarded state",
                details={"reason_code": "frame_strategy_invalid"},
            )
        return batch


__all__ = [
    "CURVESTREAM_VERSION",
    "CurveStreamStrategy",
    "curvestream_profile_hash",
]

