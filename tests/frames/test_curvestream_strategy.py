from __future__ import annotations

from xihevideo_causal_qa.frames.contracts import (
    DecodedFrame,
    FrameSource,
    SyntheticFrameDecoder,
)
from xihevideo_causal_qa.frames.curvestream_strategy import CurveStreamStrategy
from xihevideo_causal_qa.preprocessing.contracts import AnalysisWindow, ProcessingShard
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from tests.preprocessing.test_scan_manifest import make_manifest, make_policy


def make_window() -> AnalysisWindow:
    shard = ProcessingShard(
        processing_shard_id="shard-curvestream-1",
        segment_id="segment-curvestream-1",
        ordinal=0,
        span=GlobalTimeSpan(0, 6_000),
        status="pending",
        checkpoint_ref=None,
        idempotency_key="curvestream-window-1",
    )
    return AnalysisWindow.from_shard(shard, 0, 0, 6_000)


def frame(timestamp_ms: int, *, motion: float, curvature: float) -> DecodedFrame:
    return DecodedFrame(
        timestamp_ms=timestamp_ms,
        pts=timestamp_ms * 90,
        is_base_sample=True,
        frame_change_score=motion,
        scene_score=0.0,
        frame_motion_score=motion,
        curvature_score=curvature,
        payload_ref=f"curvestream-frame:{timestamp_ms}",
        quality_state="usable",
    )


def policy(**overrides: object):
    settings: dict[str, object] = {
        "frame_sampling_method": "curvestream",
        "curvestream_queue_size": 4,
        "curvestream_max_frames": 10,
        "curvestream_lambda_curvature": 0.5,
        "curvestream_gamma": 0.8,
        "curvestream_k_transition": -1.0,
        "curvestream_k_key": -0.5,
        "min_interval_ms": 0,
    }
    settings.update(overrides)
    return make_policy(**settings)


def decoded_frames() -> tuple[DecodedFrame, ...]:
    return tuple(
        frame(timestamp_ms, motion=0.2 + index * 0.1, curvature=0.1 + index * 0.05)
        for index, timestamp_ms in enumerate(range(0, 6_000, 1_000))
    )


def test_curvestream_queue_size_changes_decision_stream() -> None:
    small = CurveStreamStrategy(SyntheticFrameDecoder(decoded_frames())).extract(
        make_window(),
        policy(curvestream_queue_size=2),
        make_manifest(),
    )
    large = CurveStreamStrategy(SyntheticFrameDecoder(decoded_frames())).extract(
        make_window(),
        policy(curvestream_queue_size=4),
        make_manifest(),
    )

    assert [item.timestamp_ms for item in small.selections] == [4_000, 5_000]
    assert [item.timestamp_ms for item in large.selections] == [2_000, 3_000, 4_000, 5_000]
    assert {item.reason for item in small.discarded} >= {"queue_evicted"}
    assert small.strategy_profile_hash != large.strategy_profile_hash


def test_curvestream_max_frames_is_hard_cap() -> None:
    batch = CurveStreamStrategy(SyntheticFrameDecoder(decoded_frames())).extract(
        make_window(),
        policy(curvestream_queue_size=6, curvestream_max_frames=3),
        make_manifest(),
    )

    assert len(batch.selections) == 3
    assert [item.timestamp_ms for item in batch.selections] == [3_000, 4_000, 5_000]
    assert {item.reason for item in batch.discarded} >= {"max_frames"}


def test_curvestream_scores_and_states_are_persisted() -> None:
    batch = CurveStreamStrategy(SyntheticFrameDecoder(decoded_frames())).extract(
        make_window(),
        policy(),
        make_manifest(),
    )

    assert batch.effective_strategy_name == "curvestream"
    assert batch.requested_strategy_name == "curvestream"
    assert all(item.source is FrameSource.CURVATURE for item in batch.selections)
    assert all(item.quality_state in {"clear", "blurred"} for item in batch.selections)
    assert all(item.score >= item.frame_motion_score for item in batch.selections)
    for selection in batch.selections:
        assert any(value.startswith("motion-score:") for value in selection.provenance)
        assert any(value.startswith("curvature-score:") for value in selection.provenance)
        assert any(value.startswith("curvestream-state:") for value in selection.provenance)
        assert any(value.startswith("threshold-low:") for value in selection.provenance)
        assert any(value.startswith("threshold-high:") for value in selection.provenance)
        assert f"strategy-profile:{batch.strategy_profile_hash}" in selection.provenance
