from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.frames.contracts import (
    DecodedFrame,
    FrameSelection,
    FrameSelectionBatch,
    FrameSource,
    SyntheticFrameDecoder,
)
from xihevideo_causal_qa.frames.fps_change_strategy import FpsChangeStrategy
from xihevideo_causal_qa.preprocessing.contracts import AnalysisWindow, ProcessingShard
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from tests.preprocessing.test_scan_manifest import make_manifest, make_policy


def make_window() -> AnalysisWindow:
    shard = ProcessingShard(
        processing_shard_id="shard-frame-1",
        segment_id="segment-frame-1",
        ordinal=0,
        span=GlobalTimeSpan(0, 5_000),
        status="pending",
        checkpoint_ref=None,
        idempotency_key="frame-window-1",
    )
    return AnalysisWindow.from_shard(shard, 0, 0, 5_000)


def frame(
    timestamp_ms: int,
    *,
    base: bool = False,
    change: float = 0.0,
    scene: float = 0.0,
    motion: float = 0.0,
) -> DecodedFrame:
    return DecodedFrame(
        timestamp_ms=timestamp_ms,
        pts=timestamp_ms * 90,
        is_base_sample=base,
        frame_change_score=change,
        scene_score=scene,
        frame_motion_score=motion,
        curvature_score=0.0,
        payload_ref=f"frame:{timestamp_ms}",
        quality_state="usable",
    )


def test_fps_change_keeps_base_and_change_provenance() -> None:
    decoder = SyntheticFrameDecoder(
        (
            frame(0, base=True),
            frame(1_000, change=24.0, motion=0.7),
            frame(2_000, base=True),
            frame(3_000, scene=0.9),
            frame(4_000, base=True),
        )
    )
    strategy = FpsChangeStrategy(decoder)

    batch = strategy.extract(
        make_window(),
        make_policy(
            max_frames=10,
            min_interval_ms=500,
            change_threshold=18.0,
            scene_threshold=0.8,
            change_supplement_limit=4,
        ),
        make_manifest(),
    )

    assert [selection.source for selection in batch.selections] == [
        FrameSource.BASE,
        FrameSource.CHANGE,
        FrameSource.BASE,
        FrameSource.SCENE,
        FrameSource.BASE,
    ]
    assert batch.selections[1].frame_motion_score == 0.7
    assert all(selection.strategy_name == "fps_change" for selection in batch.selections)
    assert all(selection.provenance for selection in batch.selections)


def test_fps_change_enforces_min_interval_and_max_frames() -> None:
    decoder = SyntheticFrameDecoder(
        tuple(
            frame(
                timestamp_ms,
                base=timestamp_ms % 1_000 == 0,
                change=30.0 if timestamp_ms % 1_000 else 0.0,
                motion=timestamp_ms / 10_000,
            )
            for timestamp_ms in range(0, 5_000, 250)
        )
    )

    batch = FpsChangeStrategy(decoder).extract(
        make_window(),
        make_policy(
            max_frames=4,
            min_interval_ms=750,
            change_threshold=18.0,
            scene_threshold=0.8,
            change_supplement_limit=20,
        ),
        make_manifest(),
    )

    assert len(batch.selections) == 4
    assert all(
        right.timestamp_ms - left.timestamp_ms >= 750
        for left, right in zip(batch.selections, batch.selections[1:])
    )
    assert {item.reason for item in batch.discarded} >= {
        "min_interval",
        "max_frames",
    }


def test_fps_change_does_not_invoke_full_scan() -> None:
    decoder = SyntheticFrameDecoder((frame(0, base=True), frame(1_000, base=True)))
    manifest = make_manifest()

    FpsChangeStrategy(decoder).extract(
        make_window(),
        make_policy(max_frames=5, min_interval_ms=100),
        manifest,
    )

    assert decoder.decode_count == 1
    assert decoder.decoded_window_ids == (make_window().analysis_window_id,)


def test_profile_change_changes_frame_batch_and_checkpoint_identity() -> None:
    frames = (frame(0, base=True), frame(1_000, base=True))
    first = FpsChangeStrategy(SyntheticFrameDecoder(frames)).extract(
        make_window(),
        make_policy(max_frames=5, min_interval_ms=100, change_threshold=18.0),
        make_manifest(),
    )
    changed = FpsChangeStrategy(SyntheticFrameDecoder(frames)).extract(
        make_window(),
        make_policy(max_frames=5, min_interval_ms=100, change_threshold=24.0),
        make_manifest(),
    )

    assert first.strategy_profile_hash != changed.strategy_profile_hash
    assert first.frame_selection_batch_id != changed.frame_selection_batch_id
    assert first.checkpoint_identity != changed.checkpoint_identity
    assert {item.frame_id for item in first.selections}.isdisjoint(
        item.frame_id for item in changed.selections
    )


def test_invalid_strategy_output_fails_closed() -> None:
    selection = FrameSelection(
        frame_id="frame-invalid",
        timestamp_ms=1_000,
        pts=90_000,
        strategy_name="fps_change",
        strategy_version="fps-change-v1",
        source=FrameSource.BASE,
        quality_state="usable",
        score=0.0,
        frame_motion_score=0.0,
        provenance=("decoder:test",),
    )
    batch = FrameSelectionBatch(
        frame_selection_batch_id="batch-invalid",
        analysis_window_id="window-invalid",
        requested_strategy_name="fps_change",
        effective_strategy_name="fps_change",
        strategy_version="fps-change-v1",
        strategy_profile_hash="sha256:profile",
        selections=(selection, replace(selection, frame_id="frame-invalid-2", timestamp_ms=900)),
        discarded=(),
        status="succeeded",
        fallback_reason=None,
        checkpoint_identity="checkpoint-invalid",
        provenance=("strategy:test",),
    )

    with pytest.raises(ContractError) as exc_info:
        batch.validate(max_frames=10, min_interval_ms=100)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["reason_code"] == "frame_strategy_invalid"
