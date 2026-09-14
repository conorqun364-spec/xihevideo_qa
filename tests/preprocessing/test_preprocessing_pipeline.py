from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xihevideo_causal_qa.runtime.cancellation import CancellationToken
from tests.preprocessing.pipeline_support import (
    FakeFrameStrategy,
    make_pipeline,
    partial_manifest,
)


def test_pipeline_executes_scan_once_before_segment_and_frame() -> None:
    order: list[str] = []
    pipeline, _, scanner, strategy, _, snapshots = make_pipeline(order=order)

    prepared = pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id)
    result = pipeline.run_preprocessing(prepared)

    assert result.status == "succeeded"
    assert result.readiness.basic_ready
    assert scanner.call_count == 1
    assert strategy.calls == [0, 1, 2]
    assert order == ["scan", "segment", "shard", "window", "frame:0", "frame:1", "frame:2"]


def test_one_failed_shard_does_not_publish_basic_ready() -> None:
    order: list[str] = []
    strategy = FakeFrameStrategy(order, fail_ordinals={1})
    pipeline, _, _, _, _, snapshots = make_pipeline(
        order=order,
        strategy=strategy,
    )

    result = pipeline.run_preprocessing(
        pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id)
    )

    assert result.status == "incomplete"
    assert not result.readiness.basic_ready
    assert result.checkpoint.processed_shard_ordinals == (0,)
    assert "shard_failed:1" in result.readiness.reason_codes


def test_cancel_releases_decoder_and_artifact_leases() -> None:
    pipeline, _, _, _, _, snapshots = make_pipeline()
    released: list[str] = []
    now = datetime.now(timezone.utc)
    token = CancellationToken.root(
        run_id="preprocess-cancel-1",
        deadline=now + timedelta(minutes=5),
        budget={"provider_calls": 10},
    )
    token.register_resource(
        "decoder-lease",
        lambda: released.append("decoder") or True,
        lease_id="decoder-lease-id",
    )
    token.register_resource(
        "artifact-lease",
        lambda: released.append("artifact") or True,
        lease_id="artifact-lease-id",
    )
    token.request_cancel("user_cancelled")

    result = pipeline.run_preprocessing(
        pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id),
        cancellation_token=token,
    )

    assert result.status == "cancelled"
    assert not result.readiness.basic_ready
    assert released == ["decoder", "artifact"]
    assert token.is_cancelled


def test_cancel_during_shard_uses_cancellation_cleanup_path() -> None:
    order: list[str] = []
    released: list[str] = []
    now = datetime.now(timezone.utc)
    token = CancellationToken.root(
        run_id="preprocess-cancel-during-shard",
        deadline=now + timedelta(minutes=5),
        budget={"provider_calls": 10},
    )
    token.register_resource(
        "decoder-during-shard",
        lambda: released.append("decoder") or True,
        lease_id="decoder-during-shard-lease",
    )

    class CancellingStrategy(FakeFrameStrategy):
        def extract(self, segment, snapshot, scan_manifest):
            token.request_cancel("cancelled_during_shard")
            token.guard_new_work()

    strategy = CancellingStrategy(order)
    pipeline, _, _, _, _, snapshots = make_pipeline(
        order=order,
        strategy=strategy,
    )

    result = pipeline.run_preprocessing(
        pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id),
        cancellation_token=token,
    )

    assert result.status == "cancelled"
    assert released == ["decoder"]
    assert token.is_cancelled


def test_partial_scan_keeps_gap_ranges_visible_in_readiness() -> None:
    pipeline, _, _, _, _, snapshots = make_pipeline(manifest=partial_manifest())

    result = pipeline.run_preprocessing(
        pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id)
    )

    assert result.status == "incomplete"
    assert not result.readiness.basic_ready
    assert [(gap.start_ms, gap.end_ms) for gap in result.readiness.gap_ranges] == [
        (2_000, 3_000)
    ]
    assert "scan_coverage_gap" in result.readiness.reason_codes
