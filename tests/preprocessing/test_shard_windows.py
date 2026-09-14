from __future__ import annotations

from xihevideo_causal_qa.preprocessing.segment_planner import plan_segments
from xihevideo_causal_qa.preprocessing.shard_planner import (
    build_analysis_windows,
    materialize_shards,
)
from tests.preprocessing.test_segment_planner import planner_policy, planning_manifest


def test_processing_shards_are_contiguous_non_overlapping_and_ordered() -> None:
    plan = plan_segments(planning_manifest(), planner_policy(), 90_000)

    shards = materialize_shards(plan, shard_duration_ms=15_000)

    assert [shard.ordinal for shard in shards] == list(range(len(shards)))
    assert shards[0].span.start_ms == 0
    assert shards[-1].span.end_ms == 90_000
    assert all(
        left.span.end_ms == right.span.start_ms
        for left, right in zip(shards, shards[1:])
    )
    assert len({shard.idempotency_key for shard in shards}) == len(shards)


def test_analysis_windows_cross_shard_boundary_with_clamped_context() -> None:
    plan = plan_segments(planning_manifest(), planner_policy(), 90_000)
    shards = materialize_shards(plan, shard_duration_ms=15_000)

    windows = build_analysis_windows(
        shards,
        context_before_ms=3_000,
        context_after_ms=3_000,
        duration_ms=90_000,
    )

    assert (windows[0].span.start_ms, windows[0].span.end_ms) == (0, 18_000)
    assert (windows[1].span.start_ms, windows[1].span.end_ms) == (12_000, 33_000)
    assert windows[0].span.end_ms > windows[1].span.start_ms
    assert windows[-1].span.end_ms == 90_000
    assert all(
        window.span.start_ms <= shard.span.start_ms
        and window.span.end_ms >= shard.span.end_ms
        for window, shard in zip(windows, shards)
    )

