from __future__ import annotations

from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot
from tests.preprocessing.pipeline_support import FakeFrameStrategy, make_pipeline


def test_resume_skips_committed_shards_without_duplicate_frames() -> None:
    order: list[str] = []
    strategy = FakeFrameStrategy(order, fail_ordinals={2})
    pipeline, repository, scanner, _, _, snapshots = make_pipeline(
        order=order,
        strategy=strategy,
    )
    prepared = pipeline.prepare_video_revision("revision-1", snapshots[0].policy_snapshot_id)

    first = pipeline.run_preprocessing(prepared)
    strategy.fail_ordinals.clear()
    resumed = pipeline.resume_preprocessing(
        prepared.job_id,
        first.checkpoint.checkpoint_id,
    )

    assert first.checkpoint.processed_shard_ordinals == (0, 1)
    assert resumed.status == "succeeded"
    assert resumed.checkpoint.processed_shard_ordinals == (0, 1, 2)
    assert strategy.calls == [0, 1, 2, 2]
    assert scanner.call_count == 1
    assert repository.count_frame_selection_batches() == 3


def test_changed_profile_invalidates_old_checkpoint() -> None:
    original = ProcessingPolicySnapshot.freeze(
        {
            "frame_sampling_method": "fps_change",
            "scan_version": "scan-v1",
            "scan_resolution": "320x180",
            "scan_step_ms": 500,
            "motion_peak_method": "normalized_gray_diff",
            "motion_peak_percentile": 0.95,
            "motion_peak_z_threshold": 3.0,
            "motion_peak_min_distance_seconds": 2,
            "motion_peak_merge_window_seconds": 1,
            "segment_min_duration_ms": 1_000,
            "segment_target_duration_ms": 6_000,
            "segment_max_duration_ms": 6_000,
            "shard_duration_ms": 2_000,
            "analysis_context_before_ms": 0,
            "analysis_context_after_ms": 0,
            "max_frames": 10,
        },
        policy_snapshot_id="policy-original",
    )
    changed = ProcessingPolicySnapshot.freeze(
        {**dict(original.settings), "max_frames": 4},
        policy_snapshot_id="policy-changed",
    )
    order: list[str] = []
    pipeline, _, _, strategy, _, _ = make_pipeline(
        order=order,
        snapshots=(original, changed),
    )
    original_prepared = pipeline.prepare_video_revision("revision-1", "policy-original")
    first = pipeline.run_preprocessing(original_prepared)
    strategy.calls.clear()

    changed_prepared = pipeline.prepare_video_revision("revision-1", "policy-changed")
    rerun = pipeline.run_preprocessing(changed_prepared, resume_from=first.checkpoint)

    assert rerun.status == "succeeded"
    assert strategy.calls == [0, 1, 2]
    assert "checkpoint_invalidated" in rerun.readiness.reason_codes
    assert rerun.checkpoint.policy_hash == changed.config_hash
    assert rerun.checkpoint.checkpoint_id != first.checkpoint.checkpoint_id

