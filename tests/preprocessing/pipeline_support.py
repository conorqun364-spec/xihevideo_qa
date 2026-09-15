from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import Callable

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.frames.contracts import (
    FrameSelection,
    FrameSelectionBatch,
    FrameSource,
)
from xihevideo_causal_qa.frames.fps_change_strategy import fps_change_profile_hash
from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    ScanManifest,
    ScanStatus,
)
from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingPipeline
from xihevideo_causal_qa.preprocessing.segment_planner import plan_segments
from xihevideo_causal_qa.preprocessing.shard_planner import (
    build_analysis_windows,
    materialize_shards,
)
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import (
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
)
from xihevideo_causal_qa.storage.preprocessing_repository import (
    PreprocessingRepository,
)
from tests.preprocessing.test_scan_manifest import make_manifest, make_policy, make_revision


class FakeScanner:
    def __init__(self, manifest: ScanManifest, order: list[str]) -> None:
        self.manifest = manifest
        self.order = order
        self.call_count = 0

    def __call__(
        self,
        revision: OriginalVideoRevision,
        snapshot: ProcessingPolicySnapshot,
    ) -> ScanManifest:
        self.call_count += 1
        self.order.append("scan")
        return self.manifest


class FakeFrameStrategy:
    def __init__(
        self,
        order: list[str],
        *,
        fail_ordinals: set[int] | None = None,
    ) -> None:
        self.order = order
        self.fail_ordinals = set(fail_ordinals or ())
        self.calls: list[int] = []

    def extract(self, segment, snapshot, scan_manifest):
        ordinal = int(segment.shard_id.rsplit("-", 1)[-1])
        self.calls.append(ordinal)
        self.order.append(f"frame:{ordinal}")
        if ordinal in self.fail_ordinals:
            raise RuntimeError(f"shard {ordinal} failed")
        timestamp_ms = segment.span.start_ms
        profile_hash = fps_change_profile_hash(snapshot)
        checkpoint_identity = sha256_digest(
            {
                "window": segment.analysis_window_id,
                "profile": profile_hash,
            }
        )
        selection = FrameSelection(
            frame_id=(
                "frame-"
                + sha256_digest(
                    {
                        "window": segment.analysis_window_id,
                        "profile": profile_hash,
                        "timestamp_ms": timestamp_ms,
                    }
                ).split(":", 1)[1][:24]
            ),
            timestamp_ms=timestamp_ms,
            pts=timestamp_ms * 90,
            strategy_name=str(snapshot.settings["frame_sampling_method"]),
            strategy_version="fake-v1",
            source=FrameSource.BASE,
            quality_state="usable",
            score=0.0,
            frame_motion_score=0.0,
            provenance=(f"window:{segment.analysis_window_id}",),
        )
        return FrameSelectionBatch(
            frame_selection_batch_id=(
                "batch-"
                + sha256_digest(
                    {"window": segment.analysis_window_id, "profile": profile_hash}
                ).split(":", 1)[1][:24]
            ),
            analysis_window_id=segment.analysis_window_id,
            requested_strategy_name=str(snapshot.settings["frame_sampling_method"]),
            effective_strategy_name=str(snapshot.settings["frame_sampling_method"]),
            strategy_version="fake-v1",
            strategy_profile_hash=profile_hash,
            selections=(selection,),
            discarded=(),
            status="succeeded",
            fallback_reason=None,
            checkpoint_identity=checkpoint_identity,
            provenance=("strategy:fake-v1",),
        )


def partial_manifest() -> ScanManifest:
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

    return replace(
        make_manifest(),
        coverage_ranges=(GlobalTimeSpan(0, 2_000), GlobalTimeSpan(3_000, 6_000)),
        gap_ranges=(GlobalTimeSpan(2_000, 3_000),),
        status=ScanStatus.PARTIAL,
        degraded_reasons=("decoder_gap",),
    )


def seed_scope(
    connection: sqlite3.Connection,
    revision: OriginalVideoRevision,
    snapshots: tuple[ProcessingPolicySnapshot, ...],
) -> None:
    MigrationRunner().apply(connection)
    for snapshot in snapshots:
        connection.execute(
            "INSERT INTO processing_policy_snapshots("
            "policy_snapshot_id, policy_version, settings_json, config_hash, "
            "sampling_profile_hash, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?)",
            (
                snapshot.policy_snapshot_id,
                snapshot.policy_version,
                canonical_json(snapshot.settings),
                snapshot.config_hash,
                snapshot.sampling_profile_hash,
                "2026-09-14T00:00:00+00:00",
            ),
        )
    connection.execute(
        "INSERT INTO original_videos("
        "tenant_id, organization_id, video_id, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?)",
        ("tenant-1", "org-1", revision.video_id, "created", "created"),
    )
    first = snapshots[0]
    connection.execute(
        "INSERT INTO original_video_revisions("
        "revision_id, tenant_id, organization_id, video_id, source_checksum, "
        "storage_checksum, media_fingerprint, timeline_version, "
        "policy_snapshot_id, policy_config_hash, sampling_profile_hash, "
        "storage_key, duration_ms, source_timebase, status, provenance_json, "
        "created_at, status_updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            revision.revision_id,
            "tenant-1",
            "org-1",
            revision.video_id,
            revision.source_checksum,
            revision.source_checksum,
            revision.media_fingerprint,
            revision.timeline_version,
            first.policy_snapshot_id,
            first.config_hash,
            first.sampling_profile_hash,
            "original/video-1.mp4",
            6_000,
            "1/90000",
            "staged",
            canonical_json(revision.provenance),
            "created",
            "created",
        ),
    )
    connection.commit()


def make_pipeline(
    *,
    manifest: ScanManifest | None = None,
    strategy: FakeFrameStrategy | None = None,
    snapshots: tuple[ProcessingPolicySnapshot, ...] | None = None,
    order: list[str] | None = None,
) -> tuple[
    PreprocessingPipeline,
    PreprocessingRepository,
    FakeScanner,
    FakeFrameStrategy,
    sqlite3.Connection,
    tuple[ProcessingPolicySnapshot, ...],
]:
    execution_order = order if order is not None else []
    revision = make_revision()
    resolved_snapshots = snapshots or (
        make_policy(
            segment_min_duration_ms=1_000,
            segment_target_duration_ms=6_000,
            segment_max_duration_ms=6_000,
            shard_duration_ms=2_000,
            analysis_context_before_ms=0,
            analysis_context_after_ms=0,
        ),
    )
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    seed_scope(connection, revision, resolved_snapshots)
    repository = PreprocessingRepository(connection)
    scanner = FakeScanner(manifest or make_manifest(), execution_order)
    frame_strategy = strategy or FakeFrameStrategy(execution_order)
    registry = FrameStrategyRegistry(
        {"fps_change": frame_strategy, "curvestream": frame_strategy}
    )
    revision_map = {revision.revision_id: revision}
    snapshot_map = {
        snapshot.policy_snapshot_id: snapshot for snapshot in resolved_snapshots
    }

    def segment(manifest_value, snapshot, duration_ms):
        execution_order.append("segment")
        return plan_segments(manifest_value, snapshot, duration_ms)

    def shards(plan, shard_duration_ms):
        execution_order.append("shard")
        materialized = materialize_shards(plan, shard_duration_ms)
        return tuple(
            replace(
                shard,
                processing_shard_id=f"processing-shard-{shard.ordinal}",
                idempotency_key=f"{plan.segment_plan_id}:{shard.ordinal}",
            )
            for shard in materialized
        )

    def windows(shard_values, before, after, duration_ms):
        execution_order.append("window")
        return build_analysis_windows(shard_values, before, after, duration_ms)

    pipeline = PreprocessingPipeline(
        repository=repository,
        revision_loader=revision_map.__getitem__,
        policy_loader=snapshot_map.__getitem__,
        duration_loader=lambda _: 6_000,
        scanner=scanner,
        segment_planner=segment,
        shard_planner=shards,
        window_builder=windows,
        strategy_registry=registry,
    )
    return (
        pipeline,
        repository,
        scanner,
        frame_strategy,
        connection,
        resolved_snapshots,
    )
