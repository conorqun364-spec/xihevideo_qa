CREATE TABLE IF NOT EXISTS preprocessing_scan_manifests (
    scan_manifest_id TEXT PRIMARY KEY,
    original_video_revision_id TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    scan_version TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('succeeded', 'partial', 'failed')),
    manifest_digest TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (original_video_revision_id, scan_version, config_hash),
    FOREIGN KEY (original_video_revision_id)
        REFERENCES original_video_revisions(revision_id)
);

CREATE INDEX IF NOT EXISTS idx_preprocessing_scan_revision
    ON preprocessing_scan_manifests(
        original_video_revision_id,
        source_checksum,
        timeline_version,
        status
    );

CREATE TABLE IF NOT EXISTS preprocessing_motion_peak_groups (
    peak_group_id TEXT PRIMARY KEY,
    scan_manifest_id TEXT NOT NULL,
    representative_timestamp_ms INTEGER NOT NULL CHECK (representative_timestamp_ms >= 0),
    scan_motion_score REAL NOT NULL CHECK (scan_motion_score >= 0),
    payload_json TEXT NOT NULL,
    FOREIGN KEY (scan_manifest_id)
        REFERENCES preprocessing_scan_manifests(scan_manifest_id)
);

CREATE INDEX IF NOT EXISTS idx_preprocessing_peak_manifest
    ON preprocessing_motion_peak_groups(scan_manifest_id, representative_timestamp_ms);

CREATE TABLE IF NOT EXISTS preprocessing_segment_plans (
    segment_plan_id TEXT PRIMARY KEY,
    original_video_revision_id TEXT NOT NULL,
    scan_manifest_id TEXT NOT NULL,
    plan_version TEXT NOT NULL,
    plan_digest TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (original_video_revision_id, scan_manifest_id, plan_version),
    FOREIGN KEY (scan_manifest_id)
        REFERENCES preprocessing_scan_manifests(scan_manifest_id),
    FOREIGN KEY (original_video_revision_id)
        REFERENCES original_video_revisions(revision_id)
);

CREATE TABLE IF NOT EXISTS preprocessing_segments (
    segment_id TEXT PRIMARY KEY,
    segment_plan_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
    payload_json TEXT NOT NULL,
    UNIQUE (segment_plan_id, ordinal),
    FOREIGN KEY (segment_plan_id)
        REFERENCES preprocessing_segment_plans(segment_plan_id)
);

CREATE TABLE IF NOT EXISTS processing_shards (
    processing_shard_id TEXT PRIMARY KEY,
    segment_plan_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
    status TEXT NOT NULL,
    checkpoint_ref TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    UNIQUE (segment_plan_id, ordinal),
    FOREIGN KEY (segment_plan_id)
        REFERENCES preprocessing_segment_plans(segment_plan_id),
    FOREIGN KEY (segment_id)
        REFERENCES preprocessing_segments(segment_id)
);

CREATE TABLE IF NOT EXISTS analysis_windows (
    analysis_window_id TEXT PRIMARY KEY,
    processing_shard_id TEXT NOT NULL,
    start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
    context_before_ms INTEGER NOT NULL CHECK (context_before_ms >= 0),
    context_after_ms INTEGER NOT NULL CHECK (context_after_ms >= 0),
    mapping_status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE (processing_shard_id, start_ms, end_ms),
    FOREIGN KEY (processing_shard_id)
        REFERENCES processing_shards(processing_shard_id)
);

CREATE TABLE IF NOT EXISTS frame_selection_batches (
    frame_selection_batch_id TEXT PRIMARY KEY,
    analysis_window_id TEXT NOT NULL,
    requested_strategy_name TEXT NOT NULL,
    effective_strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    strategy_profile_hash TEXT NOT NULL,
    checkpoint_identity TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (analysis_window_id, strategy_profile_hash, checkpoint_identity),
    FOREIGN KEY (analysis_window_id)
        REFERENCES analysis_windows(analysis_window_id)
);

CREATE TABLE IF NOT EXISTS frame_selections (
    frame_id TEXT PRIMARY KEY,
    frame_selection_batch_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL CHECK (timestamp_ms >= 0),
    pts INTEGER NOT NULL,
    source TEXT NOT NULL,
    quality_state TEXT NOT NULL,
    score REAL NOT NULL,
    frame_motion_score REAL NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE (frame_selection_batch_id, timestamp_ms, pts),
    FOREIGN KEY (frame_selection_batch_id)
        REFERENCES frame_selection_batches(frame_selection_batch_id)
);

CREATE TABLE IF NOT EXISTS preprocessing_jobs (
    job_id TEXT PRIMARY KEY,
    original_video_revision_id TEXT NOT NULL,
    policy_snapshot_id TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    basic_ready INTEGER NOT NULL CHECK (basic_ready IN (0, 1)),
    stage_status_json TEXT NOT NULL,
    gap_ranges_json TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (original_video_revision_id)
        REFERENCES original_video_revisions(revision_id),
    FOREIGN KEY (policy_snapshot_id)
        REFERENCES processing_policy_snapshots(policy_snapshot_id)
);

CREATE TABLE IF NOT EXISTS preprocessing_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    manifest_digest TEXT NOT NULL,
    plan_digest TEXT NOT NULL,
    stage TEXT NOT NULL,
    processed_shard_ordinals_json TEXT NOT NULL,
    strategy_hash TEXT NOT NULL,
    attempt INTEGER NOT NULL CHECK (attempt >= 0),
    artifact_refs_json TEXT NOT NULL,
    checkpoint_digest TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    UNIQUE (job_id, stage, checkpoint_digest),
    FOREIGN KEY (job_id) REFERENCES preprocessing_jobs(job_id),
    FOREIGN KEY (original_video_revision_id)
        REFERENCES original_video_revisions(revision_id)
);

CREATE TRIGGER IF NOT EXISTS trg_scan_manifests_append_only_update
BEFORE UPDATE ON preprocessing_scan_manifests
BEGIN
    SELECT RAISE(ABORT, 'scan manifests are immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_scan_manifests_append_only_delete
BEFORE DELETE ON preprocessing_scan_manifests
BEGIN
    SELECT RAISE(ABORT, 'scan manifests preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_segment_plans_append_only_update
BEFORE UPDATE ON preprocessing_segment_plans
BEGIN
    SELECT RAISE(ABORT, 'segment plans are immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_segment_plans_append_only_delete
BEFORE DELETE ON preprocessing_segment_plans
BEGIN
    SELECT RAISE(ABORT, 'segment plans preserve lineage');
END;
