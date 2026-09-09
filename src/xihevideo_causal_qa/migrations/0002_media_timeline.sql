CREATE TABLE IF NOT EXISTS processing_policy_snapshots (
    policy_snapshot_id TEXT PRIMARY KEY,
    policy_version TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    sampling_profile_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_policy_snapshot_config
    ON processing_policy_snapshots(config_hash, sampling_profile_hash);

CREATE TABLE IF NOT EXISTS original_videos (
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    active_original_revision_id TEXT,
    expected_previous_revision_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, organization_id, video_id),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        active_original_revision_id
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        expected_previous_revision_id
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id
    )
);

CREATE TABLE IF NOT EXISTS original_video_revisions (
    revision_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    storage_checksum TEXT NOT NULL,
    media_fingerprint TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    policy_snapshot_id TEXT NOT NULL,
    policy_config_hash TEXT NOT NULL,
    sampling_profile_hash TEXT NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
    source_timebase TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('staged', 'active', 'stale', 'invalid')),
    stale_reason_code TEXT,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status_updated_at TEXT NOT NULL,
    UNIQUE (tenant_id, organization_id, video_id, source_checksum),
    UNIQUE (tenant_id, organization_id, video_id, revision_id),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    ),
    FOREIGN KEY (tenant_id, organization_id, video_id)
        REFERENCES original_videos(tenant_id, organization_id, video_id),
    FOREIGN KEY (policy_snapshot_id)
        REFERENCES processing_policy_snapshots(policy_snapshot_id)
);

CREATE INDEX IF NOT EXISTS idx_original_revision_lookup
    ON original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    );

CREATE INDEX IF NOT EXISTS idx_original_revision_status
    ON original_video_revisions(tenant_id, organization_id, video_id, status);

CREATE TABLE IF NOT EXISTS media_revision_publications (
    publication_id TEXT PRIMARY KEY,
    publication_sequence INTEGER NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    expected_previous_revision_id TEXT,
    previous_revision_id TEXT,
    active_revision_id TEXT NOT NULL,
    published_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id, organization_id, video_id)
        REFERENCES original_videos(tenant_id, organization_id, video_id),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        expected_previous_revision_id
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id
    ),
    FOREIGN KEY (tenant_id, organization_id, video_id, previous_revision_id)
        REFERENCES original_video_revisions(
            tenant_id,
            organization_id,
            video_id,
            revision_id
        ),
    FOREIGN KEY (tenant_id, organization_id, video_id, active_revision_id)
        REFERENCES original_video_revisions(
            tenant_id,
            organization_id,
            video_id,
            revision_id
        )
);

CREATE INDEX IF NOT EXISTS idx_media_publication_lineage
    ON media_revision_publications(
        tenant_id,
        organization_id,
        video_id,
        publication_sequence
    );

CREATE TABLE IF NOT EXISTS physical_artifacts (
    artifact_id TEXT PRIMARY KEY,
    artifact_kind TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    content_digest TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    media_type TEXT NOT NULL,
    source_refs_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    ref_count INTEGER NOT NULL DEFAULT 0 CHECK (ref_count >= 0),
    retention_until TEXT,
    cleanup_status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status_updated_at TEXT NOT NULL,
    UNIQUE (tenant_id, organization_id, video_id, artifact_id),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        artifact_id
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    )
);

CREATE INDEX IF NOT EXISTS idx_physical_artifact_cleanup
    ON physical_artifacts(cleanup_status, retention_until, ref_count);

CREATE TABLE IF NOT EXISTS physical_segments (
    physical_segment_id TEXT PRIMARY KEY,
    artifact_id TEXT,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    analysis_window_id TEXT,
    processing_shard_id TEXT,
    policy_snapshot_id TEXT NOT NULL,
    plan_version TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    requested_start_ms INTEGER NOT NULL,
    requested_end_ms INTEGER NOT NULL,
    actual_first_pts_ms INTEGER,
    actual_last_pts_ms INTEGER,
    timeline_origin_ms INTEGER,
    source_timebase TEXT NOT NULL,
    timestamp_mapping_version TEXT NOT NULL,
    content_hash TEXT,
    ref_count INTEGER NOT NULL DEFAULT 0 CHECK (ref_count >= 0),
    expires_at TEXT,
    cache_status TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status_updated_at TEXT NOT NULL,
    CHECK (requested_end_ms > requested_start_ms),
    CHECK (
        actual_first_pts_ms IS NULL
        OR actual_last_pts_ms IS NULL
        OR actual_last_pts_ms >= actual_first_pts_ms
    ),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        policy_snapshot_id,
        plan_version,
        requested_start_ms,
        requested_end_ms,
        timestamp_mapping_version
    ),
    UNIQUE (tenant_id, organization_id, video_id, physical_segment_id),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        physical_segment_id
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        artifact_id
    ) REFERENCES physical_artifacts(
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        artifact_id
    ),
    FOREIGN KEY (policy_snapshot_id)
        REFERENCES processing_policy_snapshots(policy_snapshot_id),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    )
);

CREATE INDEX IF NOT EXISTS idx_physical_segment_cache
    ON physical_segments(cache_status, expires_at, ref_count);

CREATE TABLE IF NOT EXISTS analysis_window_mappings (
    analysis_window_mapping_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    physical_segment_id TEXT,
    analysis_window_id TEXT NOT NULL,
    local_start_ms INTEGER NOT NULL,
    local_end_ms INTEGER NOT NULL,
    global_start_ms INTEGER NOT NULL,
    global_end_ms INTEGER NOT NULL,
    timeline_origin_ms INTEGER NOT NULL,
    source_checksum TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    source_timebase TEXT NOT NULL,
    timestamp_mapping_version TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (local_start_ms >= 0 AND local_end_ms > local_start_ms),
    CHECK (global_start_ms >= 0 AND global_end_ms > global_start_ms),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        analysis_window_id,
        timestamp_mapping_version
    ),
    UNIQUE (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        analysis_window_id,
        timestamp_mapping_version
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        physical_segment_id
    ) REFERENCES physical_segments(
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        physical_segment_id
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    )
);

CREATE INDEX IF NOT EXISTS idx_analysis_window_global_range
    ON analysis_window_mappings(
        original_video_revision_id,
        global_start_ms,
        global_end_ms
    );

CREATE TABLE IF NOT EXISTS original_pts_mappings (
    pts_mapping_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    physical_segment_id TEXT,
    analysis_window_id TEXT,
    local_pts INTEGER NOT NULL,
    local_timebase TEXT NOT NULL,
    original_pts INTEGER NOT NULL,
    source_timebase TEXT NOT NULL,
    local_ms INTEGER NOT NULL,
    global_ms INTEGER NOT NULL,
    requested_start_ms INTEGER NOT NULL,
    actual_first_decode_pts_ms INTEGER NOT NULL,
    mapping_error_ms INTEGER NOT NULL,
    timestamp_mapping_version TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        physical_segment_id
    ) REFERENCES physical_segments(
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        physical_segment_id
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        analysis_window_id,
        timestamp_mapping_version
    ) REFERENCES analysis_window_mappings(
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        analysis_window_id,
        timestamp_mapping_version
    ),
    FOREIGN KEY (
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version
    ) REFERENCES original_video_revisions(
        tenant_id,
        organization_id,
        video_id,
        revision_id,
        source_checksum,
        timeline_version
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_original_pts_analysis_window
    ON original_pts_mappings(
        tenant_id,
        organization_id,
        video_id,
        original_video_revision_id,
        source_checksum,
        timeline_version,
        analysis_window_id,
        local_pts,
        timestamp_mapping_version
    )
    WHERE analysis_window_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_original_pts_global_lookup
    ON original_pts_mappings(
        original_video_revision_id,
        timestamp_mapping_version,
        global_ms
    );

CREATE TABLE IF NOT EXISTS artifact_leases (
    lease_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    released_at TEXT,
    FOREIGN KEY (tenant_id, organization_id, video_id, artifact_id)
        REFERENCES physical_artifacts(
            tenant_id,
            organization_id,
            video_id,
            artifact_id
        )
);

CREATE INDEX IF NOT EXISTS idx_artifact_lease_activity
    ON artifact_leases(
        tenant_id,
        organization_id,
        video_id,
        artifact_id,
        expires_at,
        released_at
    );

CREATE TABLE IF NOT EXISTS active_artifact_references (
    reference_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    organization_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    reference_type TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    released_at TEXT,
    FOREIGN KEY (tenant_id, organization_id, video_id, artifact_id)
        REFERENCES physical_artifacts(
            tenant_id,
            organization_id,
            video_id,
            artifact_id
        )
);

CREATE INDEX IF NOT EXISTS idx_active_artifact_reference
    ON active_artifact_references(
        tenant_id,
        organization_id,
        video_id,
        artifact_id,
        reference_type,
        released_at
    );

CREATE TRIGGER IF NOT EXISTS trg_policy_snapshots_immutable_update
BEFORE UPDATE ON processing_policy_snapshots
BEGIN
    SELECT RAISE(ABORT, 'processing policy snapshots are immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_policy_snapshots_immutable_delete
BEFORE DELETE ON processing_policy_snapshots
BEGIN
    SELECT RAISE(ABORT, 'processing policy snapshots are immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_original_revision_immutable_update
BEFORE UPDATE OF
    revision_id,
    tenant_id,
    organization_id,
    video_id,
    source_checksum,
    storage_checksum,
    media_fingerprint,
    timeline_version,
    policy_snapshot_id,
    policy_config_hash,
    sampling_profile_hash,
    storage_key,
    duration_ms,
    source_timebase,
    provenance_json,
    created_at
ON original_video_revisions
BEGIN
    SELECT RAISE(ABORT, 'original video revision identity is immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_original_revision_immutable_delete
BEFORE DELETE ON original_video_revisions
BEGIN
    SELECT RAISE(ABORT, 'original video revisions preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_media_publication_append_only_update
BEFORE UPDATE ON media_revision_publications
BEGIN
    SELECT RAISE(ABORT, 'media revision publication lineage is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_media_publication_append_only_delete
BEFORE DELETE ON media_revision_publications
BEGIN
    SELECT RAISE(ABORT, 'media revision publication lineage is append-only');
END;
