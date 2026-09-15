-- Phase 3C owns the occurrence/evidence schema. References to media,
-- preprocessing, and runtime identifiers remain scalar lineage fields here;
-- their owning migrations use composite keys that are not safe to recreate.

CREATE TABLE IF NOT EXISTS action_observations (
    observation_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    processing_shard_id TEXT NOT NULL,
    analysis_window_id TEXT NOT NULL,
    physical_segment_id TEXT,
    action_type TEXT NOT NULL,
    normalized_action_type TEXT NOT NULL,
    action_phase TEXT NOT NULL CHECK (
        action_phase IN ('onset', 'ongoing', 'offset', 'terminal', 'opposite', 'unknown')
    ),
    -- The unsuffixed columns retain the architecture DDL names.  The *_json
    -- columns below are the repository's canonical serialized projections;
    -- the legacy columns remain nullable-by-default compatibility surfaces.
    subject_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(subject_refs)) > 0),
    object_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(object_refs)) > 0),
    track_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(track_refs)) > 0),
    subject_refs_json TEXT NOT NULL CHECK (length(trim(subject_refs_json)) > 0),
    object_refs_json TEXT NOT NULL CHECK (length(trim(object_refs_json)) > 0),
    track_refs_json TEXT NOT NULL CHECK (length(trim(track_refs_json)) > 0),
    local_start_ms INTEGER NOT NULL,
    local_end_ms INTEGER NOT NULL,
    global_start_ms INTEGER NOT NULL,
    global_end_ms INTEGER NOT NULL,
    requested_start_ms INTEGER NOT NULL,
    requested_end_ms INTEGER NOT NULL,
    actual_first_pts_ms INTEGER,
    actual_last_pts_ms INTEGER,
    timeline_origin_ms INTEGER NOT NULL,
    source_timebase TEXT NOT NULL,
    boundary_precision TEXT NOT NULL CHECK (boundary_precision = 'coarse'),
    confidence REAL,
    source_model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source_schema_version TEXT NOT NULL,
    evidence_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(evidence_refs)) > 0),
    root_evidence_family_ids TEXT NOT NULL DEFAULT '[]' CHECK (
        length(trim(root_evidence_family_ids)) > 0
    ),
    evidence_refs_json TEXT NOT NULL CHECK (length(trim(evidence_refs_json)) > 0),
    root_evidence_family_ids_json TEXT NOT NULL CHECK (
        length(trim(root_evidence_family_ids_json)) > 0
    ),
    timeline_version TEXT NOT NULL,
    timestamp_mapping_version TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('observed', 'unresolved', 'stale', 'invalid')
    ),
    visibility_scope TEXT NOT NULL CHECK (
        visibility_scope IN ('base_revision', 'query_overlay')
    ),
    run_id TEXT,
    input_fingerprint TEXT,
    mapping_error_ms REAL NOT NULL DEFAULT 0 CHECK (mapping_error_ms >= 0),
    provenance TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(provenance)) > 0),
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    observation_digest TEXT NOT NULL CHECK (length(trim(observation_digest)) > 0),
    payload_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    CHECK (local_start_ms >= 0 AND local_end_ms > local_start_ms),
    CHECK (global_start_ms >= 0 AND global_end_ms > global_start_ms),
    CHECK (requested_start_ms >= 0 AND requested_end_ms > requested_start_ms),
    CHECK (timeline_origin_ms >= 0),
    CHECK (
        (actual_first_pts_ms IS NULL AND actual_last_pts_ms IS NULL)
        OR (
            actual_first_pts_ms IS NOT NULL
            AND actual_last_pts_ms IS NOT NULL
            AND actual_first_pts_ms >= 0
            AND actual_last_pts_ms >= actual_first_pts_ms
        )
    ),
    CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    CHECK (visibility_scope <> 'query_overlay' OR run_id IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_action_observations_video_timeline_range
    ON action_observations(video_id, timeline_version, global_start_ms, global_end_ms);

CREATE INDEX IF NOT EXISTS idx_action_observations_revision_status
    ON action_observations(video_id, original_video_revision_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_action_observations_window
    ON action_observations(analysis_window_id, processing_shard_id);

CREATE INDEX IF NOT EXISTS idx_action_observations_idempotency
    ON action_observations(idempotency_key);

CREATE INDEX IF NOT EXISTS idx_action_observations_digest
    ON action_observations(observation_digest);

CREATE TABLE IF NOT EXISTS occurrence_cluster_decisions (
    cluster_decision_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    candidate_cluster_id TEXT,
    observation_id TEXT,
    selected_cluster_id TEXT,
    medoid_observation_id TEXT,
    member_observation_ids TEXT NOT NULL DEFAULT '[]',
    member_observation_ids_json TEXT NOT NULL DEFAULT '[]',
    candidate_cluster_ids TEXT NOT NULL DEFAULT '[]',
    pairwise_decisions TEXT NOT NULL DEFAULT '[]',
    pairwise_decisions_json TEXT NOT NULL DEFAULT '[]',
    join_decision_ids TEXT NOT NULL DEFAULT '[]',
    merge_profile_id TEXT NOT NULL,
    merge_profile_version TEXT NOT NULL,
    profile_revision_id TEXT,
    clustering_version TEXT NOT NULL,
    decision_status TEXT NOT NULL CHECK (
        decision_status IN ('join', 'reject', 'unresolved', 'new_cluster')
    ),
    reason_codes TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(reason_codes)) > 0),
    reason_codes_json TEXT NOT NULL CHECK (length(trim(reason_codes_json)) > 0),
    timeline_version TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(provenance)) > 0),
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    payload_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (observation_id) REFERENCES action_observations(observation_id),
    FOREIGN KEY (medoid_observation_id) REFERENCES action_observations(observation_id)
);

CREATE INDEX IF NOT EXISTS idx_occurrence_cluster_decisions_video_timeline_status
    ON occurrence_cluster_decisions(video_id, timeline_version, decision_status);

CREATE INDEX IF NOT EXISTS idx_occurrence_cluster_decisions_observation
    ON occurrence_cluster_decisions(observation_id, created_at);

CREATE INDEX IF NOT EXISTS idx_occurrence_cluster_decisions_idempotency
    ON occurrence_cluster_decisions(idempotency_key);

CREATE TABLE IF NOT EXISTS canonical_events (
    canonical_event_id TEXT PRIMARY KEY,
    normalized_event_type TEXT NOT NULL,
    event_time_start INTEGER,
    event_time_end INTEGER,
    event_time_precision TEXT NOT NULL CHECK (
        event_time_precision IN ('exact', 'interval', 'partial_order', 'unknown')
    ),
    order_constraints TEXT NOT NULL DEFAULT '[]',
    order_constraints_json TEXT NOT NULL DEFAULT '[]',
    time_source TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK (
        review_status IN ('unreviewed', 'reviewed', 'confirmed', 'unresolved')
    ),
    provenance TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(provenance)) > 0),
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (
        (event_time_start IS NULL AND event_time_end IS NULL)
        OR (
            event_time_start IS NOT NULL
            AND event_time_end IS NOT NULL
            AND event_time_start >= 0
            AND event_time_end > event_time_start
        )
    ),
    CHECK (
        event_time_precision <> 'unknown'
        OR (event_time_start IS NULL AND event_time_end IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_canonical_events_type_review
    ON canonical_events(normalized_event_type, review_status, created_at);

CREATE INDEX IF NOT EXISTS idx_canonical_events_id
    ON canonical_events(canonical_event_id);

CREATE TABLE IF NOT EXISTS event_occurrences (
    occurrence_revision_id TEXT PRIMARY KEY,
    occurrence_id TEXT NOT NULL,
    occurrence_revision INTEGER NOT NULL CHECK (occurrence_revision > 0),
    canonical_event_id TEXT,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    normalized_action_type TEXT NOT NULL,
    subject_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(subject_refs)) > 0),
    object_refs TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(object_refs)) > 0),
    subject_refs_json TEXT NOT NULL CHECK (length(trim(subject_refs_json)) > 0),
    object_refs_json TEXT NOT NULL CHECK (length(trim(object_refs_json)) > 0),
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    member_observation_ids TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(member_observation_ids)) > 0),
    supporting_evidence_ids TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(supporting_evidence_ids)) > 0),
    contradicting_evidence_ids TEXT NOT NULL DEFAULT '[]',
    verification_aggregate_id TEXT NOT NULL,
    boundary_refinement_result_id TEXT,
    boundary_source TEXT NOT NULL,
    boundary_precision TEXT NOT NULL CHECK (
        boundary_precision IN ('coarse', 'refined', 'exact')
    ),
    verification_status TEXT NOT NULL CHECK (
        verification_status IN ('candidate', 'confirmed', 'excluded', 'unresolved')
    ),
    confidence REAL,
    is_replay INTEGER NOT NULL CHECK (is_replay IN (0, 1)),
    event_time_start INTEGER,
    event_time_end INTEGER,
    event_time_precision TEXT NOT NULL CHECK (
        event_time_precision IN ('exact', 'interval', 'partial_order', 'unknown')
    ),
    order_constraints TEXT NOT NULL DEFAULT '[]',
    order_constraints_json TEXT NOT NULL DEFAULT '[]',
    time_source TEXT NOT NULL,
    merge_profile_id TEXT NOT NULL,
    merge_profile_version TEXT NOT NULL,
    clustering_version TEXT NOT NULL,
    cluster_decision_id TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    stale_status TEXT NOT NULL CHECK (stale_status IN ('fresh', 'stale', 'invalid')),
    idempotency_key TEXT NOT NULL UNIQUE,
    provenance TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(provenance)) > 0),
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    verification_aggregate_json TEXT NOT NULL CHECK (
        length(trim(verification_aggregate_json)) > 0
    ),
    boundary_refinement_json TEXT NOT NULL CHECK (
        length(trim(boundary_refinement_json)) > 0
    ),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (occurrence_id, occurrence_revision),
    CHECK (start_ms >= 0 AND end_ms > start_ms),
    CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    CHECK (
        (event_time_start IS NULL AND event_time_end IS NULL)
        OR (
            event_time_start IS NOT NULL
            AND event_time_end IS NOT NULL
            AND event_time_start >= 0
            AND event_time_end > event_time_start
        )
    ),
    CHECK (
        event_time_precision <> 'unknown'
        OR (event_time_start IS NULL AND event_time_end IS NULL)
    ),
    CHECK (stale_status <> 'fresh' OR verification_status = 'confirmed'),
    FOREIGN KEY (canonical_event_id) REFERENCES canonical_events(canonical_event_id),
    FOREIGN KEY (verification_aggregate_id)
        REFERENCES verification_aggregates(verification_aggregate_id),
    FOREIGN KEY (boundary_refinement_result_id)
        REFERENCES boundary_refinement_results(boundary_refinement_result_id),
    FOREIGN KEY (cluster_decision_id)
        REFERENCES occurrence_cluster_decisions(cluster_decision_id)
);

CREATE INDEX IF NOT EXISTS idx_event_occurrences_video_timeline_range
    ON event_occurrences(video_id, timeline_version, start_ms, end_ms);

CREATE INDEX IF NOT EXISTS idx_event_occurrences_action_status_stale_start
    ON event_occurrences(
        video_id,
        action_type,
        verification_status,
        stale_status,
        start_ms
    );

CREATE INDEX IF NOT EXISTS idx_event_occurrences_canonical_event
    ON event_occurrences(canonical_event_id, video_id, start_ms);

CREATE INDEX IF NOT EXISTS idx_event_occurrences_idempotency
    ON event_occurrences(idempotency_key);

CREATE TABLE IF NOT EXISTS occurrence_members (
    occurrence_revision_id TEXT NOT NULL,
    observation_id TEXT NOT NULL,
    member_role TEXT NOT NULL DEFAULT 'member' CHECK (length(trim(member_role)) > 0),
    membership_score REAL,
    membership_reason TEXT NOT NULL DEFAULT 'cluster_member',
    clustering_version TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (occurrence_revision_id, observation_id),
    CHECK (
        membership_score IS NULL
        OR (membership_score >= 0.0 AND membership_score <= 1.0)
    ),
    FOREIGN KEY (occurrence_revision_id)
        REFERENCES event_occurrences(occurrence_revision_id),
    FOREIGN KEY (observation_id) REFERENCES action_observations(observation_id)
);

CREATE INDEX IF NOT EXISTS idx_occurrence_members_observation_revision
    ON occurrence_members(observation_id, occurrence_revision_id);

CREATE TABLE IF NOT EXISTS evidence_spans (
    evidence_span_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    original_video_revision_id TEXT NOT NULL,
    occurrence_revision_id TEXT,
    artifact_id TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    source_digest TEXT NOT NULL,
    modality TEXT NOT NULL CHECK (
        modality IN ('frame', 'audio', 'asr', 'ocr', 'action', 'object', 'track', 'sound', 'vlm')
    ),
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    source_collection TEXT NOT NULL,
    source_id TEXT NOT NULL,
    source_model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source_schema_version TEXT NOT NULL,
    root_family_seed TEXT NOT NULL,
    root_evidence_family_id TEXT NOT NULL,
    root_evidence_family_ids TEXT NOT NULL DEFAULT '[]',
    root_evidence_family_ids_json TEXT NOT NULL DEFAULT '[]',
    timestamp_mapping_version TEXT NOT NULL,
    timeline_version TEXT NOT NULL,
    source_checksum TEXT NOT NULL,
    stale_status TEXT NOT NULL CHECK (stale_status IN ('fresh', 'stale', 'invalid')),
    provenance TEXT NOT NULL CHECK (length(trim(provenance)) > 0),
    provenance_json TEXT NOT NULL DEFAULT '[]' CHECK (length(trim(provenance_json)) > 0),
    payload_json TEXT NOT NULL DEFAULT '{}',
    idempotency_key TEXT UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (start_ms >= 0 AND end_ms > start_ms),
    UNIQUE (
        video_id,
        original_video_revision_id,
        source_collection,
        source_id,
        modality,
        start_ms,
        end_ms,
        timeline_version,
        source_checksum
    ),
    FOREIGN KEY (occurrence_revision_id)
        REFERENCES event_occurrences(occurrence_revision_id)
);

CREATE INDEX IF NOT EXISTS idx_evidence_spans_video_timeline_range
    ON evidence_spans(video_id, timeline_version, start_ms, end_ms);

CREATE INDEX IF NOT EXISTS idx_evidence_spans_occurrence
    ON evidence_spans(occurrence_revision_id, stale_status);

CREATE INDEX IF NOT EXISTS idx_evidence_spans_root_family
    ON evidence_spans(root_evidence_family_id, video_id, start_ms);

CREATE INDEX IF NOT EXISTS idx_evidence_spans_idempotency
    ON evidence_spans(idempotency_key);

CREATE TABLE IF NOT EXISTS action_merge_profiles (
    profile_id TEXT NOT NULL,
    version TEXT NOT NULL,
    action_category TEXT NOT NULL,
    max_gap_ms INTEGER NOT NULL CHECK (max_gap_ms >= 0),
    minimum_tiou REAL NOT NULL CHECK (minimum_tiou >= 0.0 AND minimum_tiou <= 1.0),
    minimum_containment REAL NOT NULL CHECK (
        minimum_containment >= 0.0 AND minimum_containment <= 1.0
    ),
    maximum_merged_duration_ms INTEGER NOT NULL CHECK (maximum_merged_duration_ms > 0),
    subject_continuity_required INTEGER NOT NULL CHECK (subject_continuity_required IN (0, 1)),
    object_continuity_policy TEXT NOT NULL CHECK (
        object_continuity_policy IN ('required', 'when_present', 'ignore')
    ),
    trajectory_continuity_threshold REAL NOT NULL CHECK (
        trajectory_continuity_threshold >= 0.0
        AND trajectory_continuity_threshold <= 1.0
    ),
    minimum_medoid_consistency REAL NOT NULL CHECK (
        minimum_medoid_consistency >= 0.0
        AND minimum_medoid_consistency <= 1.0
    ),
    ambiguity_margin REAL NOT NULL CHECK (ambiguity_margin >= 0.0 AND ambiguity_margin <= 1.0),
    hard_cut_policy TEXT NOT NULL CHECK (
        hard_cut_policy IN ('reject', 'require_continuity', 'allow')
    ),
    state_transition_policy TEXT NOT NULL CHECK (
        state_transition_policy IN ('strict_terminal', 'continuous_lifecycle', 'state_transition')
    ),
    replay_policy TEXT NOT NULL CHECK (
        replay_policy IN ('separate_media_occurrences', 'allow_same_media_occurrence')
    ),
    required_verifier TEXT NOT NULL,
    boundary_refinement_profile TEXT NOT NULL,
    clustering_algorithm TEXT NOT NULL CHECK (
        clustering_algorithm IN ('complete_link', 'medoid_complete_link')
    ),
    profile_checksum TEXT NOT NULL,
    release_state TEXT NOT NULL CHECK (length(trim(release_state)) > 0),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, version)
);

CREATE INDEX IF NOT EXISTS idx_action_merge_profiles_category_release
    ON action_merge_profiles(action_category, release_state, version);

CREATE TABLE IF NOT EXISTS observation_dedupe_decisions (
    dedupe_result_id TEXT NOT NULL,
    left_observation_id TEXT NOT NULL,
    right_observation_id TEXT NOT NULL,
    disposition TEXT NOT NULL CHECK (
        disposition IN ('fold', 'distinct', 'unresolved')
    ),
    reason_code TEXT NOT NULL CHECK (length(trim(reason_code)) > 0),
    temporal_iou REAL NOT NULL CHECK (temporal_iou >= 0.0 AND temporal_iou <= 1.0),
    containment REAL NOT NULL CHECK (containment >= 0.0 AND containment <= 1.0),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (dedupe_result_id, left_observation_id, right_observation_id),
    CHECK (left_observation_id <> right_observation_id),
    FOREIGN KEY (left_observation_id) REFERENCES action_observations(observation_id),
    FOREIGN KEY (right_observation_id) REFERENCES action_observations(observation_id)
);

CREATE INDEX IF NOT EXISTS idx_observation_dedupe_decisions_pair
    ON observation_dedupe_decisions(left_observation_id, right_observation_id);

CREATE TABLE IF NOT EXISTS observation_duplicate_members (
    dedupe_result_id TEXT NOT NULL,
    canonical_observation_id TEXT NOT NULL,
    member_observation_id TEXT NOT NULL,
    root_evidence_family_ids_json TEXT NOT NULL
        CHECK (length(trim(root_evidence_family_ids_json)) > 0),
    fold_reason TEXT NOT NULL CHECK (length(trim(fold_reason)) > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (dedupe_result_id, canonical_observation_id, member_observation_id),
    FOREIGN KEY (canonical_observation_id)
        REFERENCES action_observations(observation_id),
    FOREIGN KEY (member_observation_id)
        REFERENCES action_observations(observation_id)
);

CREATE INDEX IF NOT EXISTS idx_observation_duplicate_members_canonical
    ON observation_duplicate_members(canonical_observation_id, member_observation_id);

CREATE TABLE IF NOT EXISTS verification_aggregates (
    verification_aggregate_id TEXT PRIMARY KEY,
    verification_status TEXT NOT NULL CHECK (
        verification_status IN ('confirmed', 'excluded', 'unresolved')
    ),
    observation_ids_json TEXT NOT NULL CHECK (length(trim(observation_ids_json)) > 0),
    action_type TEXT NOT NULL,
    subject_refs_json TEXT NOT NULL DEFAULT '[]',
    object_refs_json TEXT NOT NULL DEFAULT '[]',
    supporting_evidence_ids_json TEXT NOT NULL
        CHECK (length(trim(supporting_evidence_ids_json)) > 0),
    contradicting_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    coverage_json TEXT NOT NULL CHECK (length(trim(coverage_json)) > 0),
    required_fields_coverage_json TEXT NOT NULL
        CHECK (length(trim(required_fields_coverage_json)) > 0),
    conflict_summary TEXT,
    verifier_model_version TEXT NOT NULL,
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_verification_aggregates_status_action
    ON verification_aggregates(verification_status, action_type, created_at);

CREATE TABLE IF NOT EXISTS boundary_refinement_results (
    boundary_refinement_result_id TEXT PRIMARY KEY,
    original_start_ms INTEGER NOT NULL,
    original_end_ms INTEGER NOT NULL,
    refined_start_ms INTEGER NOT NULL,
    refined_end_ms INTEGER NOT NULL,
    boundary_precision TEXT NOT NULL CHECK (
        boundary_precision IN ('coarse', 'refined', 'exact')
    ),
    temporal_evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    refiner_model_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('succeeded', 'unresolved', 'invalid')),
    reason_code TEXT NOT NULL CHECK (length(trim(reason_code)) > 0),
    provenance_json TEXT NOT NULL CHECK (length(trim(provenance_json)) > 0),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (original_start_ms >= 0 AND original_end_ms > original_start_ms),
    CHECK (refined_start_ms >= 0 AND refined_end_ms > refined_start_ms),
    CHECK (
        status = 'succeeded'
        OR (
            refined_start_ms = original_start_ms
            AND refined_end_ms = original_end_ms
            AND boundary_precision = 'coarse'
        )
    )
);

CREATE INDEX IF NOT EXISTS idx_boundary_refinement_results_status
    ON boundary_refinement_results(status, original_start_ms, original_end_ms);

CREATE TRIGGER IF NOT EXISTS trg_action_observations_append_only_update
BEFORE UPDATE ON action_observations
BEGIN
    SELECT RAISE(ABORT, 'action observations are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_action_observations_append_only_delete
BEFORE DELETE ON action_observations
BEGIN
    SELECT RAISE(ABORT, 'action observations preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_observation_dedupe_decisions_append_only_update
BEFORE UPDATE ON observation_dedupe_decisions
BEGIN
    SELECT RAISE(ABORT, 'observation dedupe decisions are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_observation_dedupe_decisions_append_only_delete
BEFORE DELETE ON observation_dedupe_decisions
BEGIN
    SELECT RAISE(ABORT, 'observation dedupe decisions preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_observation_duplicate_members_append_only_update
BEFORE UPDATE ON observation_duplicate_members
BEGIN
    SELECT RAISE(ABORT, 'observation duplicate members are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_observation_duplicate_members_append_only_delete
BEFORE DELETE ON observation_duplicate_members
BEGIN
    SELECT RAISE(ABORT, 'observation duplicate members preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_verification_aggregates_append_only_update
BEFORE UPDATE ON verification_aggregates
BEGIN
    SELECT RAISE(ABORT, 'verification aggregates are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_verification_aggregates_append_only_delete
BEFORE DELETE ON verification_aggregates
BEGIN
    SELECT RAISE(ABORT, 'verification aggregates preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_boundary_refinement_results_append_only_update
BEFORE UPDATE ON boundary_refinement_results
BEGIN
    SELECT RAISE(ABORT, 'boundary refinement results are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_boundary_refinement_results_append_only_delete
BEFORE DELETE ON boundary_refinement_results
BEGIN
    SELECT RAISE(ABORT, 'boundary refinement results preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_occurrence_cluster_decisions_append_only_update
BEFORE UPDATE ON occurrence_cluster_decisions
BEGIN
    SELECT RAISE(ABORT, 'occurrence cluster decisions are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_occurrence_cluster_decisions_append_only_delete
BEFORE DELETE ON occurrence_cluster_decisions
BEGIN
    SELECT RAISE(ABORT, 'occurrence cluster decisions preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_canonical_events_append_only_update
BEFORE UPDATE ON canonical_events
BEGIN
    SELECT RAISE(ABORT, 'canonical events are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_canonical_events_append_only_delete
BEFORE DELETE ON canonical_events
BEGIN
    SELECT RAISE(ABORT, 'canonical events preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_event_occurrences_append_only_update
BEFORE UPDATE ON event_occurrences
BEGIN
    SELECT RAISE(ABORT, 'event occurrences are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_event_occurrences_append_only_delete
BEFORE DELETE ON event_occurrences
BEGIN
    SELECT RAISE(ABORT, 'event occurrence revisions preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_occurrence_members_append_only_update
BEFORE UPDATE ON occurrence_members
BEGIN
    SELECT RAISE(ABORT, 'occurrence members are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_occurrence_members_append_only_delete
BEFORE DELETE ON occurrence_members
BEGIN
    SELECT RAISE(ABORT, 'occurrence members preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_evidence_spans_append_only_update
BEFORE UPDATE ON evidence_spans
BEGIN
    SELECT RAISE(ABORT, 'evidence spans are append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_evidence_spans_append_only_delete
BEFORE DELETE ON evidence_spans
BEGIN
    SELECT RAISE(ABORT, 'evidence spans preserve lineage');
END;

CREATE TRIGGER IF NOT EXISTS trg_action_merge_profiles_append_only_update
BEFORE UPDATE ON action_merge_profiles
BEGIN
    SELECT RAISE(ABORT, 'action merge profiles are immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_action_merge_profiles_append_only_delete
BEFORE DELETE ON action_merge_profiles
BEGIN
    SELECT RAISE(ABORT, 'action merge profiles preserve lineage');
END;
