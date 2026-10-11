-- Generated from the final SQLite schema; do not edit by hand.

-- source-sha256: {"0001_contract_baseline.sql": "sha256:d3ad9f458567c9a253b2d78e485b9e624c7a9e65f18b5932e7d1eb8fb8cf848e", "0002_media_timeline.sql": "sha256:e1f62e3c27bc80ff7ec1f25d2f613653182ef2fc91e8b2880d3ca394a97c8991", "0003_agent_runtime.sql": "sha256:d7b076b3d6137ed3a59037900fa2c74488359466c44ba7014309567e989da2a9", "0004_preprocessing.sql": "sha256:a96302a7336616723408783b68ba8bcbd8d85ca4356e69322cd6cd36f496f355", "0005_occurrences.sql": "sha256:58efd8d51a85315e68a9ecdb75c22b9a3dde488c7ec5a8d088f7b118b1e92882", "0006_vector_index.sql": "sha256:f7af0ed3bd0bd0361a01cfec0780526db021853646677052557e81e7d873168e", "0007_causal_query.sql": "sha256:58d74a777251d7004911371f07f5c8115891bc2fb9e7bc22cfabdecd573a90bf", "0008_scheduler.sql": "sha256:3ace783746aa7ba40cacb9d49b0dde33bac94becbdd5376400f2ff139577b498", "0009_rollout.sql": "sha256:e4a3f6e3c263456390ad41f84f6f24bf227074f0bd70909b945ed093b5269baf", "0010_application.sql": "sha256:be6788672ed313ceca0e5fd210c1563df9195356ea3c8a4c5de2ddcbc35141c6"}

CREATE TABLE schema_migrations (version TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, checksum TEXT NOT NULL, applied_at TEXT NOT NULL);

CREATE TABLE contract_catalog (contract_name TEXT NOT NULL, schema_version TEXT NOT NULL, schema_digest TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (contract_name, schema_version));

CREATE TABLE contract_fixture_digests (fixture_name TEXT PRIMARY KEY, contract_name TEXT NOT NULL, schema_version TEXT NOT NULL, fixture_digest TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE processing_policy_snapshots (policy_snapshot_id TEXT PRIMARY KEY, policy_version TEXT NOT NULL, settings_json TEXT NOT NULL, config_hash TEXT NOT NULL, sampling_profile_hash TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE original_videos (tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, active_original_revision_id TEXT, expected_previous_revision_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (tenant_id, organization_id, video_id));

CREATE TABLE original_video_revisions (revision_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, source_checksum TEXT NOT NULL, storage_checksum TEXT NOT NULL, media_fingerprint TEXT NOT NULL, timeline_version TEXT NOT NULL, policy_snapshot_id TEXT NOT NULL, policy_config_hash TEXT NOT NULL, sampling_profile_hash TEXT NOT NULL, storage_key TEXT NOT NULL UNIQUE, duration_ms BIGINT NOT NULL CHECK (duration_ms >= 0), source_timebase TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('staged', 'active', 'stale', 'invalid')), stale_reason_code TEXT, provenance_json TEXT NOT NULL, created_at TEXT NOT NULL, status_updated_at TEXT NOT NULL, UNIQUE (tenant_id, organization_id, video_id, source_checksum), UNIQUE (tenant_id, organization_id, video_id, revision_id), UNIQUE (tenant_id, organization_id, video_id, revision_id, source_checksum, timeline_version));

CREATE TABLE media_revision_publications (publication_id TEXT PRIMARY KEY, publication_sequence BIGINT NOT NULL UNIQUE, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, expected_previous_revision_id TEXT, previous_revision_id TEXT, active_revision_id TEXT NOT NULL, published_at TEXT NOT NULL);

CREATE TABLE physical_artifacts (artifact_id TEXT PRIMARY KEY, artifact_kind TEXT NOT NULL, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, source_checksum TEXT NOT NULL, timeline_version TEXT NOT NULL, storage_key TEXT NOT NULL UNIQUE, content_digest TEXT NOT NULL, size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0), media_type TEXT NOT NULL, source_refs_json TEXT NOT NULL, provenance_json TEXT NOT NULL, ref_count BIGINT NOT NULL DEFAULT 0 CHECK (ref_count >= 0), retention_until TEXT, cleanup_status TEXT NOT NULL, created_at TEXT NOT NULL, status_updated_at TEXT NOT NULL, UNIQUE (tenant_id, organization_id, video_id, artifact_id), UNIQUE (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, artifact_id));

CREATE TABLE physical_segments (physical_segment_id TEXT PRIMARY KEY, artifact_id TEXT, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, analysis_window_id TEXT, processing_shard_id TEXT, policy_snapshot_id TEXT NOT NULL, plan_version TEXT NOT NULL, source_checksum TEXT NOT NULL, timeline_version TEXT NOT NULL, storage_key TEXT NOT NULL UNIQUE, requested_start_ms BIGINT NOT NULL, requested_end_ms BIGINT NOT NULL, actual_first_pts_ms BIGINT, actual_last_pts_ms BIGINT, timeline_origin_ms BIGINT, source_timebase TEXT NOT NULL, timestamp_mapping_version TEXT NOT NULL, content_hash TEXT, ref_count BIGINT NOT NULL DEFAULT 0 CHECK (ref_count >= 0), expires_at TEXT, cache_status TEXT NOT NULL, provenance_json TEXT NOT NULL, created_at TEXT NOT NULL, status_updated_at TEXT NOT NULL, CHECK (requested_end_ms > requested_start_ms), CHECK (actual_first_pts_ms IS NULL OR actual_last_pts_ms IS NULL OR actual_last_pts_ms >= actual_first_pts_ms), UNIQUE (tenant_id, organization_id, video_id, original_video_revision_id, policy_snapshot_id, plan_version, requested_start_ms, requested_end_ms, timestamp_mapping_version), UNIQUE (tenant_id, organization_id, video_id, physical_segment_id), UNIQUE (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, physical_segment_id));

CREATE TABLE analysis_window_mappings (analysis_window_mapping_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, physical_segment_id TEXT, analysis_window_id TEXT NOT NULL, local_start_ms BIGINT NOT NULL, local_end_ms BIGINT NOT NULL, global_start_ms BIGINT NOT NULL, global_end_ms BIGINT NOT NULL, timeline_origin_ms BIGINT NOT NULL, source_checksum TEXT NOT NULL, timeline_version TEXT NOT NULL, source_timebase TEXT NOT NULL, timestamp_mapping_version TEXT NOT NULL, mapping_status TEXT NOT NULL, provenance_json TEXT NOT NULL, created_at TEXT NOT NULL, CHECK (local_start_ms >= 0 AND local_end_ms > local_start_ms), CHECK (global_start_ms >= 0 AND global_end_ms > global_start_ms), UNIQUE (tenant_id, organization_id, video_id, analysis_window_id, timestamp_mapping_version), UNIQUE (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, analysis_window_id, timestamp_mapping_version));

CREATE TABLE original_pts_mappings (pts_mapping_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, source_checksum TEXT NOT NULL, timeline_version TEXT NOT NULL, physical_segment_id TEXT, analysis_window_id TEXT, local_pts BIGINT NOT NULL, local_timebase TEXT NOT NULL, original_pts BIGINT NOT NULL, source_timebase TEXT NOT NULL, local_ms BIGINT NOT NULL, global_ms BIGINT NOT NULL, requested_start_ms BIGINT NOT NULL, actual_first_decode_pts_ms BIGINT NOT NULL, mapping_error_ms BIGINT NOT NULL, timestamp_mapping_version TEXT NOT NULL, mapping_status TEXT NOT NULL, provenance_json TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE artifact_leases (lease_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, artifact_id TEXT NOT NULL, owner_id TEXT NOT NULL, acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL, released_at TEXT);

CREATE TABLE active_artifact_references (reference_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, organization_id TEXT NOT NULL, video_id TEXT NOT NULL, artifact_id TEXT NOT NULL, reference_type TEXT NOT NULL, owner_id TEXT NOT NULL, created_at TEXT NOT NULL, released_at TEXT);

CREATE TABLE run_id_reservations (run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, idempotency_key TEXT, schema_version TEXT NOT NULL, reserved_at TEXT NOT NULL, consumed_at TEXT);

CREATE TABLE agent_runs (run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, idempotency_key TEXT, query_snapshot_id TEXT NOT NULL UNIQUE, query_snapshot_digest TEXT NOT NULL, query_snapshot_json TEXT NOT NULL, definition_hash TEXT NOT NULL, definition_name TEXT NOT NULL DEFAULT '', definition_version TEXT NOT NULL DEFAULT '', trace_id TEXT NOT NULL UNIQUE, scope_digest TEXT NOT NULL DEFAULT '', parent_run_id TEXT, reexecutes_run_id TEXT, replay_mode TEXT, status TEXT NOT NULL, reason_code TEXT, error_code TEXT, input_digest TEXT NOT NULL, output_digest TEXT, schema_version TEXT NOT NULL, budget_before_json TEXT NOT NULL, budget_after_json TEXT NOT NULL, retry_count BIGINT NOT NULL DEFAULT 0 CHECK (retry_count >= 0), lease_id TEXT, worker_id TEXT, deadline_at TEXT, heartbeat_at TEXT, cancel_requested_at TEXT, cancellation_reason TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);

CREATE TABLE tool_calls (tool_call_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, phase TEXT NOT NULL, phase_id TEXT NOT NULL, tool_name TEXT NOT NULL, provider_name TEXT, resource_class TEXT, resource_id TEXT, status TEXT NOT NULL, input_digest TEXT NOT NULL, output_digest TEXT, schema_version TEXT NOT NULL, budget_ceiling_json TEXT NOT NULL, budget_before_json TEXT NOT NULL, budget_after_json TEXT NOT NULL, retry_count BIGINT NOT NULL DEFAULT 0 CHECK (retry_count >= 0), lease_id TEXT, idempotent BIGINT NOT NULL CHECK (idempotent IN (0, 1)), idempotency_key TEXT, identity_digest TEXT NOT NULL, reason_code TEXT, error_code TEXT, deadline_at TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, UNIQUE (run_id, tool_call_id));

CREATE TABLE tool_attempts (attempt_id TEXT PRIMARY KEY, tool_call_id TEXT NOT NULL, run_id TEXT NOT NULL, phase TEXT NOT NULL, phase_id TEXT NOT NULL, tool_name TEXT NOT NULL, provider_name TEXT, provider_call_id TEXT, resource_class TEXT, resource_id TEXT, status TEXT NOT NULL, input_digest TEXT NOT NULL, output_digest TEXT, schema_version TEXT NOT NULL, budget_ceiling_json TEXT NOT NULL, budget_before_json TEXT NOT NULL, budget_after_json TEXT NOT NULL, retry_count BIGINT NOT NULL CHECK (retry_count >= 0), lease_id TEXT, idempotent BIGINT NOT NULL CHECK (idempotent IN (0, 1)), idempotency_key TEXT, reason_code TEXT, error_code TEXT, deadline_at TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, UNIQUE (tool_call_id, retry_count), UNIQUE (run_id, attempt_id), UNIQUE (run_id, tool_call_id, attempt_id));

CREATE TABLE provider_calls (run_id TEXT NOT NULL, provider_name TEXT NOT NULL, provider_call_id TEXT NOT NULL, tool_call_id TEXT NOT NULL, attempt_id TEXT NOT NULL, phase TEXT NOT NULL, phase_id TEXT NOT NULL, tool_name TEXT NOT NULL, resource_class TEXT, resource_id TEXT, status TEXT NOT NULL, input_digest TEXT NOT NULL, output_digest TEXT, schema_version TEXT NOT NULL, budget_ceiling_json TEXT NOT NULL, budget_before_json TEXT NOT NULL, budget_after_json TEXT NOT NULL, retry_count BIGINT NOT NULL CHECK (retry_count >= 0), lease_id TEXT, reason_code TEXT, error_code TEXT, deadline_at TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, PRIMARY KEY (run_id, provider_name, provider_call_id));

CREATE TABLE agent_ledger (entry_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, sequence_no BIGINT NOT NULL CHECK (sequence_no > 0), subject_kind TEXT NOT NULL, subject_id TEXT NOT NULL, event_type TEXT NOT NULL, status TEXT NOT NULL, phase TEXT, phase_id TEXT, tool_name TEXT, tool_call_id TEXT, attempt_id TEXT, provider_name TEXT, provider_call_id TEXT, resource_class TEXT, resource_id TEXT, input_digest TEXT NOT NULL, output_digest TEXT, schema_version TEXT NOT NULL, budget_before_json TEXT NOT NULL, budget_after_json TEXT NOT NULL, retry_count BIGINT NOT NULL DEFAULT 0 CHECK (retry_count >= 0), lease_id TEXT, idempotency_key TEXT, reason_code TEXT, error_code TEXT, metadata_json TEXT NOT NULL, previous_entry_digest TEXT, entry_digest TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, UNIQUE (run_id, sequence_no));

CREATE TABLE transcript_entries (transcript_entry_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, trace_id TEXT NOT NULL, branch_id TEXT NOT NULL DEFAULT 'main', parent_entry_id TEXT, sequence_no BIGINT NOT NULL CHECK (sequence_no > 0), entry_kind TEXT NOT NULL, phase TEXT, phase_id TEXT, decision_id TEXT, tool_call_id TEXT, attempt_id TEXT, artifact_id TEXT, content_digest TEXT NOT NULL, schema_version TEXT NOT NULL, projection_version TEXT, payload_json TEXT NOT NULL, provenance_json TEXT NOT NULL, coverage_gap_json TEXT, redaction_version TEXT, compaction_version TEXT, error_code TEXT, previous_entry_digest TEXT, entry_digest TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, UNIQUE (run_id, branch_id, sequence_no));

CREATE TABLE observation_artifact_refs (observation_ref_id TEXT PRIMARY KEY, observation_id TEXT, run_id TEXT NOT NULL, trace_id TEXT NOT NULL, phase TEXT, phase_id TEXT, tool_call_id TEXT, attempt_id TEXT, artifact_id TEXT NOT NULL, artifact_kind TEXT NOT NULL, content_digest TEXT NOT NULL, schema_version TEXT NOT NULL, projection_version TEXT, scope_digest TEXT NOT NULL, lease_id TEXT, storage_key TEXT NOT NULL, media_type TEXT NOT NULL, size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0), source_refs_json TEXT NOT NULL, provenance_json TEXT NOT NULL, retention_policy_id TEXT, retention_expires_at TEXT, created_at TEXT NOT NULL);

CREATE TABLE preprocessing_scan_manifests (scan_manifest_id TEXT PRIMARY KEY, original_video_revision_id TEXT NOT NULL, source_checksum TEXT NOT NULL, timeline_version TEXT NOT NULL, scan_version TEXT NOT NULL, config_hash TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('succeeded', 'partial', 'failed')), manifest_digest TEXT NOT NULL UNIQUE, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (original_video_revision_id, scan_version, config_hash));

CREATE TABLE preprocessing_motion_peak_groups (peak_group_id TEXT PRIMARY KEY, scan_manifest_id TEXT NOT NULL, representative_timestamp_ms BIGINT NOT NULL CHECK (representative_timestamp_ms >= 0), scan_motion_score DOUBLE PRECISION NOT NULL CHECK (scan_motion_score >= 0), payload_json TEXT NOT NULL);

CREATE TABLE preprocessing_segment_plans (segment_plan_id TEXT PRIMARY KEY, original_video_revision_id TEXT NOT NULL, scan_manifest_id TEXT NOT NULL, plan_version TEXT NOT NULL, plan_digest TEXT NOT NULL UNIQUE, status TEXT NOT NULL, reason_codes_json TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (original_video_revision_id, scan_manifest_id, plan_version));

CREATE TABLE preprocessing_segments (segment_id TEXT PRIMARY KEY, segment_plan_id TEXT NOT NULL, ordinal BIGINT NOT NULL CHECK (ordinal >= 0), start_ms BIGINT NOT NULL CHECK (start_ms >= 0), end_ms BIGINT NOT NULL CHECK (end_ms > start_ms), payload_json TEXT NOT NULL, UNIQUE (segment_plan_id, ordinal));

CREATE TABLE processing_shards (processing_shard_id TEXT PRIMARY KEY, segment_plan_id TEXT NOT NULL, segment_id TEXT NOT NULL, ordinal BIGINT NOT NULL CHECK (ordinal >= 0), start_ms BIGINT NOT NULL CHECK (start_ms >= 0), end_ms BIGINT NOT NULL CHECK (end_ms > start_ms), status TEXT NOT NULL, checkpoint_ref TEXT, idempotency_key TEXT NOT NULL UNIQUE, payload_json TEXT NOT NULL, UNIQUE (segment_plan_id, ordinal));

CREATE TABLE analysis_windows (analysis_window_id TEXT PRIMARY KEY, processing_shard_id TEXT NOT NULL, start_ms BIGINT NOT NULL CHECK (start_ms >= 0), end_ms BIGINT NOT NULL CHECK (end_ms > start_ms), context_before_ms BIGINT NOT NULL CHECK (context_before_ms >= 0), context_after_ms BIGINT NOT NULL CHECK (context_after_ms >= 0), mapping_status TEXT NOT NULL, payload_json TEXT NOT NULL, UNIQUE (processing_shard_id, start_ms, end_ms));

CREATE TABLE frame_selection_batches (frame_selection_batch_id TEXT PRIMARY KEY, analysis_window_id TEXT NOT NULL, requested_strategy_name TEXT NOT NULL, effective_strategy_name TEXT NOT NULL, strategy_version TEXT NOT NULL, strategy_profile_hash TEXT NOT NULL, checkpoint_identity TEXT NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (analysis_window_id, strategy_profile_hash, checkpoint_identity));

CREATE TABLE frame_selections (frame_id TEXT PRIMARY KEY, frame_selection_batch_id TEXT NOT NULL, timestamp_ms BIGINT NOT NULL CHECK (timestamp_ms >= 0), pts BIGINT NOT NULL, source TEXT NOT NULL, quality_state TEXT NOT NULL, score DOUBLE PRECISION NOT NULL, frame_motion_score DOUBLE PRECISION NOT NULL, payload_json TEXT NOT NULL, UNIQUE (frame_selection_batch_id, timestamp_ms, pts));

CREATE TABLE preprocessing_jobs (job_id TEXT PRIMARY KEY, original_video_revision_id TEXT NOT NULL, policy_snapshot_id TEXT NOT NULL, policy_hash TEXT NOT NULL, status TEXT NOT NULL, basic_ready BIGINT NOT NULL CHECK (basic_ready IN (0, 1)), stage_status_json TEXT NOT NULL, gap_ranges_json TEXT NOT NULL, reason_codes_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);

CREATE TABLE preprocessing_checkpoints (checkpoint_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, policy_hash TEXT NOT NULL, manifest_digest TEXT NOT NULL, plan_digest TEXT NOT NULL, stage TEXT NOT NULL, processed_shard_ordinals_json TEXT NOT NULL, strategy_hash TEXT NOT NULL, attempt BIGINT NOT NULL CHECK (attempt >= 0), artifact_refs_json TEXT NOT NULL, checkpoint_digest TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, UNIQUE (job_id, stage, checkpoint_digest));

CREATE TABLE action_observations (observation_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, processing_shard_id TEXT NOT NULL, analysis_window_id TEXT NOT NULL, physical_segment_id TEXT, action_type TEXT NOT NULL, normalized_action_type TEXT NOT NULL, action_phase TEXT NOT NULL CHECK (action_phase IN ('onset', 'ongoing', 'offset', 'terminal', 'opposite', 'unknown')), subject_refs /* The unsuffixed columns retain the architecture DDL names.  The *_json */ /* columns below are the repository's canonical serialized projections; */ /* the legacy columns remain nullable-by-default compatibility surfaces. */ TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(subject_refs)) > 0), object_refs TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(object_refs)) > 0), track_refs TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(track_refs)) > 0), subject_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(subject_refs_json)) > 0), object_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(object_refs_json)) > 0), track_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(track_refs_json)) > 0), local_start_ms BIGINT NOT NULL, local_end_ms BIGINT NOT NULL, global_start_ms BIGINT NOT NULL, global_end_ms BIGINT NOT NULL, requested_start_ms BIGINT NOT NULL, requested_end_ms BIGINT NOT NULL, actual_first_pts_ms BIGINT, actual_last_pts_ms BIGINT, timeline_origin_ms BIGINT NOT NULL, source_timebase TEXT NOT NULL, boundary_precision TEXT NOT NULL CHECK (boundary_precision = 'coarse'), confidence DOUBLE PRECISION, source_model TEXT NOT NULL, model_version TEXT NOT NULL, source_schema_version TEXT NOT NULL, evidence_refs TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(evidence_refs)) > 0), root_evidence_family_ids TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(root_evidence_family_ids)) > 0), evidence_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(evidence_refs_json)) > 0), root_evidence_family_ids_json TEXT NOT NULL CHECK (LENGTH(TRIM(root_evidence_family_ids_json)) > 0), timeline_version TEXT NOT NULL, timestamp_mapping_version TEXT NOT NULL, source_checksum TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('observed', 'unresolved', 'stale', 'invalid')), visibility_scope TEXT NOT NULL CHECK (visibility_scope IN ('base_revision', 'query_overlay')), run_id TEXT, input_fingerprint TEXT, mapping_error_ms DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (mapping_error_ms >= 0), provenance TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(provenance)) > 0), provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), observation_digest TEXT NOT NULL CHECK (LENGTH(TRIM(observation_digest)) > 0), payload_json TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, CHECK (local_start_ms >= 0 AND local_end_ms > local_start_ms), CHECK (global_start_ms >= 0 AND global_end_ms > global_start_ms), CHECK (requested_start_ms >= 0 AND requested_end_ms > requested_start_ms), CHECK (timeline_origin_ms >= 0), CHECK ((actual_first_pts_ms IS NULL AND actual_last_pts_ms IS NULL) OR (NOT actual_first_pts_ms IS NULL AND NOT actual_last_pts_ms IS NULL AND actual_first_pts_ms >= 0 AND actual_last_pts_ms >= actual_first_pts_ms)), CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)), CHECK (visibility_scope <> 'query_overlay' OR NOT run_id IS NULL));

CREATE TABLE occurrence_cluster_decisions (cluster_decision_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, candidate_cluster_id TEXT, observation_id TEXT, selected_cluster_id TEXT, medoid_observation_id TEXT, member_observation_ids TEXT NOT NULL DEFAULT '[]', member_observation_ids_json TEXT NOT NULL DEFAULT '[]', candidate_cluster_ids TEXT NOT NULL DEFAULT '[]', pairwise_decisions TEXT NOT NULL DEFAULT '[]', pairwise_decisions_json TEXT NOT NULL DEFAULT '[]', join_decision_ids TEXT NOT NULL DEFAULT '[]', merge_profile_id TEXT NOT NULL, merge_profile_version TEXT NOT NULL, profile_revision_id TEXT, clustering_version TEXT NOT NULL, decision_status TEXT NOT NULL CHECK (decision_status IN ('join', 'reject', 'unresolved', 'new_cluster')), reason_codes TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(reason_codes)) > 0), reason_codes_json TEXT NOT NULL CHECK (LENGTH(TRIM(reason_codes_json)) > 0), timeline_version TEXT NOT NULL, source_checksum TEXT NOT NULL, provenance TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(provenance)) > 0), provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), payload_json TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);

CREATE TABLE canonical_events (canonical_event_id TEXT PRIMARY KEY, normalized_event_type TEXT NOT NULL, event_time_start BIGINT, event_time_end BIGINT, event_time_precision TEXT NOT NULL CHECK (event_time_precision IN ('exact', 'interval', 'partial_order', 'unknown')), order_constraints TEXT NOT NULL DEFAULT '[]', order_constraints_json TEXT NOT NULL DEFAULT '[]', time_source TEXT NOT NULL, review_status TEXT NOT NULL CHECK (review_status IN ('unreviewed', 'reviewed', 'confirmed', 'unresolved')), provenance TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(provenance)) > 0), provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL, CHECK ((event_time_start IS NULL AND event_time_end IS NULL) OR (NOT event_time_start IS NULL AND NOT event_time_end IS NULL AND event_time_start >= 0 AND event_time_end > event_time_start)), CHECK (event_time_precision <> 'unknown' OR (event_time_start IS NULL AND event_time_end IS NULL)));

CREATE TABLE event_occurrences (occurrence_revision_id TEXT PRIMARY KEY, occurrence_id TEXT NOT NULL, occurrence_revision BIGINT NOT NULL CHECK (occurrence_revision > 0), canonical_event_id TEXT, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, action_type TEXT NOT NULL, normalized_action_type TEXT NOT NULL, subject_refs TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(subject_refs)) > 0), object_refs TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(object_refs)) > 0), subject_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(subject_refs_json)) > 0), object_refs_json TEXT NOT NULL CHECK (LENGTH(TRIM(object_refs_json)) > 0), start_ms BIGINT NOT NULL, end_ms BIGINT NOT NULL, member_observation_ids TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(member_observation_ids)) > 0), supporting_evidence_ids TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(supporting_evidence_ids)) > 0), contradicting_evidence_ids TEXT NOT NULL DEFAULT '[]', verification_aggregate_id TEXT NOT NULL, boundary_refinement_result_id TEXT, boundary_source TEXT NOT NULL, boundary_precision TEXT NOT NULL CHECK (boundary_precision IN ('coarse', 'refined', 'exact')), verification_status TEXT NOT NULL CHECK (verification_status IN ('candidate', 'confirmed', 'excluded', 'unresolved')), confidence DOUBLE PRECISION, is_replay BIGINT NOT NULL CHECK (is_replay IN (0, 1)), event_time_start BIGINT, event_time_end BIGINT, event_time_precision TEXT NOT NULL CHECK (event_time_precision IN ('exact', 'interval', 'partial_order', 'unknown')), order_constraints TEXT NOT NULL DEFAULT '[]', order_constraints_json TEXT NOT NULL DEFAULT '[]', time_source TEXT NOT NULL, merge_profile_id TEXT NOT NULL, merge_profile_version TEXT NOT NULL, clustering_version TEXT NOT NULL, cluster_decision_id TEXT NOT NULL, timeline_version TEXT NOT NULL, source_checksum TEXT NOT NULL, stale_status TEXT NOT NULL CHECK (stale_status IN ('fresh', 'stale', 'invalid')), idempotency_key TEXT NOT NULL UNIQUE, provenance TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(provenance)) > 0), provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), verification_aggregate_json TEXT NOT NULL CHECK (LENGTH(TRIM(verification_aggregate_json)) > 0), boundary_refinement_json TEXT NOT NULL CHECK (LENGTH(TRIM(boundary_refinement_json)) > 0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (occurrence_id, occurrence_revision), CHECK (start_ms >= 0 AND end_ms > start_ms), CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)), CHECK ((event_time_start IS NULL AND event_time_end IS NULL) OR (NOT event_time_start IS NULL AND NOT event_time_end IS NULL AND event_time_start >= 0 AND event_time_end > event_time_start)), CHECK (event_time_precision <> 'unknown' OR (event_time_start IS NULL AND event_time_end IS NULL)), CHECK (stale_status <> 'fresh' OR verification_status = 'confirmed'));

CREATE TABLE occurrence_members (occurrence_revision_id TEXT NOT NULL, observation_id TEXT NOT NULL, member_role TEXT NOT NULL DEFAULT 'member' CHECK (LENGTH(TRIM(member_role)) > 0), membership_score DOUBLE PRECISION, membership_reason TEXT NOT NULL DEFAULT 'cluster_member', clustering_version TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (occurrence_revision_id, observation_id), CHECK (membership_score IS NULL OR (membership_score >= 0.0 AND membership_score <= 1.0)));

CREATE TABLE evidence_spans (evidence_span_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, original_video_revision_id TEXT NOT NULL, occurrence_revision_id TEXT, artifact_id TEXT NOT NULL, storage_key TEXT NOT NULL, source_digest TEXT NOT NULL, modality TEXT NOT NULL CHECK (modality IN ('frame', 'audio', 'asr', 'ocr', 'action', 'object', 'track', 'sound', 'vlm')), start_ms BIGINT NOT NULL, end_ms BIGINT NOT NULL, source_collection TEXT NOT NULL, source_id TEXT NOT NULL, source_model TEXT NOT NULL, model_version TEXT NOT NULL, source_schema_version TEXT NOT NULL, root_family_seed TEXT NOT NULL, root_evidence_family_id TEXT NOT NULL, root_evidence_family_ids TEXT NOT NULL DEFAULT '[]', root_evidence_family_ids_json TEXT NOT NULL DEFAULT '[]', timestamp_mapping_version TEXT NOT NULL, timeline_version TEXT NOT NULL, source_checksum TEXT NOT NULL, stale_status TEXT NOT NULL CHECK (stale_status IN ('fresh', 'stale', 'invalid')), provenance TEXT NOT NULL CHECK (LENGTH(TRIM(provenance)) > 0), provenance_json TEXT NOT NULL DEFAULT '[]' CHECK (LENGTH(TRIM(provenance_json)) > 0), payload_json TEXT NOT NULL DEFAULT '{}', idempotency_key TEXT UNIQUE, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, CHECK (start_ms >= 0 AND end_ms > start_ms), UNIQUE (video_id, original_video_revision_id, source_collection, source_id, modality, start_ms, end_ms, timeline_version, source_checksum));

CREATE TABLE action_merge_profiles (profile_id TEXT NOT NULL, version TEXT NOT NULL, action_category TEXT NOT NULL, max_gap_ms BIGINT NOT NULL CHECK (max_gap_ms >= 0), minimum_tiou DOUBLE PRECISION NOT NULL CHECK (minimum_tiou >= 0.0 AND minimum_tiou <= 1.0), minimum_containment DOUBLE PRECISION NOT NULL CHECK (minimum_containment >= 0.0 AND minimum_containment <= 1.0), maximum_merged_duration_ms BIGINT NOT NULL CHECK (maximum_merged_duration_ms > 0), subject_continuity_required BIGINT NOT NULL CHECK (subject_continuity_required IN (0, 1)), object_continuity_policy TEXT NOT NULL CHECK (object_continuity_policy IN ('required', 'when_present', 'ignore')), trajectory_continuity_threshold DOUBLE PRECISION NOT NULL CHECK (trajectory_continuity_threshold >= 0.0 AND trajectory_continuity_threshold <= 1.0), minimum_medoid_consistency DOUBLE PRECISION NOT NULL CHECK (minimum_medoid_consistency >= 0.0 AND minimum_medoid_consistency <= 1.0), ambiguity_margin DOUBLE PRECISION NOT NULL CHECK (ambiguity_margin >= 0.0 AND ambiguity_margin <= 1.0), hard_cut_policy TEXT NOT NULL CHECK (hard_cut_policy IN ('reject', 'require_continuity', 'allow')), state_transition_policy TEXT NOT NULL CHECK (state_transition_policy IN ('strict_terminal', 'continuous_lifecycle', 'state_transition')), replay_policy TEXT NOT NULL CHECK (replay_policy IN ('separate_media_occurrences', 'allow_same_media_occurrence')), required_verifier TEXT NOT NULL, boundary_refinement_profile TEXT NOT NULL, clustering_algorithm TEXT NOT NULL CHECK (clustering_algorithm IN ('complete_link', 'medoid_complete_link')), profile_checksum TEXT NOT NULL, release_state TEXT NOT NULL CHECK (LENGTH(TRIM(release_state)) > 0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (profile_id, version));

CREATE TABLE observation_dedupe_decisions (dedupe_result_id TEXT NOT NULL, left_observation_id TEXT NOT NULL, right_observation_id TEXT NOT NULL, disposition TEXT NOT NULL CHECK (disposition IN ('fold', 'distinct', 'unresolved')), reason_code TEXT NOT NULL CHECK (LENGTH(TRIM(reason_code)) > 0), temporal_iou DOUBLE PRECISION NOT NULL CHECK (temporal_iou >= 0.0 AND temporal_iou <= 1.0), containment DOUBLE PRECISION NOT NULL CHECK (containment >= 0.0 AND containment <= 1.0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (dedupe_result_id, left_observation_id, right_observation_id), CHECK (left_observation_id <> right_observation_id));

CREATE TABLE observation_duplicate_members (dedupe_result_id TEXT NOT NULL, canonical_observation_id TEXT NOT NULL, member_observation_id TEXT NOT NULL, root_evidence_family_ids_json TEXT NOT NULL CHECK (LENGTH(TRIM(root_evidence_family_ids_json)) > 0), fold_reason TEXT NOT NULL CHECK (LENGTH(TRIM(fold_reason)) > 0), created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (dedupe_result_id, canonical_observation_id, member_observation_id));

CREATE TABLE verification_aggregates (verification_aggregate_id TEXT PRIMARY KEY, verification_status TEXT NOT NULL CHECK (verification_status IN ('confirmed', 'excluded', 'unresolved')), observation_ids_json TEXT NOT NULL CHECK (LENGTH(TRIM(observation_ids_json)) > 0), action_type TEXT NOT NULL, subject_refs_json TEXT NOT NULL DEFAULT '[]', object_refs_json TEXT NOT NULL DEFAULT '[]', supporting_evidence_ids_json TEXT NOT NULL CHECK (LENGTH(TRIM(supporting_evidence_ids_json)) > 0), contradicting_evidence_ids_json TEXT NOT NULL DEFAULT '[]', coverage_json TEXT NOT NULL CHECK (LENGTH(TRIM(coverage_json)) > 0), required_fields_coverage_json TEXT NOT NULL CHECK (LENGTH(TRIM(required_fields_coverage_json)) > 0), conflict_summary TEXT, verifier_model_version TEXT NOT NULL, provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE boundary_refinement_results (boundary_refinement_result_id TEXT PRIMARY KEY, original_start_ms BIGINT NOT NULL, original_end_ms BIGINT NOT NULL, refined_start_ms BIGINT NOT NULL, refined_end_ms BIGINT NOT NULL, boundary_precision TEXT NOT NULL CHECK (boundary_precision IN ('coarse', 'refined', 'exact')), temporal_evidence_refs_json TEXT NOT NULL DEFAULT '[]', refiner_model_version TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('succeeded', 'unresolved', 'invalid')), reason_code TEXT NOT NULL CHECK (LENGTH(TRIM(reason_code)) > 0), provenance_json TEXT NOT NULL CHECK (LENGTH(TRIM(provenance_json)) > 0), payload_json TEXT NOT NULL, created_at TEXT NOT NULL, CHECK (original_start_ms >= 0 AND original_end_ms > original_start_ms), CHECK (refined_start_ms >= 0 AND refined_end_ms > refined_start_ms), CHECK (status = 'succeeded' OR (refined_start_ms = original_start_ms AND refined_end_ms = original_end_ms AND boundary_precision = 'coarse')));

CREATE TABLE index_generations (generation_id TEXT PRIMARY KEY, scope_digest TEXT NOT NULL, base_index_revision TEXT NOT NULL, channel TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('building', 'validating', 'ready', 'failed')), payload_json TEXT NOT NULL);

CREATE TABLE embedding_records (embedding_record_id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL, generation_id TEXT NOT NULL, scope_digest TEXT NOT NULL, primary_key TEXT NOT NULL UNIQUE, status TEXT NOT NULL CHECK (status IN ('pending', 'projecting', 'projection_pending', 'ready', 'stale', 'invalid', 'failed_retryable', 'unavailable')), payload_json TEXT NOT NULL, UNIQUE (generation_id, evidence_id), UNIQUE (embedding_record_id, generation_id, primary_key));

CREATE TABLE vector_index_entries (vector_index_entry_id TEXT PRIMARY KEY, embedding_record_id TEXT NOT NULL UNIQUE, generation_id TEXT NOT NULL, primary_key TEXT NOT NULL UNIQUE, vector_checksum TEXT NOT NULL, write_status TEXT NOT NULL CHECK (write_status IN ('ready', 'invalid', 'projection_pending')), payload_json TEXT NOT NULL);

CREATE TABLE index_manifests (manifest_id TEXT PRIMARY KEY, generation_id TEXT NOT NULL UNIQUE, status TEXT NOT NULL CHECK (status IN ('building', 'validating', 'ready', 'failed')), payload_json TEXT NOT NULL);

CREATE TABLE base_index_revisions (base_index_revision TEXT PRIMARY KEY, scope_digest TEXT NOT NULL, payload_json TEXT NOT NULL);

CREATE TABLE active_index_revisions (scope_digest TEXT PRIMARY KEY, base_index_revision TEXT NOT NULL);

CREATE TABLE index_publication_history (publication_id BIGINT PRIMARY KEY GENERATED BY DEFAULT AS IDENTITY, scope_digest TEXT NOT NULL, base_index_revision TEXT NOT NULL, predecessor TEXT, published_at TEXT NOT NULL);

CREATE TABLE index_cleanup_queue (generation_id TEXT NOT NULL, primary_key TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('protected', 'review_required')), PRIMARY KEY (generation_id, primary_key, reason));

CREATE TABLE causal_query_snapshots (run_id TEXT PRIMARY KEY, query_snapshot_id TEXT NOT NULL, snapshot_digest TEXT NOT NULL, config_digest TEXT NOT NULL, snapshot_json TEXT NOT NULL, config_json TEXT NOT NULL);

CREATE TABLE causal_query_records (run_id TEXT NOT NULL, record_kind TEXT NOT NULL CHECK (record_kind IN ('overlay', 'anchor', 'packet', 'sufficiency', 'answer', 'ranking', 'embedding', 'temporal', 'model')), record_id TEXT NOT NULL, content_digest TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY (run_id, record_kind, record_id));

CREATE TABLE scheduler_config (singleton BIGINT PRIMARY KEY CHECK (singleton = 1), payload TEXT NOT NULL);

CREATE TABLE scheduler_batches (batch_id TEXT PRIMARY KEY, request_digest TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, cancel_reason TEXT);

CREATE TABLE scheduler_work (work_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed_retryable', 'failed_terminal', 'partial', 'deadline_exceeded', 'cancelled', 'orphaned')), attempt BIGINT NOT NULL DEFAULT 0 CHECK (attempt >= 0), version BIGINT NOT NULL DEFAULT 0 CHECK (version >= 0), owner TEXT, fence BIGINT NOT NULL DEFAULT 0, expires_at DOUBLE PRECISION, available_at DOUBLE PRECISION NOT NULL, created_at DOUBLE PRECISION NOT NULL, reason TEXT, output_digest TEXT, cancel_reason TEXT);

CREATE TABLE scheduler_batch_items (batch_id TEXT NOT NULL, work_id TEXT NOT NULL, PRIMARY KEY (batch_id, work_id));

CREATE TABLE scheduler_dependencies (work_id TEXT NOT NULL, dependency_id TEXT NOT NULL, PRIMARY KEY (work_id, dependency_id), CHECK (work_id <> dependency_id));

CREATE TABLE scheduler_leases (lease_id TEXT PRIMARY KEY, work_id TEXT, resource TEXT NOT NULL, owner TEXT NOT NULL, fence BIGINT NOT NULL, capacity BIGINT NOT NULL CHECK (capacity > 0), expires_at DOUBLE PRECISION NOT NULL, heartbeat_at DOUBLE PRECISION NOT NULL, deadline DOUBLE PRECISION NOT NULL, release_reason TEXT);

CREATE TABLE scheduler_lease_cleanup (lease_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK (state IN ('cleanup', 'revocation_pending', 'quarantined', 'confirmed')), started_at DOUBLE PRECISION NOT NULL, heartbeat_at DOUBLE PRECISION NOT NULL, confirmation_ref TEXT, confirmed_at DOUBLE PRECISION, CHECK ((state = 'confirmed') = (NOT confirmation_ref IS NULL AND NOT confirmed_at IS NULL)));

CREATE TABLE scheduler_checkpoints (sequence BIGINT PRIMARY KEY GENERATED BY DEFAULT AS IDENTITY, checkpoint_id TEXT NOT NULL UNIQUE, work_id TEXT NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL);

CREATE TABLE scheduler_fairness (subject TEXT PRIMARY KEY, served DOUBLE PRECISION NOT NULL CHECK (served >= 0));

CREATE TABLE scheduler_publications (batch_id TEXT NOT NULL, scope_digest TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'staging', reason TEXT, PRIMARY KEY (batch_id, scope_digest));

CREATE TABLE scheduler_events (sequence BIGINT PRIMARY KEY GENERATED BY DEFAULT AS IDENTITY, work_id TEXT NOT NULL, attempt BIGINT NOT NULL, event TEXT NOT NULL, payload TEXT NOT NULL, delivered BIGINT NOT NULL DEFAULT 0 CHECK (delivered IN (0, 1)));

CREATE TABLE "agent_definitions" (definition_hash TEXT PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL, schema_version TEXT NOT NULL, definition_json TEXT NOT NULL, scope_digest TEXT NOT NULL, permission_policy_id TEXT NOT NULL, model_id TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (name, version, scope_digest));

CREATE TABLE rollout_audit (event_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, event_type TEXT NOT NULL, payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE release_checkpoints (checkpoint_key TEXT PRIMARY KEY, scope_key TEXT NOT NULL, step TEXT NOT NULL, payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE app_videos (id TEXT PRIMARY KEY, name TEXT NOT NULL, storage_key TEXT NOT NULL UNIQUE, checksum TEXT NOT NULL, size_bytes BIGINT NOT NULL CHECK (size_bytes > 0), duration_ms BIGINT CHECK (duration_ms >= 0), status TEXT NOT NULL DEFAULT 'uploaded', revision_id TEXT, metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);

CREATE TABLE app_queries (id TEXT PRIMARY KEY, video_id TEXT NOT NULL, question TEXT NOT NULL CHECK (LENGTH(TRIM(question)) > 0), status TEXT NOT NULL DEFAULT 'pending', answer TEXT, citations TEXT NOT NULL DEFAULT '[]', gaps TEXT NOT NULL DEFAULT '[]', run_id TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE (video_id, id));

CREATE TABLE app_jobs (id TEXT PRIMARY KEY, video_id TEXT NOT NULL, query_id TEXT, kind TEXT NOT NULL CHECK (kind IN ('analysis', 'query')), status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled', 'interrupted')), stage TEXT NOT NULL DEFAULT 'queued', progress DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1), error TEXT, retryable BIGINT NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)), cancel_requested BIGINT NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)), created_at TEXT NOT NULL, updated_at TEXT NOT NULL, CHECK ((kind = 'analysis' AND query_id IS NULL) OR (kind = 'query' AND NOT query_id IS NULL)));

CREATE TABLE app_evidence (id TEXT PRIMARY KEY, video_id TEXT NOT NULL, start_ms BIGINT NOT NULL CHECK (start_ms >= 0), end_ms BIGINT NOT NULL CHECK (end_ms >= start_ms), description TEXT NOT NULL, thumbnail_key TEXT, artifact_id TEXT, modality TEXT NOT NULL DEFAULT 'video');

ALTER TABLE "contract_fixture_digests" ADD FOREIGN KEY (contract_name, schema_version) REFERENCES contract_catalog (contract_name, schema_version);

ALTER TABLE "original_videos" ADD FOREIGN KEY (tenant_id, organization_id, video_id, active_original_revision_id) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id);

ALTER TABLE "original_videos" ADD FOREIGN KEY (tenant_id, organization_id, video_id, expected_previous_revision_id) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id);

ALTER TABLE "original_video_revisions" ADD FOREIGN KEY (tenant_id, organization_id, video_id) REFERENCES original_videos (tenant_id, organization_id, video_id);

ALTER TABLE "original_video_revisions" ADD FOREIGN KEY (policy_snapshot_id) REFERENCES processing_policy_snapshots (policy_snapshot_id);

ALTER TABLE "media_revision_publications" ADD FOREIGN KEY (tenant_id, organization_id, video_id) REFERENCES original_videos (tenant_id, organization_id, video_id);

ALTER TABLE "media_revision_publications" ADD FOREIGN KEY (tenant_id, organization_id, video_id, expected_previous_revision_id) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id);

ALTER TABLE "media_revision_publications" ADD FOREIGN KEY (tenant_id, organization_id, video_id, previous_revision_id) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id);

ALTER TABLE "media_revision_publications" ADD FOREIGN KEY (tenant_id, organization_id, video_id, active_revision_id) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id);

ALTER TABLE "physical_artifacts" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id, source_checksum, timeline_version);

ALTER TABLE "physical_segments" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, artifact_id) REFERENCES physical_artifacts (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, artifact_id);

ALTER TABLE "physical_segments" ADD FOREIGN KEY (policy_snapshot_id) REFERENCES processing_policy_snapshots (policy_snapshot_id);

ALTER TABLE "physical_segments" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id, source_checksum, timeline_version);

ALTER TABLE "analysis_window_mappings" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, physical_segment_id) REFERENCES physical_segments (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, physical_segment_id);

ALTER TABLE "analysis_window_mappings" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id, source_checksum, timeline_version);

ALTER TABLE "original_pts_mappings" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, physical_segment_id) REFERENCES physical_segments (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, physical_segment_id);

ALTER TABLE "original_pts_mappings" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, analysis_window_id, timestamp_mapping_version) REFERENCES analysis_window_mappings (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version, analysis_window_id, timestamp_mapping_version);

ALTER TABLE "original_pts_mappings" ADD FOREIGN KEY (tenant_id, organization_id, video_id, original_video_revision_id, source_checksum, timeline_version) REFERENCES original_video_revisions (tenant_id, organization_id, video_id, revision_id, source_checksum, timeline_version);

ALTER TABLE "artifact_leases" ADD FOREIGN KEY (tenant_id, organization_id, video_id, artifact_id) REFERENCES physical_artifacts (tenant_id, organization_id, video_id, artifact_id);

ALTER TABLE "active_artifact_references" ADD FOREIGN KEY (tenant_id, organization_id, video_id, artifact_id) REFERENCES physical_artifacts (tenant_id, organization_id, video_id, artifact_id);

ALTER TABLE "agent_runs" ADD FOREIGN KEY (run_id) REFERENCES run_id_reservations (run_id);

ALTER TABLE "agent_runs" ADD FOREIGN KEY (definition_hash) REFERENCES agent_definitions (definition_hash);

ALTER TABLE "agent_runs" ADD FOREIGN KEY (parent_run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "agent_runs" ADD FOREIGN KEY (reexecutes_run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "tool_calls" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "tool_attempts" ADD FOREIGN KEY (tool_call_id) REFERENCES tool_calls (tool_call_id);

ALTER TABLE "tool_attempts" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "tool_attempts" ADD FOREIGN KEY (run_id, tool_call_id) REFERENCES tool_calls (run_id, tool_call_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (tool_call_id) REFERENCES tool_calls (tool_call_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (attempt_id) REFERENCES tool_attempts (attempt_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (run_id, tool_call_id) REFERENCES tool_calls (run_id, tool_call_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (run_id, attempt_id) REFERENCES tool_attempts (run_id, attempt_id);

ALTER TABLE "provider_calls" ADD FOREIGN KEY (run_id, tool_call_id, attempt_id) REFERENCES tool_attempts (run_id, tool_call_id, attempt_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (tool_call_id) REFERENCES tool_calls (tool_call_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (attempt_id) REFERENCES tool_attempts (attempt_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (run_id, tool_call_id) REFERENCES tool_calls (run_id, tool_call_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (run_id, attempt_id) REFERENCES tool_attempts (run_id, attempt_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (run_id, tool_call_id, attempt_id) REFERENCES tool_attempts (run_id, tool_call_id, attempt_id);

ALTER TABLE "agent_ledger" ADD FOREIGN KEY (run_id, provider_name, provider_call_id) REFERENCES provider_calls (run_id, provider_name, provider_call_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (parent_entry_id) REFERENCES transcript_entries (transcript_entry_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (tool_call_id) REFERENCES tool_calls (tool_call_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (attempt_id) REFERENCES tool_attempts (attempt_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (run_id, tool_call_id) REFERENCES tool_calls (run_id, tool_call_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (run_id, attempt_id) REFERENCES tool_attempts (run_id, attempt_id);

ALTER TABLE "transcript_entries" ADD FOREIGN KEY (run_id, tool_call_id, attempt_id) REFERENCES tool_attempts (run_id, tool_call_id, attempt_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (tool_call_id) REFERENCES tool_calls (tool_call_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (attempt_id) REFERENCES tool_attempts (attempt_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (run_id, tool_call_id) REFERENCES tool_calls (run_id, tool_call_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (run_id, attempt_id) REFERENCES tool_attempts (run_id, attempt_id);

ALTER TABLE "observation_artifact_refs" ADD FOREIGN KEY (run_id, tool_call_id, attempt_id) REFERENCES tool_attempts (run_id, tool_call_id, attempt_id);

ALTER TABLE "preprocessing_scan_manifests" ADD FOREIGN KEY (original_video_revision_id) REFERENCES original_video_revisions (revision_id);

ALTER TABLE "preprocessing_motion_peak_groups" ADD FOREIGN KEY (scan_manifest_id) REFERENCES preprocessing_scan_manifests (scan_manifest_id);

ALTER TABLE "preprocessing_segment_plans" ADD FOREIGN KEY (scan_manifest_id) REFERENCES preprocessing_scan_manifests (scan_manifest_id);

ALTER TABLE "preprocessing_segment_plans" ADD FOREIGN KEY (original_video_revision_id) REFERENCES original_video_revisions (revision_id);

ALTER TABLE "preprocessing_segments" ADD FOREIGN KEY (segment_plan_id) REFERENCES preprocessing_segment_plans (segment_plan_id);

ALTER TABLE "processing_shards" ADD FOREIGN KEY (segment_plan_id) REFERENCES preprocessing_segment_plans (segment_plan_id);

ALTER TABLE "processing_shards" ADD FOREIGN KEY (segment_id) REFERENCES preprocessing_segments (segment_id);

ALTER TABLE "analysis_windows" ADD FOREIGN KEY (processing_shard_id) REFERENCES processing_shards (processing_shard_id);

ALTER TABLE "frame_selection_batches" ADD FOREIGN KEY (analysis_window_id) REFERENCES analysis_windows (analysis_window_id);

ALTER TABLE "frame_selections" ADD FOREIGN KEY (frame_selection_batch_id) REFERENCES frame_selection_batches (frame_selection_batch_id);

ALTER TABLE "preprocessing_jobs" ADD FOREIGN KEY (original_video_revision_id) REFERENCES original_video_revisions (revision_id);

ALTER TABLE "preprocessing_jobs" ADD FOREIGN KEY (policy_snapshot_id) REFERENCES processing_policy_snapshots (policy_snapshot_id);

ALTER TABLE "preprocessing_checkpoints" ADD FOREIGN KEY (job_id) REFERENCES preprocessing_jobs (job_id);

ALTER TABLE "preprocessing_checkpoints" ADD FOREIGN KEY (original_video_revision_id) REFERENCES original_video_revisions (revision_id);

ALTER TABLE "occurrence_cluster_decisions" ADD FOREIGN KEY (observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "occurrence_cluster_decisions" ADD FOREIGN KEY (medoid_observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "event_occurrences" ADD FOREIGN KEY (canonical_event_id) REFERENCES canonical_events (canonical_event_id);

ALTER TABLE "event_occurrences" ADD FOREIGN KEY (verification_aggregate_id) REFERENCES verification_aggregates (verification_aggregate_id);

ALTER TABLE "event_occurrences" ADD FOREIGN KEY (boundary_refinement_result_id) REFERENCES boundary_refinement_results (boundary_refinement_result_id);

ALTER TABLE "event_occurrences" ADD FOREIGN KEY (cluster_decision_id) REFERENCES occurrence_cluster_decisions (cluster_decision_id);

ALTER TABLE "occurrence_members" ADD FOREIGN KEY (occurrence_revision_id) REFERENCES event_occurrences (occurrence_revision_id);

ALTER TABLE "occurrence_members" ADD FOREIGN KEY (observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "evidence_spans" ADD FOREIGN KEY (occurrence_revision_id) REFERENCES event_occurrences (occurrence_revision_id);

ALTER TABLE "observation_dedupe_decisions" ADD FOREIGN KEY (left_observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "observation_dedupe_decisions" ADD FOREIGN KEY (right_observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "observation_duplicate_members" ADD FOREIGN KEY (canonical_observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "observation_duplicate_members" ADD FOREIGN KEY (member_observation_id) REFERENCES action_observations (observation_id);

ALTER TABLE "embedding_records" ADD FOREIGN KEY (evidence_id) REFERENCES evidence_spans (evidence_span_id);

ALTER TABLE "embedding_records" ADD FOREIGN KEY (generation_id) REFERENCES index_generations (generation_id);

ALTER TABLE "vector_index_entries" ADD FOREIGN KEY (embedding_record_id, generation_id, primary_key) REFERENCES embedding_records (embedding_record_id, generation_id, primary_key);

ALTER TABLE "index_manifests" ADD FOREIGN KEY (generation_id) REFERENCES index_generations (generation_id);

ALTER TABLE "active_index_revisions" ADD FOREIGN KEY (base_index_revision) REFERENCES base_index_revisions (base_index_revision);

ALTER TABLE "index_publication_history" ADD FOREIGN KEY (base_index_revision) REFERENCES base_index_revisions (base_index_revision);

ALTER TABLE "index_cleanup_queue" ADD FOREIGN KEY (generation_id) REFERENCES index_generations (generation_id);

ALTER TABLE "causal_query_snapshots" ADD FOREIGN KEY (run_id) REFERENCES agent_runs (run_id);

ALTER TABLE "causal_query_records" ADD FOREIGN KEY (run_id) REFERENCES causal_query_snapshots (run_id);

ALTER TABLE "scheduler_batch_items" ADD FOREIGN KEY (batch_id) REFERENCES scheduler_batches (batch_id);

ALTER TABLE "scheduler_batch_items" ADD FOREIGN KEY (work_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "scheduler_dependencies" ADD FOREIGN KEY (work_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "scheduler_dependencies" ADD FOREIGN KEY (dependency_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "scheduler_leases" ADD FOREIGN KEY (work_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "scheduler_lease_cleanup" ADD FOREIGN KEY (lease_id) REFERENCES scheduler_leases (lease_id);

ALTER TABLE "scheduler_checkpoints" ADD FOREIGN KEY (work_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "scheduler_publications" ADD FOREIGN KEY (batch_id) REFERENCES scheduler_batches (batch_id);

ALTER TABLE "scheduler_events" ADD FOREIGN KEY (work_id) REFERENCES scheduler_work (work_id);

ALTER TABLE "app_queries" ADD FOREIGN KEY (video_id) REFERENCES app_videos (id);

ALTER TABLE "app_jobs" ADD FOREIGN KEY (video_id) REFERENCES app_videos (id);

ALTER TABLE "app_jobs" ADD FOREIGN KEY (video_id, query_id) REFERENCES app_queries (video_id, id);

ALTER TABLE "app_evidence" ADD FOREIGN KEY (video_id) REFERENCES app_videos (id);

CREATE INDEX idx_contract_fixture_contract ON contract_fixture_digests(contract_name NULLS FIRST, schema_version NULLS FIRST);

CREATE INDEX idx_policy_snapshot_config ON processing_policy_snapshots(config_hash NULLS FIRST, sampling_profile_hash NULLS FIRST);

CREATE INDEX idx_original_revision_lookup ON original_video_revisions(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, revision_id NULLS FIRST, source_checksum NULLS FIRST, timeline_version NULLS FIRST);

CREATE INDEX idx_original_revision_status ON original_video_revisions(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, status NULLS FIRST);

CREATE INDEX idx_media_publication_lineage ON media_revision_publications(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, publication_sequence NULLS FIRST);

CREATE INDEX idx_physical_artifact_cleanup ON physical_artifacts(cleanup_status NULLS FIRST, retention_until NULLS FIRST, ref_count NULLS FIRST);

CREATE INDEX idx_physical_segment_cache ON physical_segments(cache_status NULLS FIRST, expires_at NULLS FIRST, ref_count NULLS FIRST);

CREATE INDEX idx_analysis_window_global_range ON analysis_window_mappings(original_video_revision_id NULLS FIRST, global_start_ms NULLS FIRST, global_end_ms NULLS FIRST);

CREATE UNIQUE INDEX uq_original_pts_analysis_window ON original_pts_mappings(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, original_video_revision_id NULLS FIRST, source_checksum NULLS FIRST, timeline_version NULLS FIRST, analysis_window_id NULLS FIRST, local_pts NULLS FIRST, timestamp_mapping_version NULLS FIRST) WHERE NOT analysis_window_id IS NULL;

CREATE INDEX idx_original_pts_global_lookup ON original_pts_mappings(original_video_revision_id NULLS FIRST, timestamp_mapping_version NULLS FIRST, global_ms NULLS FIRST);

CREATE INDEX idx_artifact_lease_activity ON artifact_leases(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, artifact_id NULLS FIRST, expires_at NULLS FIRST, released_at NULLS FIRST);

CREATE INDEX idx_active_artifact_reference ON active_artifact_references(tenant_id NULLS FIRST, organization_id NULLS FIRST, video_id NULLS FIRST, artifact_id NULLS FIRST, reference_type NULLS FIRST, released_at NULLS FIRST);

CREATE UNIQUE INDEX uq_run_id_reservation_idempotency ON run_id_reservations(idempotency_key NULLS FIRST) WHERE NOT idempotency_key IS NULL;

CREATE INDEX idx_run_id_reservation_request ON run_id_reservations(request_id NULLS FIRST, reserved_at NULLS FIRST);

CREATE INDEX idx_agent_runs_request ON agent_runs(request_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_agent_runs_status ON agent_runs(status NULLS FIRST, heartbeat_at NULLS FIRST);

CREATE INDEX idx_agent_runs_parent ON agent_runs(parent_run_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_agent_runs_reexecute ON agent_runs(reexecutes_run_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_agent_runs_lease ON agent_runs(lease_id NULLS FIRST) WHERE NOT lease_id IS NULL;

CREATE UNIQUE INDEX uq_tool_calls_run_idempotency ON tool_calls(run_id NULLS FIRST, idempotency_key NULLS FIRST) WHERE NOT idempotency_key IS NULL;

CREATE INDEX idx_tool_calls_dimensions ON tool_calls(run_id NULLS FIRST, phase_id NULLS FIRST, tool_name NULLS FIRST, provider_name NULLS FIRST, resource_class NULLS FIRST);

CREATE INDEX idx_tool_calls_status ON tool_calls(run_id NULLS FIRST, status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_tool_calls_lease ON tool_calls(lease_id NULLS FIRST) WHERE NOT lease_id IS NULL;

CREATE INDEX idx_tool_attempts_run ON tool_attempts(run_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_tool_attempts_status ON tool_attempts(status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_tool_attempts_provider ON tool_attempts(provider_call_id NULLS FIRST);

CREATE INDEX idx_tool_attempts_resource ON tool_attempts(resource_id NULLS FIRST, lease_id NULLS FIRST);

CREATE INDEX idx_provider_calls_attempt ON provider_calls(run_id NULLS FIRST, attempt_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_provider_calls_status ON provider_calls(run_id NULLS FIRST, status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_provider_calls_resource ON provider_calls(resource_id NULLS FIRST, lease_id NULLS FIRST);

CREATE UNIQUE INDEX uq_agent_ledger_terminal_subject ON agent_ledger(run_id NULLS FIRST, subject_kind NULLS FIRST, subject_id NULLS FIRST) WHERE status IN ('succeeded', 'provider_unavailable', 'failed_retryable', 'failed_terminal', 'budget_exhausted', 'deadline_exceeded', 'cancelled', 'orphaned');

CREATE INDEX idx_agent_ledger_run_phase ON agent_ledger(run_id NULLS FIRST, phase_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_agent_ledger_tool ON agent_ledger(run_id NULLS FIRST, tool_name NULLS FIRST, tool_call_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_agent_ledger_attempt ON agent_ledger(run_id NULLS FIRST, attempt_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_agent_ledger_provider ON agent_ledger(run_id NULLS FIRST, provider_name NULLS FIRST, provider_call_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_agent_ledger_resource ON agent_ledger(run_id NULLS FIRST, resource_class NULLS FIRST, resource_id NULLS FIRST, lease_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_transcript_run_trace ON transcript_entries(run_id NULLS FIRST, trace_id NULLS FIRST, branch_id NULLS FIRST, sequence_no NULLS FIRST);

CREATE INDEX idx_transcript_tool ON transcript_entries(tool_call_id NULLS FIRST, attempt_id NULLS FIRST);

CREATE INDEX idx_transcript_artifact ON transcript_entries(artifact_id NULLS FIRST) WHERE NOT artifact_id IS NULL;

CREATE INDEX idx_observation_refs_run ON observation_artifact_refs(run_id NULLS FIRST, trace_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_observation_refs_artifact ON observation_artifact_refs(artifact_id NULLS FIRST, content_digest NULLS FIRST);

CREATE INDEX idx_observation_refs_tool ON observation_artifact_refs(tool_call_id NULLS FIRST, attempt_id NULLS FIRST);

CREATE INDEX idx_observation_refs_lease ON observation_artifact_refs(lease_id NULLS FIRST) WHERE NOT lease_id IS NULL;

CREATE INDEX idx_preprocessing_scan_revision ON preprocessing_scan_manifests(original_video_revision_id NULLS FIRST, source_checksum NULLS FIRST, timeline_version NULLS FIRST, status NULLS FIRST);

CREATE INDEX idx_preprocessing_peak_manifest ON preprocessing_motion_peak_groups(scan_manifest_id NULLS FIRST, representative_timestamp_ms NULLS FIRST);

CREATE INDEX idx_action_observations_video_timeline_range ON action_observations(video_id NULLS FIRST, timeline_version NULLS FIRST, global_start_ms NULLS FIRST, global_end_ms NULLS FIRST);

CREATE INDEX idx_action_observations_revision_status ON action_observations(video_id NULLS FIRST, original_video_revision_id NULLS FIRST, status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_action_observations_window ON action_observations(analysis_window_id NULLS FIRST, processing_shard_id NULLS FIRST);

CREATE INDEX idx_action_observations_idempotency ON action_observations(idempotency_key NULLS FIRST);

CREATE INDEX idx_action_observations_digest ON action_observations(observation_digest NULLS FIRST);

CREATE INDEX idx_occurrence_cluster_decisions_video_timeline_status ON occurrence_cluster_decisions(video_id NULLS FIRST, timeline_version NULLS FIRST, decision_status NULLS FIRST);

CREATE INDEX idx_occurrence_cluster_decisions_observation ON occurrence_cluster_decisions(observation_id NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_occurrence_cluster_decisions_idempotency ON occurrence_cluster_decisions(idempotency_key NULLS FIRST);

CREATE INDEX idx_canonical_events_type_review ON canonical_events(normalized_event_type NULLS FIRST, review_status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_canonical_events_id ON canonical_events(canonical_event_id NULLS FIRST);

CREATE INDEX idx_event_occurrences_video_timeline_range ON event_occurrences(video_id NULLS FIRST, timeline_version NULLS FIRST, start_ms NULLS FIRST, end_ms NULLS FIRST);

CREATE INDEX idx_event_occurrences_action_status_stale_start ON event_occurrences(video_id NULLS FIRST, action_type NULLS FIRST, verification_status NULLS FIRST, stale_status NULLS FIRST, start_ms NULLS FIRST);

CREATE INDEX idx_event_occurrences_canonical_event ON event_occurrences(canonical_event_id NULLS FIRST, video_id NULLS FIRST, start_ms NULLS FIRST);

CREATE INDEX idx_event_occurrences_idempotency ON event_occurrences(idempotency_key NULLS FIRST);

CREATE INDEX idx_occurrence_members_observation_revision ON occurrence_members(observation_id NULLS FIRST, occurrence_revision_id NULLS FIRST);

CREATE INDEX idx_evidence_spans_video_timeline_range ON evidence_spans(video_id NULLS FIRST, timeline_version NULLS FIRST, start_ms NULLS FIRST, end_ms NULLS FIRST);

CREATE INDEX idx_evidence_spans_occurrence ON evidence_spans(occurrence_revision_id NULLS FIRST, stale_status NULLS FIRST);

CREATE INDEX idx_evidence_spans_root_family ON evidence_spans(root_evidence_family_id NULLS FIRST, video_id NULLS FIRST, start_ms NULLS FIRST);

CREATE INDEX idx_evidence_spans_idempotency ON evidence_spans(idempotency_key NULLS FIRST);

CREATE INDEX idx_action_merge_profiles_category_release ON action_merge_profiles(action_category NULLS FIRST, release_state NULLS FIRST, version NULLS FIRST);

CREATE INDEX idx_observation_dedupe_decisions_pair ON observation_dedupe_decisions(left_observation_id NULLS FIRST, right_observation_id NULLS FIRST);

CREATE INDEX idx_observation_duplicate_members_canonical ON observation_duplicate_members(canonical_observation_id NULLS FIRST, member_observation_id NULLS FIRST);

CREATE INDEX idx_verification_aggregates_status_action ON verification_aggregates(verification_status NULLS FIRST, action_type NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_boundary_refinement_results_status ON boundary_refinement_results(status NULLS FIRST, original_start_ms NULLS FIRST, original_end_ms NULLS FIRST);

CREATE INDEX idx_generation_scope ON index_generations(scope_digest NULLS FIRST, base_index_revision NULLS FIRST);

CREATE INDEX causal_query_records_kind ON causal_query_records(run_id NULLS FIRST, record_kind NULLS FIRST);

CREATE INDEX scheduler_ready ON scheduler_work(status NULLS FIRST, available_at NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX scheduler_live_leases ON scheduler_leases(resource NULLS FIRST, release_reason NULLS FIRST, expires_at NULLS FIRST);

CREATE INDEX scheduler_checkpoint_work ON scheduler_checkpoints(work_id NULLS FIRST, sequence NULLS FIRST);

CREATE INDEX idx_rollout_audit_scope ON rollout_audit(scope_key NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX idx_release_checkpoints_scope ON release_checkpoints(scope_key NULLS FIRST, step NULLS FIRST);

CREATE INDEX app_queries_video ON app_queries(video_id NULLS FIRST, created_at NULLS FIRST);

CREATE UNIQUE INDEX app_jobs_active_analysis ON app_jobs(video_id NULLS FIRST) WHERE kind = 'analysis' AND status IN ('pending', 'running');

CREATE UNIQUE INDEX app_jobs_active_query ON app_jobs(query_id NULLS FIRST) WHERE kind = 'query' AND status IN ('pending', 'running');

CREATE INDEX app_jobs_state ON app_jobs(status NULLS FIRST, created_at NULLS FIRST);

CREATE INDEX app_evidence_video ON app_evidence(video_id NULLS FIRST, start_ms NULLS FIRST, id NULLS FIRST);

CREATE FUNCTION xihe_append_only() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = TG_ARGV[0]; END; $xihe$;

CREATE FUNCTION xihe_revision_identity_immutable() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = TG_ARGV[0]; END; $xihe$;

CREATE TRIGGER "trg_policy_snapshots_immutable_update" BEFORE UPDATE ON "processing_policy_snapshots" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('processing policy snapshots are immutable');

CREATE TRIGGER "trg_policy_snapshots_immutable_delete" BEFORE DELETE ON "processing_policy_snapshots" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('processing policy snapshots are immutable');

CREATE TRIGGER "trg_original_revision_immutable_update" BEFORE UPDATE OF "revision_id", "tenant_id", "organization_id", "video_id", "source_checksum", "storage_checksum", "media_fingerprint", "timeline_version", "policy_snapshot_id", "policy_config_hash", "sampling_profile_hash", "storage_key", "duration_ms", "source_timebase", "provenance_json", "created_at" ON "original_video_revisions" FOR EACH ROW EXECUTE FUNCTION "xihe_revision_identity_immutable"('original video revision identity is immutable');

CREATE TRIGGER "trg_original_revision_immutable_delete" BEFORE DELETE ON "original_video_revisions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('original video revisions preserve lineage');

CREATE TRIGGER "trg_media_publication_append_only_update" BEFORE UPDATE ON "media_revision_publications" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('media revision publication lineage is append-only');

CREATE TRIGGER "trg_media_publication_append_only_delete" BEFORE DELETE ON "media_revision_publications" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('media revision publication lineage is append-only');

CREATE TRIGGER "agent_ledger_no_update" BEFORE UPDATE ON "agent_ledger" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('agent ledger is append-only');

CREATE TRIGGER "agent_ledger_no_delete" BEFORE DELETE ON "agent_ledger" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('agent ledger is append-only');

CREATE TRIGGER "transcript_entries_no_update" BEFORE UPDATE ON "transcript_entries" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('transcript entries are append-only');

CREATE TRIGGER "transcript_entries_no_delete" BEFORE DELETE ON "transcript_entries" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('transcript entries are append-only');

CREATE TRIGGER "observation_artifact_refs_no_update" BEFORE UPDATE ON "observation_artifact_refs" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation artifact references are append-only');

CREATE TRIGGER "observation_artifact_refs_no_delete" BEFORE DELETE ON "observation_artifact_refs" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation artifact references are append-only');

CREATE TRIGGER "trg_scan_manifests_append_only_update" BEFORE UPDATE ON "preprocessing_scan_manifests" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('scan manifests are immutable');

CREATE TRIGGER "trg_scan_manifests_append_only_delete" BEFORE DELETE ON "preprocessing_scan_manifests" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('scan manifests preserve lineage');

CREATE TRIGGER "trg_segment_plans_append_only_update" BEFORE UPDATE ON "preprocessing_segment_plans" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('segment plans are immutable');

CREATE TRIGGER "trg_segment_plans_append_only_delete" BEFORE DELETE ON "preprocessing_segment_plans" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('segment plans preserve lineage');

CREATE TRIGGER "trg_action_observations_append_only_update" BEFORE UPDATE ON "action_observations" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('action observations are append-only');

CREATE TRIGGER "trg_action_observations_append_only_delete" BEFORE DELETE ON "action_observations" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('action observations preserve lineage');

CREATE TRIGGER "trg_observation_dedupe_decisions_append_only_update" BEFORE UPDATE ON "observation_dedupe_decisions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation dedupe decisions are append-only');

CREATE TRIGGER "trg_observation_dedupe_decisions_append_only_delete" BEFORE DELETE ON "observation_dedupe_decisions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation dedupe decisions preserve lineage');

CREATE TRIGGER "trg_observation_duplicate_members_append_only_update" BEFORE UPDATE ON "observation_duplicate_members" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation duplicate members are append-only');

CREATE TRIGGER "trg_observation_duplicate_members_append_only_delete" BEFORE DELETE ON "observation_duplicate_members" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('observation duplicate members preserve lineage');

CREATE TRIGGER "trg_verification_aggregates_append_only_update" BEFORE UPDATE ON "verification_aggregates" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('verification aggregates are append-only');

CREATE TRIGGER "trg_verification_aggregates_append_only_delete" BEFORE DELETE ON "verification_aggregates" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('verification aggregates preserve lineage');

CREATE TRIGGER "trg_boundary_refinement_results_append_only_update" BEFORE UPDATE ON "boundary_refinement_results" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('boundary refinement results are append-only');

CREATE TRIGGER "trg_boundary_refinement_results_append_only_delete" BEFORE DELETE ON "boundary_refinement_results" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('boundary refinement results preserve lineage');

CREATE TRIGGER "trg_occurrence_cluster_decisions_append_only_update" BEFORE UPDATE ON "occurrence_cluster_decisions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('occurrence cluster decisions are append-only');

CREATE TRIGGER "trg_occurrence_cluster_decisions_append_only_delete" BEFORE DELETE ON "occurrence_cluster_decisions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('occurrence cluster decisions preserve lineage');

CREATE TRIGGER "trg_canonical_events_append_only_update" BEFORE UPDATE ON "canonical_events" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('canonical events are append-only');

CREATE TRIGGER "trg_canonical_events_append_only_delete" BEFORE DELETE ON "canonical_events" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('canonical events preserve lineage');

CREATE TRIGGER "trg_event_occurrences_append_only_update" BEFORE UPDATE ON "event_occurrences" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('event occurrences are append-only');

CREATE TRIGGER "trg_event_occurrences_append_only_delete" BEFORE DELETE ON "event_occurrences" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('event occurrence revisions preserve lineage');

CREATE TRIGGER "trg_occurrence_members_append_only_update" BEFORE UPDATE ON "occurrence_members" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('occurrence members are append-only');

CREATE TRIGGER "trg_occurrence_members_append_only_delete" BEFORE DELETE ON "occurrence_members" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('occurrence members preserve lineage');

CREATE TRIGGER "trg_evidence_spans_append_only_update" BEFORE UPDATE ON "evidence_spans" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('evidence spans are append-only');

CREATE TRIGGER "trg_evidence_spans_append_only_delete" BEFORE DELETE ON "evidence_spans" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('evidence spans preserve lineage');

CREATE TRIGGER "trg_action_merge_profiles_append_only_update" BEFORE UPDATE ON "action_merge_profiles" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('action merge profiles are immutable');

CREATE TRIGGER "trg_action_merge_profiles_append_only_delete" BEFORE DELETE ON "action_merge_profiles" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('action merge profiles preserve lineage');

CREATE TRIGGER "agent_definitions_no_update" BEFORE UPDATE ON "agent_definitions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('agent definitions are immutable');

CREATE TRIGGER "agent_definitions_no_delete" BEFORE DELETE ON "agent_definitions" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('agent definitions are immutable');

CREATE FUNCTION "xihe_rollout_audit_no_replace"() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN IF EXISTS(SELECT 1 FROM rollout_audit WHERE event_id = NEW.event_id) THEN RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = 'rollout audit is append-only'; END IF; RETURN NEW; END; $xihe$;
CREATE TRIGGER "rollout_audit_no_replace" BEFORE INSERT ON "rollout_audit" FOR EACH ROW EXECUTE FUNCTION "xihe_rollout_audit_no_replace"();

CREATE FUNCTION "xihe_release_checkpoint_no_replace"() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN IF EXISTS(SELECT 1 FROM release_checkpoints WHERE checkpoint_key = NEW.checkpoint_key) THEN RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = 'release checkpoints are append-only'; END IF; RETURN NEW; END; $xihe$;
CREATE TRIGGER "release_checkpoint_no_replace" BEFORE INSERT ON "release_checkpoints" FOR EACH ROW EXECUTE FUNCTION "xihe_release_checkpoint_no_replace"();

CREATE TRIGGER "rollout_audit_no_update" BEFORE UPDATE ON "rollout_audit" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('rollout audit is append-only');

CREATE TRIGGER "rollout_audit_no_delete" BEFORE DELETE ON "rollout_audit" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('rollout audit preserves lineage');

CREATE TRIGGER "release_checkpoint_no_update" BEFORE UPDATE ON "release_checkpoints" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('release checkpoints are append-only');

CREATE TRIGGER "release_checkpoint_no_delete" BEFORE DELETE ON "release_checkpoints" FOR EACH ROW EXECUTE FUNCTION "xihe_append_only"('release checkpoints preserve lineage');
