CREATE TABLE run_id_reservations (
    run_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    idempotency_key TEXT,
    schema_version TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
    consumed_at TEXT
);

CREATE UNIQUE INDEX uq_run_id_reservation_idempotency
    ON run_id_reservations(idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX idx_run_id_reservation_request
    ON run_id_reservations(request_id, reserved_at);

CREATE TABLE agent_definitions (
    definition_hash TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    scope_digest TEXT NOT NULL,
    permission_policy_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (name, version)
);

CREATE TABLE agent_runs (
    run_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    idempotency_key TEXT,
    query_snapshot_id TEXT NOT NULL UNIQUE,
    query_snapshot_digest TEXT NOT NULL,
    query_snapshot_json TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    definition_name TEXT NOT NULL DEFAULT '',
    definition_version TEXT NOT NULL DEFAULT '',
    trace_id TEXT NOT NULL UNIQUE,
    scope_digest TEXT NOT NULL DEFAULT '',
    parent_run_id TEXT,
    reexecutes_run_id TEXT,
    replay_mode TEXT,
    status TEXT NOT NULL,
    reason_code TEXT,
    error_code TEXT,
    input_digest TEXT NOT NULL,
    output_digest TEXT,
    schema_version TEXT NOT NULL,
    budget_before_json TEXT NOT NULL,
    budget_after_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    lease_id TEXT,
    worker_id TEXT,
    deadline_at TEXT,
    heartbeat_at TEXT,
    cancel_requested_at TEXT,
    cancellation_reason TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (run_id) REFERENCES run_id_reservations(run_id),
    FOREIGN KEY (definition_hash) REFERENCES agent_definitions(definition_hash),
    FOREIGN KEY (parent_run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (reexecutes_run_id) REFERENCES agent_runs(run_id)
);

CREATE INDEX idx_agent_runs_request ON agent_runs(request_id, created_at);
CREATE INDEX idx_agent_runs_status ON agent_runs(status, heartbeat_at);
CREATE INDEX idx_agent_runs_parent ON agent_runs(parent_run_id, created_at);
CREATE INDEX idx_agent_runs_reexecute ON agent_runs(reexecutes_run_id, created_at);
CREATE INDEX idx_agent_runs_lease ON agent_runs(lease_id) WHERE lease_id IS NOT NULL;

CREATE TABLE tool_calls (
    tool_call_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    phase_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    provider_name TEXT,
    resource_class TEXT,
    resource_id TEXT,
    status TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    output_digest TEXT,
    schema_version TEXT NOT NULL,
    budget_ceiling_json TEXT NOT NULL,
    budget_before_json TEXT NOT NULL,
    budget_after_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    lease_id TEXT,
    idempotent INTEGER NOT NULL CHECK (idempotent IN (0, 1)),
    idempotency_key TEXT,
    identity_digest TEXT NOT NULL,
    reason_code TEXT,
    error_code TEXT,
    deadline_at TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    UNIQUE (run_id, tool_call_id)
);

CREATE UNIQUE INDEX uq_tool_calls_run_idempotency
    ON tool_calls(run_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX idx_tool_calls_dimensions
    ON tool_calls(run_id, phase_id, tool_name, provider_name, resource_class);
CREATE INDEX idx_tool_calls_status ON tool_calls(run_id, status, created_at);
CREATE INDEX idx_tool_calls_lease ON tool_calls(lease_id) WHERE lease_id IS NOT NULL;

CREATE TABLE tool_attempts (
    attempt_id TEXT PRIMARY KEY,
    tool_call_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    phase_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    provider_name TEXT,
    provider_call_id TEXT,
    resource_class TEXT,
    resource_id TEXT,
    status TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    output_digest TEXT,
    schema_version TEXT NOT NULL,
    budget_ceiling_json TEXT NOT NULL,
    budget_before_json TEXT NOT NULL,
    budget_after_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL CHECK (retry_count >= 0),
    lease_id TEXT,
    idempotent INTEGER NOT NULL CHECK (idempotent IN (0, 1)),
    idempotency_key TEXT,
    reason_code TEXT,
    error_code TEXT,
    deadline_at TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (tool_call_id) REFERENCES tool_calls(tool_call_id),
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (run_id, tool_call_id)
        REFERENCES tool_calls(run_id, tool_call_id),
    UNIQUE (tool_call_id, retry_count),
    UNIQUE (run_id, attempt_id),
    UNIQUE (run_id, tool_call_id, attempt_id)
);

CREATE INDEX idx_tool_attempts_run ON tool_attempts(run_id, created_at);
CREATE INDEX idx_tool_attempts_status ON tool_attempts(status, created_at);
CREATE INDEX idx_tool_attempts_provider ON tool_attempts(provider_call_id);
CREATE INDEX idx_tool_attempts_resource ON tool_attempts(resource_id, lease_id);

CREATE TABLE provider_calls (
    run_id TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    provider_call_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    phase_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    resource_class TEXT,
    resource_id TEXT,
    status TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    output_digest TEXT,
    schema_version TEXT NOT NULL,
    budget_ceiling_json TEXT NOT NULL,
    budget_before_json TEXT NOT NULL,
    budget_after_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL CHECK (retry_count >= 0),
    lease_id TEXT,
    reason_code TEXT,
    error_code TEXT,
    deadline_at TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    PRIMARY KEY (run_id, provider_name, provider_call_id),
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (tool_call_id) REFERENCES tool_calls(tool_call_id),
    FOREIGN KEY (attempt_id) REFERENCES tool_attempts(attempt_id),
    FOREIGN KEY (run_id, tool_call_id)
        REFERENCES tool_calls(run_id, tool_call_id),
    FOREIGN KEY (run_id, attempt_id)
        REFERENCES tool_attempts(run_id, attempt_id),
    FOREIGN KEY (run_id, tool_call_id, attempt_id)
        REFERENCES tool_attempts(run_id, tool_call_id, attempt_id)
);

CREATE INDEX idx_provider_calls_attempt
    ON provider_calls(run_id, attempt_id, created_at);
CREATE INDEX idx_provider_calls_status
    ON provider_calls(run_id, status, created_at);
CREATE INDEX idx_provider_calls_resource
    ON provider_calls(resource_id, lease_id);

CREATE TABLE agent_ledger (
    entry_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    sequence_no INTEGER NOT NULL CHECK (sequence_no > 0),
    subject_kind TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    phase TEXT,
    phase_id TEXT,
    tool_name TEXT,
    tool_call_id TEXT,
    attempt_id TEXT,
    provider_name TEXT,
    provider_call_id TEXT,
    resource_class TEXT,
    resource_id TEXT,
    input_digest TEXT NOT NULL,
    output_digest TEXT,
    schema_version TEXT NOT NULL,
    budget_before_json TEXT NOT NULL,
    budget_after_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    lease_id TEXT,
    idempotency_key TEXT,
    reason_code TEXT,
    error_code TEXT,
    metadata_json TEXT NOT NULL,
    previous_entry_digest TEXT,
    entry_digest TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (tool_call_id) REFERENCES tool_calls(tool_call_id),
    FOREIGN KEY (attempt_id) REFERENCES tool_attempts(attempt_id),
    FOREIGN KEY (run_id, tool_call_id)
        REFERENCES tool_calls(run_id, tool_call_id),
    FOREIGN KEY (run_id, attempt_id)
        REFERENCES tool_attempts(run_id, attempt_id),
    FOREIGN KEY (run_id, tool_call_id, attempt_id)
        REFERENCES tool_attempts(run_id, tool_call_id, attempt_id),
    FOREIGN KEY (run_id, provider_name, provider_call_id)
        REFERENCES provider_calls(run_id, provider_name, provider_call_id),
    UNIQUE (run_id, sequence_no)
);

CREATE UNIQUE INDEX uq_agent_ledger_terminal_subject
    ON agent_ledger(run_id, subject_kind, subject_id)
    WHERE status IN (
        'succeeded',
        'provider_unavailable',
        'failed_retryable',
        'failed_terminal',
        'budget_exhausted',
        'deadline_exceeded',
        'cancelled',
        'orphaned'
    );

CREATE INDEX idx_agent_ledger_run_phase
    ON agent_ledger(run_id, phase_id, sequence_no);
CREATE INDEX idx_agent_ledger_tool
    ON agent_ledger(run_id, tool_name, tool_call_id, sequence_no);
CREATE INDEX idx_agent_ledger_attempt
    ON agent_ledger(run_id, attempt_id, sequence_no);
CREATE INDEX idx_agent_ledger_provider
    ON agent_ledger(run_id, provider_name, provider_call_id, sequence_no);
CREATE INDEX idx_agent_ledger_resource
    ON agent_ledger(run_id, resource_class, resource_id, lease_id, sequence_no);

CREATE TABLE transcript_entries (
    transcript_entry_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    branch_id TEXT NOT NULL DEFAULT 'main',
    parent_entry_id TEXT,
    sequence_no INTEGER NOT NULL CHECK (sequence_no > 0),
    entry_kind TEXT NOT NULL,
    phase TEXT,
    phase_id TEXT,
    decision_id TEXT,
    tool_call_id TEXT,
    attempt_id TEXT,
    artifact_id TEXT,
    content_digest TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    projection_version TEXT,
    payload_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    coverage_gap_json TEXT,
    redaction_version TEXT,
    compaction_version TEXT,
    error_code TEXT,
    previous_entry_digest TEXT,
    entry_digest TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (parent_entry_id) REFERENCES transcript_entries(transcript_entry_id),
    FOREIGN KEY (tool_call_id) REFERENCES tool_calls(tool_call_id),
    FOREIGN KEY (attempt_id) REFERENCES tool_attempts(attempt_id),
    FOREIGN KEY (run_id, tool_call_id)
        REFERENCES tool_calls(run_id, tool_call_id),
    FOREIGN KEY (run_id, attempt_id)
        REFERENCES tool_attempts(run_id, attempt_id),
    FOREIGN KEY (run_id, tool_call_id, attempt_id)
        REFERENCES tool_attempts(run_id, tool_call_id, attempt_id),
    UNIQUE (run_id, branch_id, sequence_no)
);

CREATE INDEX idx_transcript_run_trace
    ON transcript_entries(run_id, trace_id, branch_id, sequence_no);
CREATE INDEX idx_transcript_tool
    ON transcript_entries(tool_call_id, attempt_id);
CREATE INDEX idx_transcript_artifact
    ON transcript_entries(artifact_id) WHERE artifact_id IS NOT NULL;

CREATE TABLE observation_artifact_refs (
    observation_ref_id TEXT PRIMARY KEY,
    observation_id TEXT,
    run_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    phase TEXT,
    phase_id TEXT,
    tool_call_id TEXT,
    attempt_id TEXT,
    artifact_id TEXT NOT NULL,
    artifact_kind TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    projection_version TEXT,
    scope_digest TEXT NOT NULL,
    lease_id TEXT,
    storage_key TEXT NOT NULL,
    media_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    source_refs_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    retention_policy_id TEXT,
    retention_expires_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
    FOREIGN KEY (tool_call_id) REFERENCES tool_calls(tool_call_id),
    FOREIGN KEY (attempt_id) REFERENCES tool_attempts(attempt_id),
    FOREIGN KEY (run_id, tool_call_id)
        REFERENCES tool_calls(run_id, tool_call_id),
    FOREIGN KEY (run_id, attempt_id)
        REFERENCES tool_attempts(run_id, attempt_id),
    FOREIGN KEY (run_id, tool_call_id, attempt_id)
        REFERENCES tool_attempts(run_id, tool_call_id, attempt_id)
);

CREATE INDEX idx_observation_refs_run
    ON observation_artifact_refs(run_id, trace_id, created_at);
CREATE INDEX idx_observation_refs_artifact
    ON observation_artifact_refs(artifact_id, content_digest);
CREATE INDEX idx_observation_refs_tool
    ON observation_artifact_refs(tool_call_id, attempt_id);
CREATE INDEX idx_observation_refs_lease
    ON observation_artifact_refs(lease_id) WHERE lease_id IS NOT NULL;

CREATE TRIGGER agent_definitions_no_update
BEFORE UPDATE ON agent_definitions
BEGIN
    SELECT RAISE(ABORT, 'agent definitions are immutable');
END;

CREATE TRIGGER agent_definitions_no_delete
BEFORE DELETE ON agent_definitions
BEGIN
    SELECT RAISE(ABORT, 'agent definitions are immutable');
END;

CREATE TRIGGER agent_ledger_no_update
BEFORE UPDATE ON agent_ledger
BEGIN
    SELECT RAISE(ABORT, 'agent ledger is append-only');
END;

CREATE TRIGGER agent_ledger_no_delete
BEFORE DELETE ON agent_ledger
BEGIN
    SELECT RAISE(ABORT, 'agent ledger is append-only');
END;

CREATE TRIGGER transcript_entries_no_update
BEFORE UPDATE ON transcript_entries
BEGIN
    SELECT RAISE(ABORT, 'transcript entries are append-only');
END;

CREATE TRIGGER transcript_entries_no_delete
BEFORE DELETE ON transcript_entries
BEGIN
    SELECT RAISE(ABORT, 'transcript entries are append-only');
END;

CREATE TRIGGER observation_artifact_refs_no_update
BEFORE UPDATE ON observation_artifact_refs
BEGIN
    SELECT RAISE(ABORT, 'observation artifact references are append-only');
END;

CREATE TRIGGER observation_artifact_refs_no_delete
BEFORE DELETE ON observation_artifact_refs
BEGIN
    SELECT RAISE(ABORT, 'observation artifact references are append-only');
END;
