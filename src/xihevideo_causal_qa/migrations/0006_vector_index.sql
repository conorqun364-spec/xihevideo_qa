-- Metadata only. FLOAT_VECTOR payloads belong exclusively to Milvus.
CREATE TABLE index_generations (
    generation_id TEXT PRIMARY KEY,
    scope_digest TEXT NOT NULL,
    base_index_revision TEXT NOT NULL,
    channel TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('building','validating','ready','failed')),
    payload_json TEXT NOT NULL
);
CREATE INDEX idx_generation_scope ON index_generations(scope_digest, base_index_revision);

CREATE TABLE embedding_records (
    embedding_record_id TEXT PRIMARY KEY,
    evidence_id TEXT NOT NULL REFERENCES evidence_spans(evidence_span_id),
    generation_id TEXT NOT NULL REFERENCES index_generations(generation_id),
    scope_digest TEXT NOT NULL,
    primary_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK(status IN ('pending','projecting','projection_pending','ready','stale','invalid','failed_retryable','unavailable')),
    payload_json TEXT NOT NULL,
    UNIQUE(generation_id, evidence_id),
    UNIQUE(embedding_record_id, generation_id, primary_key)
);
CREATE TABLE vector_index_entries (
    vector_index_entry_id TEXT PRIMARY KEY,
    embedding_record_id TEXT NOT NULL UNIQUE,
    generation_id TEXT NOT NULL,
    primary_key TEXT NOT NULL UNIQUE,
    vector_checksum TEXT NOT NULL,
    write_status TEXT NOT NULL CHECK(write_status IN ('ready','invalid','projection_pending')),
    payload_json TEXT NOT NULL,
    FOREIGN KEY(embedding_record_id, generation_id, primary_key)
        REFERENCES embedding_records(embedding_record_id, generation_id, primary_key)
);
CREATE TABLE index_manifests (
    manifest_id TEXT PRIMARY KEY,
    generation_id TEXT NOT NULL UNIQUE REFERENCES index_generations(generation_id),
    status TEXT NOT NULL CHECK(status IN ('building','validating','ready','failed')),
    payload_json TEXT NOT NULL
);
CREATE TABLE base_index_revisions (
    base_index_revision TEXT PRIMARY KEY,
    scope_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE active_index_revisions (
    scope_digest TEXT PRIMARY KEY,
    base_index_revision TEXT NOT NULL REFERENCES base_index_revisions(base_index_revision)
);
CREATE TABLE index_publication_history (
    publication_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_digest TEXT NOT NULL,
    base_index_revision TEXT NOT NULL REFERENCES base_index_revisions(base_index_revision),
    predecessor TEXT,
    published_at TEXT NOT NULL
);
CREATE TABLE index_cleanup_queue (
    generation_id TEXT NOT NULL REFERENCES index_generations(generation_id),
    primary_key TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('protected','review_required')),
    PRIMARY KEY(generation_id, primary_key, reason)
);
