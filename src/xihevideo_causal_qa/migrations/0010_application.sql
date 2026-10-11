CREATE TABLE app_videos (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    checksum TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
    duration_ms INTEGER CHECK (duration_ms >= 0),
    status TEXT NOT NULL DEFAULT 'uploaded',
    revision_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE app_queries (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES app_videos(id),
    question TEXT NOT NULL CHECK (length(trim(question)) > 0),
    status TEXT NOT NULL DEFAULT 'pending',
    answer TEXT,
    citations TEXT NOT NULL DEFAULT '[]',
    gaps TEXT NOT NULL DEFAULT '[]',
    run_id TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (video_id, id)
);
CREATE INDEX app_queries_video ON app_queries(video_id, created_at);

CREATE TABLE app_jobs (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES app_videos(id),
    query_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('analysis', 'query')),
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled', 'interrupted')),
    stage TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
    error TEXT,
    retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)),
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK ((kind = 'analysis' AND query_id IS NULL) OR (kind = 'query' AND query_id IS NOT NULL)),
    FOREIGN KEY (video_id, query_id) REFERENCES app_queries(video_id, id)
);
CREATE UNIQUE INDEX app_jobs_active_analysis ON app_jobs(video_id)
    WHERE kind = 'analysis' AND status IN ('pending', 'running');
CREATE UNIQUE INDEX app_jobs_active_query ON app_jobs(query_id)
    WHERE kind = 'query' AND status IN ('pending', 'running');
CREATE INDEX app_jobs_state ON app_jobs(status, created_at);

CREATE TABLE app_evidence (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES app_videos(id),
    start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (end_ms >= start_ms),
    description TEXT NOT NULL,
    thumbnail_key TEXT,
    artifact_id TEXT,
    modality TEXT NOT NULL DEFAULT 'video'
);
CREATE INDEX app_evidence_video ON app_evidence(video_id, start_ms, id);
