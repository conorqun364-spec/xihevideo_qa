CREATE TABLE causal_query_snapshots (
    run_id TEXT PRIMARY KEY REFERENCES agent_runs(run_id),
    query_snapshot_id TEXT NOT NULL,
    snapshot_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE causal_query_records (
    run_id TEXT NOT NULL REFERENCES causal_query_snapshots(run_id),
    record_kind TEXT NOT NULL CHECK(record_kind IN ('overlay','anchor','packet','sufficiency','answer','ranking','embedding','temporal','model')),
    record_id TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY(run_id, record_kind, record_id)
);
CREATE INDEX causal_query_records_kind ON causal_query_records(run_id, record_kind);
