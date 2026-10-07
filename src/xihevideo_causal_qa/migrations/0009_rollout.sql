-- Phase 5 owns only release audit and checkpoints, never business pointers.
CREATE TABLE rollout_audit (
    event_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX idx_rollout_audit_scope ON rollout_audit(scope_key, created_at);
CREATE TABLE release_checkpoints (
    checkpoint_key TEXT PRIMARY KEY, scope_key TEXT NOT NULL,
    step TEXT NOT NULL, payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_release_checkpoints_scope ON release_checkpoints(scope_key, step);
-- REPLACE performs an implicit delete that can bypass delete triggers in SQLite.
CREATE TRIGGER rollout_audit_no_replace BEFORE INSERT ON rollout_audit
WHEN EXISTS (SELECT 1 FROM rollout_audit WHERE event_id=NEW.event_id)
BEGIN SELECT RAISE(ABORT, 'rollout audit is append-only'); END;
CREATE TRIGGER release_checkpoint_no_replace BEFORE INSERT ON release_checkpoints
WHEN EXISTS (SELECT 1 FROM release_checkpoints WHERE checkpoint_key=NEW.checkpoint_key)
BEGIN SELECT RAISE(ABORT, 'release checkpoints are append-only'); END;
CREATE TRIGGER rollout_audit_no_update BEFORE UPDATE ON rollout_audit
BEGIN SELECT RAISE(ABORT, 'rollout audit is append-only'); END;
CREATE TRIGGER rollout_audit_no_delete BEFORE DELETE ON rollout_audit
BEGIN SELECT RAISE(ABORT, 'rollout audit preserves lineage'); END;
CREATE TRIGGER release_checkpoint_no_update BEFORE UPDATE ON release_checkpoints
BEGIN SELECT RAISE(ABORT, 'release checkpoints are append-only'); END;
CREATE TRIGGER release_checkpoint_no_delete BEFORE DELETE ON release_checkpoints
BEGIN SELECT RAISE(ABORT, 'release checkpoints preserve lineage'); END;
