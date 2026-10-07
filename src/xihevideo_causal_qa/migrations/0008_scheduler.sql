CREATE TABLE scheduler_config (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    payload TEXT NOT NULL
);
CREATE TABLE scheduler_batches (
    batch_id TEXT PRIMARY KEY,
    request_digest TEXT NOT NULL,
    created_at REAL NOT NULL,
    cancel_reason TEXT
);
CREATE TABLE scheduler_work (
    work_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','running','succeeded','failed_retryable',
        'failed_terminal','partial','deadline_exceeded','cancelled','orphaned')),
    attempt INTEGER NOT NULL DEFAULT 0 CHECK(attempt >= 0),
    version INTEGER NOT NULL DEFAULT 0 CHECK(version >= 0),
    owner TEXT,
    fence INTEGER NOT NULL DEFAULT 0,
    expires_at REAL,
    available_at REAL NOT NULL,
    created_at REAL NOT NULL,
    reason TEXT,
    output_digest TEXT,
    cancel_reason TEXT
);
CREATE TABLE scheduler_batch_items (
    batch_id TEXT NOT NULL REFERENCES scheduler_batches(batch_id),
    work_id TEXT NOT NULL REFERENCES scheduler_work(work_id),
    PRIMARY KEY(batch_id, work_id)
);
CREATE INDEX scheduler_ready ON scheduler_work(status, available_at, created_at);
CREATE TABLE scheduler_dependencies (
    work_id TEXT NOT NULL REFERENCES scheduler_work(work_id),
    dependency_id TEXT NOT NULL REFERENCES scheduler_work(work_id),
    PRIMARY KEY(work_id, dependency_id),
    CHECK(work_id <> dependency_id)
);
CREATE TABLE scheduler_leases (
    lease_id TEXT PRIMARY KEY,
    work_id TEXT REFERENCES scheduler_work(work_id),
    resource TEXT NOT NULL,
    owner TEXT NOT NULL,
    fence INTEGER NOT NULL,
    capacity INTEGER NOT NULL CHECK(capacity > 0),
    expires_at REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    deadline REAL NOT NULL,
    release_reason TEXT
);
CREATE INDEX scheduler_live_leases ON scheduler_leases(resource, release_reason, expires_at);
-- Execution expiry revokes writes, not physical resource use. These durable
-- reservations remain charged until the owner drains or resource authority
-- confirms termination. Cleanup heartbeat never extends an execution deadline.
CREATE TABLE scheduler_lease_cleanup (
    lease_id TEXT PRIMARY KEY REFERENCES scheduler_leases(lease_id),
    state TEXT NOT NULL CHECK(state IN ('cleanup','revocation_pending','quarantined','confirmed')),
    started_at REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    confirmation_ref TEXT,
    confirmed_at REAL,
    CHECK((state = 'confirmed') = (confirmation_ref IS NOT NULL AND confirmed_at IS NOT NULL))
);
CREATE TABLE scheduler_checkpoints (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_id TEXT NOT NULL UNIQUE,
    work_id TEXT NOT NULL REFERENCES scheduler_work(work_id),
    payload TEXT NOT NULL,
    digest TEXT NOT NULL
);
CREATE INDEX scheduler_checkpoint_work ON scheduler_checkpoints(work_id, sequence);
CREATE TABLE scheduler_fairness (
    subject TEXT PRIMARY KEY,
    served REAL NOT NULL CHECK(served >= 0)
);
CREATE TABLE scheduler_publications (
    batch_id TEXT NOT NULL REFERENCES scheduler_batches(batch_id),
    scope_digest TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'staging',
    reason TEXT,
    PRIMARY KEY(batch_id, scope_digest)
);
CREATE TABLE scheduler_events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id TEXT NOT NULL REFERENCES scheduler_work(work_id),
    attempt INTEGER NOT NULL,
    event TEXT NOT NULL,
    payload TEXT NOT NULL,
    delivered INTEGER NOT NULL DEFAULT 0 CHECK(delivered IN (0,1))
);

-- Definitions bind a frozen video scope. Preserve immutable definitions and
-- existing agent_runs while allowing the same builtin version in another scope.
PRAGMA defer_foreign_keys = ON;
CREATE TABLE scheduler_agent_definitions_upgrade (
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
    UNIQUE (name, version, scope_digest)
);
INSERT INTO scheduler_agent_definitions_upgrade
    SELECT * FROM agent_definitions;
DROP TABLE agent_definitions;
ALTER TABLE scheduler_agent_definitions_upgrade RENAME TO agent_definitions;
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
-- Rebuilding the parent leaves SQLite's deferred DROP counter outstanding.
-- Validate every FK against the restored parent before clearing that counter;
-- any violation aborts this migration transaction. Enforcement stays enabled.
CREATE TABLE scheduler_definition_fk_guard (valid INTEGER CHECK(valid = 1));
INSERT INTO scheduler_definition_fk_guard
    SELECT CASE WHEN EXISTS(SELECT 1 FROM pragma_foreign_key_check) THEN 0 ELSE 1 END;
DROP TABLE scheduler_definition_fk_guard;
PRAGMA defer_foreign_keys = OFF;
