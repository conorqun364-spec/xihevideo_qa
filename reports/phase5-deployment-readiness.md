# Phase 5 Deployment Readiness

Date: 2026-10-07. Updated with local application evidence: 2026-10-11.

Release status: **BLOCKED for production**. The checked-in feature flags remain
disabled. This file records environment boundaries; it is not a human signoff.

| Gate | Available evidence | Remaining requirement |
| --- | --- | --- |
| Local contracts and runtime | 1893 root tests passed, 2 Windows symlink privilege skips; real PostgreSQL, Milvus and S3 enabled; see application-verification.md | Windows privileged symlink cases were not exercised |
| Occurrence acceptance | All 18 versioned cases, artifact replay and isolated ShadowRunner integration | Evaluation against deployment data and approved profiles |
| Milvus | Real Milvus 2.5.10 local Docker smoke with SDK, scoped search, manifests, CAS and restore | Target-environment credentials, production encoder quality and scale validation |
| Metadata | SQLite and PostgreSQL adapters; real PostgreSQL migration, ownership, persistence and application restart/replay verified | Target database configuration, backup/restore, load and ownership topology |
| Media objects | Immutable filesystem/S3 adapters, live RustFS integration, cold-cache media/thumbnail SHA-256 replay | Target object store, credentials, retention/lease and backup drills |
| Scheduler | Bounded workloads, fencing, recovery, publication, cancellation; actual FFmpeg, ASR, VLM and Milvus ingestion verified | Deployment hardware, concurrency limits and sustained load validation |
| Shadow and canary | Actual ReAct and occurrence processing in disposable shadow metadata, isolated traces and deterministic flags | Deployment traffic, complete metric windows and calibrated thresholds |
| Rollback | CAS restoration, frozen running queries, crash fencing and preserved lineage | Target-environment rollback drill and audited manual recovery procedure |
| Human authorization | Candidate-bound signoff validation and template | Named architecture, operations, data and security signoffs |

Actual vector arrays remain in Milvus. Test doubles live under `tests/` and are
not registered as production fallbacks. Dedicated local PostgreSQL/S3 services
are now verified together through the application; their private configuration
is ignored by Git. These local fixtures are not production service credentials
or a production release. Missing deployment evidence still blocks authorization.

Local Milvus compose is an integration fixture with loopback-only host ports and
Milvus-managed local storage. It is not the production storage architecture.
Configure and verify production services through the public ports described in
`docs/rollout-runbook.md`, then build a candidate and validate every required
artifact digest before presenting it to the named release owners.

The completed browser/API application and real local service verification are
recorded in [application-verification.md](application-verification.md). That
report retains provider failures, model accuracy limitations, disk contention
findings and both Windows skips. Full production deployment, representative-data
accuracy evaluation, shadow metric windows and human signoffs remain outstanding.
