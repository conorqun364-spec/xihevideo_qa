# Phase 5 Deployment Readiness

Date: 2026-10-07

Release status: **BLOCKED for production**. The checked-in feature flags remain
disabled. This file records environment boundaries; it is not a human signoff.

| Gate | Available evidence | Remaining requirement |
| --- | --- | --- |
| Local contracts and runtime | 1523 post-merge tests passed, including migration upgrade/repeat/checksum/FK, full ReAct and replay; see batches5-8-verification.md | No remaining local verification gate |
| Occurrence acceptance | All 18 versioned cases, artifact replay and isolated ShadowRunner integration | Evaluation against deployment data and approved profiles |
| Milvus | Real Milvus 2.5.10 local Docker smoke with SDK, scoped search, manifests, CAS and restore | Target-environment credentials, production encoder quality and scale validation |
| Metadata | SQLite adapter with immutable history and transactional CAS | Production PostgreSQL adapter and live verification |
| Media objects | Artifact authority, content digests, local/test object ports and shadow namespaces | Deployment object-store adapter, credentials and live retention/lease checks |
| Scheduler | Bounded mixed-resource workloads, owner fencing, recovery, publication and cancellation tests | Real FFmpeg/GPU/ASR/VLM stage adapters and deployment resource limits |
| Shadow and canary | Actual ReAct and occurrence processing in disposable shadow metadata, isolated traces and deterministic flags | Deployment traffic, complete metric windows and calibrated thresholds |
| Rollback | CAS restoration, frozen running queries, crash fencing and preserved lineage | Target-environment rollback drill and audited manual recovery procedure |
| Human authorization | Candidate-bound signoff validation and template | Named architecture, operations, data and security signoffs |

Actual vector arrays remain in Milvus. Test doubles live under `tests/` and are
not registered as production fallbacks. PostgreSQL and production media storage
have no live configuration in this workspace. Missing evidence produces a blocked
release decision rather than being filled with synthetic success.

Local Milvus compose is an integration fixture with loopback-only host ports and
Milvus-managed local storage. It is not the production storage architecture.
Configure and verify production services through the public ports described in
`docs/rollout-runbook.md`, then build a candidate and validate every required
artifact digest before presenting it to the named release owners.
