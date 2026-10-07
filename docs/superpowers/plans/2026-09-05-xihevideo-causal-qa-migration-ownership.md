# XiheVideo Causal QA Migration Ownership

**Date:** 2026-09-05

**Last revised:** 2026-10-07

**Repository:** `E:\code\my\_code\xihevideo_causal_qa`

This document overrides migration file references in the imported phased plans.
The imported architecture remains authoritative for behavior, while this file is
authoritative for standalone package paths and database-change ownership.
Shared non-SQL interfaces are assigned by
`2026-09-05-xihevideo-causal-qa-batch2-interface-ownership.md`.

## Rules

1. Published SQL migrations are immutable and loaded from
   `src/xihevideo_causal_qa/migrations/` with `importlib.resources`.
2. The migration runner owns only discovery, checksum validation, transaction
   wrapping, and `schema_migrations`; phase workers never edit the runner to add
   a migration.
3. Every phase owns exactly one numbered SQL file or explicitly owns no schema.
4. A phase may reference tables from an earlier migration but cannot recreate,
   rename, or alter those tables without a new migration owned by that phase.
5. Parallel phase branches have disjoint SQL files. Lexical discovery removes
   the need for concurrent edits to a central registry.
6. Tests must cover a clean database, repeated application, historical upgrade,
   unknown applied versions, and checksum mismatch.
7. SQLite is the local/test adapter. Production DDL remains PostgreSQL-oriented;
   neither adapter may store float embedding arrays in metadata tables.
8. A migration developed in a parallel Batch 2 branch must apply after `0001`
   without its sibling migration. In particular, `0003_agent_runtime.sql`
   stores media and artifact IDs as scalar references and must not reference
   tables owned by `0002_media_timeline.sql`; cross-domain foreign keys require
   a later integration migration.

## Version allocation

| Migration | Owner | Tables and responsibility |
|---|---|---|
| `0001_contract_baseline.sql` | Phase 0 | Contract version catalog and fixture digests only |
| No migration | Phase 1 | Tool specifications, facades, registry, health, and validation are schema-free |
| `0002_media_timeline.sql` | Phase 3A | Original video revisions, active pointers, policy snapshots, PTS mappings, physical artifacts, leases |
| `0003_agent_runtime.sql` | Phase 4A | Agent definitions/runs, append-only ledger, tool attempts, transcript and observation artifact references |
| `0004_preprocessing.sql` | Phase 3B | Scan manifests, segment plans, processing shards, analysis windows, frame selections |
| `0005_occurrences.sql` | Phase 3C | Action observations, evidence spans, occurrence revisions/members, canonical events |
| `0006_vector_index.sql` | Phase 3D | Embedding records, index manifests, generation validation, active base-index pointers |
| `0007_causal_query.sql` | Phase 2 | Query snapshots, query overlays, selected anchors, causal packets, sufficiency decisions |
| `0008_scheduler.sql` | Phase 4B | Batch work items, resource leases, checkpoints, fairness state; scoped AgentDefinition uniqueness upgrade |
| `0009_rollout.sql` | Phase 5 | Feature-flag rollout audit and release checkpoints only |

## Current batch boundaries

- Batch 0 may create this ownership document and revise plan paths only.
- Batch 1 may add `0001_contract_baseline.sql` and the migration runner.
- Batch 2 Phase 1 must not add or modify SQL migrations.
- Batch 2 Phase 3A may add only `0002_media_timeline.sql`.
- Batch 2 Phase 4A may add only `0003_agent_runtime.sql`.
- Batch 3 Phase 3B may add only `0004_preprocessing.sql`; preprocessing writes
  remain in `storage\preprocessing_repository.py`.
- Batch 4 Phase 3C may add only `0005_occurrences.sql`; occurrence/evidence
  writes remain in `storage\occurrence_repository.py`.
- Phase 3C may retain scalar lineage fields for media/preprocessing identities,
  but must not recreate or alter tables owned by earlier phases. The Phase 2
  query occurrence type is issued by the root-owned authority, not by the
  occurrence repository.
- Phase 4A branch gate: apply `0001` then `0003` to a disposable clean database,
  proving `0003` has no dependency on `0002` tables.
- Batch 5 Phase 3D adds only `0006_vector_index.sql`; metadata contains scalar
  vector identities and digests, never embedding arrays.
- Batch 6 Phase 2 adds only `0007_causal_query.sql`; query records freeze config,
  snapshots, decisions, evidence packets and answers for the existing runtime.
- Batch 7 Phase 4B adds only `0008_scheduler.sql`; scheduler ownership covers
  durable work, resources, checkpoints and runtime integration. The append-only
  upgrade changes AgentDefinition uniqueness to `(name, version, scope_digest)`
  without changing migration 0003, preserving historical definitions and run FKs.
- Batch 8 Phase 5 adds only `0009_rollout.sql`; rollout audit and checkpoints
  do not redefine business tables.
- Post-merge gate: apply `0001` through `0009` from a clean database in lexical
  order, then repeat discovery/application and verify all checksums. Also upgrade
  a database with `0001` through `0005` already applied; validate foreign keys,
  integrity and fail-closed checksum rejection.
