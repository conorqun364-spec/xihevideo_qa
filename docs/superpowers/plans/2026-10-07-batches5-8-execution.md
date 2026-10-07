# Batches 5-8 execution

Date: 2026-10-07
Baseline: 5202c25; 948 tests passed.
Workspace: existing .worktrees/phase3b-3c, branch codex/batches5-8.

The four imported phase plans define behavior. Implement against existing
Phase 0 authority contracts, Phase 1 facades, Phase 3C evidence, and Phase 4A
runtime. The metadata adapter remains SQLite for local execution. Production
vectors use the Milvus SDK; there is no local vector fallback. No production
deployment or human sign-off is implied by local tests.

## Ownership

- Index worker: retrieval modules, services/embedding_retrieval_service.py,
  storage/index_repository.py, migration 0006, tests/indexing and retrieval.
- Query worker: query modules, tools/causal/embedding_facade.py and
  evidence_facade.py if necessary, storage/query_repository.py, migration 0007,
  tests/causal and retrieval/test_query_seed_expansion.py.
- Scheduler worker: batch and workers modules, migration 0008, new scheduler
  tests in tests/runtime and tests/indexing/test_revision_cas_batch.py.
- Coordinator: rollout modules, migration 0009, composition/service integration,
  package configuration, docs, cross-phase tests, migration discovery assertions.

Workers do not edit services/agent_service.py, services/revision_service.py,
media/timeline.py, the migration runner, shared runtime modules, or old SQL.
The root checkout has user edits in the three service/media files; preserve them.
All workers share this isolated directory and leave commits to the coordinator.

## Sequence and acceptance

1. Implement and validate Milvus projection, scoped search, manifests and CAS.
2. Implement one code-gated ReAct loop through the existing QueryEngine.
3. Implement bounded multi-video scheduling, lease fencing and recovery.
4. Integrate frozen feature flags, isolated shadow execution, metrics gates,
   rollback, protected cleanup, and executable release validation.
5. Review changes, correct findings, run the full suite and migration upgrade,
   repeat/checksum/FK checks; archive a local verification report.

Publishable release state requires real environment checks and named human
sign-offs in addition to automated evidence. Missing evidence stays blocked.
Reports: .superpowers/sdd/batch5-report.md, batch6-report.md, batch7-report.md.
