# Batches 5-8 Verification

Date: 2026-10-07. Baseline commit: `5202c25`.
Implementation branch: `codex/batches5-8`.

## Result

The final full run passed **1523 tests, zero failures, zero skips** in 103.32s.
JUnit evidence: `reports/batches5-8-pytest-results.xml`.
Artifact SHA-256: `9039f07ac03b50291021db2f8d0b84e030b4dc73b89e3251e111ea4a3f7909c8`.

```powershell
$env:no_proxy='127.0.0.1,localhost'
$env:no_grpc_proxy='127.0.0.1,localhost'
$env:XIHE_TEST_MILVUS_URI='http://127.0.0.1:19530'
uv run pytest -q --tb=short --junitxml=reports/batches5-8-pytest-results.xml
```

This was executed after the final review fixes and scheduler performance
correction. It includes the optional real Milvus test, rather than treating
its usual environment-dependent skip as live evidence.

## Post-Merge Verification

Implementation commit `fb8d57c` was merged into the root checkout on branch
`codex/phase0-1-3a-4a`. With the user's existing edits restored, the root full
suite passed **1523 tests, zero failures, zero skips** in 129.51s using the same
local Milvus environment and pytest options above.

JUnit evidence: `reports/batches5-8-postmerge-results.xml`.
Artifact SHA-256: `a538c9c31851e60968ee6fe6f1299dbb7a83abd87ba6e147555675a11aa656c7`.
Root `compileall` and Git whitespace checks also passed. The user's edits in
`media/timeline.py`, `services/agent_service.py` and `services/revision_service.py`
remain unstaged and are excluded from the implementation commit.

## Delivered Behavior

- Phase 3D: Milvus SDK adapter and schema, evidence projection, scoped ANN,
  independent Query/Seed recall, calibration, dynamic candidates, generation
  manifests, publication CAS, pinned historical queries and reconciliation.
- Phase 2: the existing QueryEngine runs localization, expansion, verification,
  a single fallback, temporal evidence, claim audit, sufficiency and final answer
  gating. Child definitions cannot obtain full-query authority. Cancellation and
  deadlines are checked before model calls. Independent causal evidence has
  citations pointing to its own global PTS interval.
- Phase 4B: bounded shared resources, tenant fairness, backpressure, durable work,
  fenced ownership, cleanup/revocation reservations, validated checkpoint artifact
  reuse, retry isolation and readiness-gated index publication. The 180-task
  stress case completed in 8.78s under the unchanged 15s test limit.
- Phase 5: frozen flags, legacy routing, actual occurrence/ReAct shadow execution,
  metric gates, durable publication/rollback fencing, receipts, reference-protected
  cleanup contracts and candidate-bound release checks/signoffs.

## Additional Checks

- Real Milvus 2.5.10 Docker service: projection, readback, manifest/schema checks,
  scoped retrieval, CAS conflict, two-generation publication, restore, historical
  query, orphan detection and protected cleanup queue passed.
- All 18 occurrence cases and provider-free artifact replay passed; the same
  cases run inside ShadowRunner without changing production occurrence rows.
- The existing QueryEngine executes in disposable shadow metadata with bounded
  facade artifacts and provider-free replay; production rows remain unchanged.
- Migrations 0001-0009 apply on a clean database, repeat without new writes,
  and upgrade an existing 0001-0005 database. Checksum mismatch fails closed.
  `foreign_key_check` returned no rows and `integrity_check` returned `ok`.
- Populated 0008 upgrades preserve prior AgentDefinitions and run foreign keys
  while allowing the same definition name/version for another video scope.
- `compileall` and Git whitespace checks passed. The source distribution and
  wheel build succeeded; the wheel includes all nine SQL migrations.
- Whole-branch review: `.superpowers/sdd/batches5-8-review.md`, spec compliance
  PASS and code quality PASS; R1-R6 and the final identity-cache review closed.

## Deployment Boundary

This delivery implements the four batches locally. **Production release remains
blocked**. The metadata adapter is SQLite; production PostgreSQL and media object
storage adapters/configuration, live deployment/canary/rollback evidence and named
architecture/operations/data/security signoffs are still required. Feature flags
default off. See `reports/phase5-deployment-readiness.md` and
`docs/rollout-runbook.md`. No production traffic was enabled.
