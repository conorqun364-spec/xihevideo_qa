# Batch 8 / Phase 5 rollout review

Date: 2026-10-07

Workspace: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`

Plan reviewed: `docs/superpowers/plans/phases/2026-09-05-xihevideo-rag-phase-5-rollout-implementation.md`.
All rollout modules, migration 0009, and all rollout tests were inspected. The
pre-review 38-test result was reproduced, rather than accepted from the handoff.
Changes were made directly in the shared worktree. No commit was created.

## Verdict

- **Spec compliance: PARTIAL; production Phase 5 exit remains BLOCKED.** The local
  rollout controls now fail closed at the reviewed boundaries, but local tests
  do not establish live PostgreSQL/Milvus/object-storage operation, deployment
  drills, a complete media/shadow evaluation, or actual human approval.
- **Code quality: PASS for the scoped fixes and local integration, with the
  deployment/recovery limitations below.** Actionable findings were reproduced
  with failing tests and fixed. The final focused run passes 152 tests, including
  141 rollout tests. The full shared-workspace suite is not green.
- **Release decision: BLOCKED.** There is no production environment or authentic
  release evidence/signoff bundle in this task. No deployment was attempted.

## Fixed findings

1. **P1: release evaluator could approve unverified artifacts and an unbound
   target.** `rollout/release.py:78` now requires a valid target scope digest,
   nonempty target generation, and a callable artifact verifier. Each artifact
   requires literal `True`; truthy strings/integers are rejected. Verifier
   exceptions become blocked decisions without exposing exception messages.
   Scope/generation were already included in the signed digest at handoff; new
   tests confirm that changing either invalidates existing signoffs. Re-signing
   a candidate with missing target identity cannot bypass the evaluator.

2. **P1: incomplete telemetry and malformed aggregate inputs could pass gates.**
   `rollout/metrics.py:27` and `rollout/gates.py:68` require observations for all
   27 supported metrics, not just the 13 default threshold metrics. Zero values
   require actual samples. Aggregate construction now applies the same finite,
   nonnegative, known-name and bounded-label checks as sample construction;
   rates/coverage must be in [0,1], and sample counts must be nonnegative integers
   with exactly matching metric keys. Member-ID labels and arbitrary metric
   names cannot bypass validation through the aggregate constructor.

3. **P1: malformed gate policies and incomplete windows could disable safety
   comparisons.** NaN/infinite ages or allowances, noninteger sample minima,
   invalid thresholds, and relaxed/reversed required thresholds are rejected.
   Future-ending windows pause expansion. An unobserved baseline cannot hide
   technical-failure regression. Sufficiency pass rate retains the worst
   observation, rather than the best. Every default threshold is tested at its
   boundary and immediately beyond it.

4. **P1: different rollback IDs and publication/rollback races could issue
   competing pointer mutations.** `rollout/repository.py:74`,
   `rollout/rollback.py:26`, and `rollout/canary.py:46` use durable intent/result
   checkpoints as a scope-wide fence. An unfinished or uncertain pointer
   operation blocks another CAS regardless of operation ID. This is tested with
   reentrant callbacks, two SQLite connections, and database reopen after an
   interruption. Rollback still pauses traffic and freezes the generation before
   invoking the restore port. No historical revision or lineage is deleted.

5. **P1: a pointer side effect could outlive its uncommitted intent; a pause
   during publication could still be audited as success.** Publication and
   rollback require an idle connection so their intent commits before the
   external mutation. A pause arriving during publication records
   `manual_reconcile`, not `published`. `RolloutRepository.is_paused()` also
   treats unresolved pointer operations as blocked traffic, including immediately
   after a crash and before any publication retry. Existing frozen requests
   retain their saved context. Internal publication checks explicitly exclude
   their own pending intent when checking for a separate pause.

6. **P1: a foreign metric window could pause or roll back another video.**
   `CanaryController.evaluate_window()` now validates tenant/video/revision
   identity before creating an audit, pause, or rollback effect.

7. **P1: shadow replay could return another revision's trace and repeated runs
   could silently accept tampering.** `rollout/shadow_runner.py:117` checks the
   complete stored scope, input digest, expected artifact namespace and payload
   digest. Idempotent execution revalidates the artifact. Query and preprocessing
   callbacks cannot reuse one attempt identity for different work.

8. **P1: shadow artifact-store failures escaped isolation.** Artifact write
   failures now return a durable failed trace with an explicit `unresolved`
   diagnostic, replayable from the checkpoint without fabricating an artifact.
   Provider/index/coverage exceptions likewise remain unresolved diagnostics,
   with no answer, absence claim, confirmed event or causal edge. Tests verify
   production objects and production metadata remain untouched. Nested API-key,
   cookie and credential fields are also redacted.

9. **P1: SQLite replacement bypassed append-only history.** Migration
   `0009_rollout.sql:14` adds BEFORE INSERT guards for duplicate audit/checkpoint
   identities. SQLite `INSERT OR REPLACE` can otherwise implicitly delete an old
   row without firing the existing delete trigger. Audit reads now verify their
   payload digest. Only release audit/checkpoint tables are affected.

10. **P2: a shared `sqlite3.Row` connection broke idempotency.**
    `rollout/repository.py:45` and `:58` compare `tuple(row)` with the expected
    tuple. The regression initializes the same connection with the real
    `SQLiteRuntimeRepository` and `IndexRepository`, then repeats checkpoint,
    audit and rollback operations successfully.

11. **P2: an unselected context could carry enabled effective flags into a
    consumer.** `rollout/flags.py:64` validates boolean selection, normalizes
    unselected contexts to disabled flags, and freezes generation sequences.
    The QueryConfig bridge test covers selected/unselected behavior and the
    context digest. The coordinator independently added selection checks in the
    bridge; this review did not edit that service file.

12. **P1: malformed reconciliation numbers could become passing integrity
    evidence.** `rollout/reconciliation.py:22` rejects nonfinite/negative PTS
    errors, noninteger durations/PTS/counts, empty lineage identities and invalid
    span types. A NaN/infinite/negative tolerance cannot disable PTS comparison.

## Spec coverage and remaining limitations

| Plan task | Reviewed result | Remaining evidence or implementation |
| --- | --- | --- |
| 5.1 Dual write and reconciliation | Independent revision identity, isolated workspace, failed-build containment, bounded/idempotent backfill, source/timeline/coverage/count/PTS/lineage comparisons | `RevisionSummary` does not itself prove a manifest or queryable index generation. The existing CFR/VFR/B-frame/long/cross-shard parameterization repeats one summary fixture; it is not five real media builds. |
| 5.2 Shadow occurrence/ReAct | Disposable metadata, confined object keys, redacted durable trace, provider-free replay, explicit unresolved technical failures | Callbacks are trusted composition code, not a security sandbox. They must receive isolated providers, budgets and credentials. Generic callback tests do not establish the full 18-case occurrence evaluation or real causal workflow execution in shadow. |
| 5.3 Flags/canary | Five independent flags, allowlist/hash selection, emergency off, persisted context, scope/generation checks and signed candidate identity | Real tenant traffic and deployment routing remain unverified. The CAS target is supplied by the adapter; live manifest/member-generation checks must remain authoritative there. |
| 5.4 Metrics/gates | Required metric presence, numeric/label checks, conservative extrema, default threshold boundaries, reason-coded pause/rollback | Default thresholds and minimum sample count are local defaults, not calibrated production SLOs. Optional nonthreshold metrics are required observations, but have no invented universal quality threshold. Aggregates are worst-window values, not event-count totals or a full statistical distribution. Live collection and alert delivery remain pending. |
| 5.5 Rollback/repair | Durable ordering, competing-operation fencing, crash containment, immutable history, dry-run cleanup and atomic reference-check port | No controlled resume or authoritative manual-reconciliation API was added. Pauses persist across restart; restarting does not unpause them. Uncertain pointer operations deliberately remain blocked. A live fencing/reconciliation and audited resume procedure is required before deployment. Cross-store reference protection still depends on the supplied cleanup port. |
| 5.6 Final release | Mandatory checks/roles, signed digest binding and fail-closed artifact verification | Full-suite blockers, live environment evidence, actual owner identity authentication/signoffs and deployment drills remain pending. Test callbacks returning `True` are test doubles, not release evidence. |

Additional boundaries:

- No new answer renderer or absence-proof authority was introduced. Shadow
  exceptions cannot establish a negative fact; production answer semantics remain
  owned by the query/final-gate implementation and its tests.
- Redaction is based on structured sensitive field names. Free-form text and
  arbitrary callback artifacts require deployment-specific data handling; the
  wrapper does not claim universal de-identification.
- Metadata remains SQLite. Migration 0009 is SQLite SQL, not a PostgreSQL
  deployment migration. Its checksum changed in this uncommitted implementation.
  An already-applied older 0009 must not have its checksum overwritten to hide
  drift; it requires the appropriate managed upgrade or a fresh disposable test
  database. No existing database was reset by this review.
- No automatic retry is issued after an ambiguous CAS response. A response may
  have been lost after the pointer changed; another blind CAS is not recovery.
- The shared workspace continued changing during full-suite runs. Results below
  are observations of those runs, not assertions about a frozen release commit.

## Verification

Final focused command, using the project's Python 3.11.14 environment:

```text
.venv/Scripts/python.exe -m pytest -q tests/rollout tests/integration/test_rollout_index_bridge.py tests/integration/test_query_service_rollout.py tests/integration/test_batches5_8_migrations.py --tb=short
152 passed in 2.17s
```

This includes 141 rollout tests and 11 coordinator-owned integration checks:
index release adapter scope validation, QueryConfig selection, AgentService
query execution/frozen settings/reconstruction, upgrade from migrations 0001-0005
through 0009, repeat application, integrity/FK checks and checksum enforcement.

Observed RED/GREEN cycles before production fixes:

| Regression group | RED result | GREEN result |
| --- | --- | --- |
| Release evaluator and metrics | 38 failed, 25 passed | 63 passed |
| Shadow replay/outage and pointer races | 14 failed, 8 passed | 22 passed |
| Reconciliation, append-only replacement, audit digest, redaction, baseline | 17 failed, 79 passed | Included in 127-pass rollout run |
| Shared Row connection and unselected QueryConfig bridge | 2 failed | Included in 127-pass rollout run |
| Traffic selection immediately after interrupted publication | 1 failed, 71 passed | Included in final 152-pass focused run |

Initial bare `pytest -q tests/rollout`: **38 passed**. Bare `pytest` resolves to
`E:/app/anaconda3/Scripts/pytest.exe`, so the final verification explicitly used
the project's `.venv/Scripts/python.exe` and `.python-version` (3.11).

Full-suite command with the project interpreter:

```text
.venv/Scripts/python.exe -m pytest -q --tb=short
21 failed, 1393 passed, 1 skipped in 54.75s
```

All 21 failures are outside this review's ownership:

- `tests/events/test_event_occurrence_matrix.py::test_release_artifacts_replay_exactly[1..18]`:
  the newly referenced `tests/fixtures/events/occurrence_matrix_v1/case_01.json`
  through `case_18.json` were absent during the run.
- `tests/runtime/test_batch_definition_scopes.py::test_definition_upgrade_rolls_back_on_preexisting_foreign_key_corruption`:
  expected immutable-history rejection did not occur.
- `tests/runtime/test_batch_scheduler.py::test_mixed_resource_stress_exports_durable_rollout_metrics`:
  scheduler timed out after 15 seconds.
- `tests/runtime/test_batch_scheduler.py::test_scheduler_local_queue_wraps_durable_repository`:
  `batch.queue.DurableWorkQueue` was absent.
- The skipped test is the real Milvus smoke test, with no live endpoint configured.

For transparency, an earlier bare-pytest full run reported **10 failed, 1367
passed, 1 skipped**. Its failures were two contract digest fixtures, two embedding
facade contract expectations, and six scheduler/backpressure/cancellation tests.
A subsequent targeted rerun, after concurrent coordinator changes, reported
**2 failed, 33 passed** (scheduler cancellation/deadline tests). These changing
results are not a stable whole-repository baseline and do not establish regressions
from rollout. No out-of-scope files were modified to make these runs green.

`git diff --check` exited 0, with existing LF/CRLF warnings in unrelated tracked
files. Rollout sources/tests and migration 0009 were already untracked at
handoff, so ordinary Git diff output alone does not describe this review's edits.

## Changed paths

Production files modified by this review:

```text
src/xihevideo_causal_qa/rollout/canary.py
src/xihevideo_causal_qa/rollout/flags.py
src/xihevideo_causal_qa/rollout/gates.py
src/xihevideo_causal_qa/rollout/metrics.py
src/xihevideo_causal_qa/rollout/reconciliation.py
src/xihevideo_causal_qa/rollout/release.py
src/xihevideo_causal_qa/rollout/repository.py
src/xihevideo_causal_qa/rollout/rollback.py
src/xihevideo_causal_qa/rollout/shadow_runner.py
src/xihevideo_causal_qa/migrations/0009_rollout.sql
```

Tests modified by this review:

```text
tests/rollout/test_canary_release.py
tests/rollout/test_canary_rollback.py
tests/rollout/test_flag_isolation.py
tests/rollout/test_reconciliation.py
tests/rollout/test_release_checklist.py
tests/rollout/test_rollout_gates.py
tests/rollout/test_shadow_react.py
```

Report created: `.superpowers/sdd/batch8-review.md`.

`rollout/dual_write.py`, `rollout/backfill.py`, the rollout package initializer,
and `tests/rollout/test_dual_write.py` were reviewed and left unchanged.
No query, service, configuration, other migration, or coordinator documentation
file was edited. No commit, publication, deployment or real signoff was made.
