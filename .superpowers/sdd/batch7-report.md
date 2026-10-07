# Batch 7 / Phase 4B implementation report

Date: 2026-10-07
Workspace: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`
Branch: `codex/batches5-8`
Scope: Phase 4B tasks 4B.1-4B.6, plus the coordinator-requested multi-video AgentDefinition uniqueness correction.
Status: implementation frozen for coordinator review; final owned tests passed.

## Verification

Final scoped command, executed after the last implementation edit:

```powershell
$batchTests = rg --files tests/runtime | Where-Object {
    $_ -like '*test_batch*.py' -or
    $_ -like '*test_checkpoint_resume.py' -or
    $_ -like '*test_resource_leases.py' -or
    $_ -like '*test_tenant_fairness.py' -or
    $_ -like '*test_backpressure.py'
}
.venv/Scripts/python.exe -m pytest $batchTests tests/indexing/test_revision_cas_batch.py -q --tb=short
```

Result: **70 passed in 26.73s**. Scoped `git diff --check` exited 0; Git printed LF/CRLF normalization notices only.

Earlier verification:

- Baseline runtime and revision-CAS tests: 188 passed.
- Runtime/media/storage plus batch revision-CAS regression: 415 passed in 21.55s.
- Full suite before the final isolated worker-cancellation regression/fix: 1426 passed, 1 skipped in 52.57s. The skip was the real Milvus smoke without `XIHE_TEST_MILVUS_URI`.
- Final focused cancellation/runtime-hook/fairness/definition-upgrade run: 16 passed in 2.79s.
- Coordinator separately reported a successful real Milvus smoke. This worker did not run that external-environment check.

The coordinator owns the final full-suite run. No further implementation edits were made after the request to freeze scoped work.

TDD evidence: the first 28 tests failed because the scheduler package was absent; later behavioral RED tests reproduced stale-owner writes, publication response loss, interrupted ledger projection, cleanup failure, child-task failure propagation, forged attempt metadata, admission callbacks inside a transaction, cross-run ledger scope misuse, scheduler-hook failure cancelling queued work, and one worker's self-cancellation cancelling sibling videos. The two-video AgentService regression failed on the actual legacy UNIQUE constraint before migration 0008 was extended.

## Implemented behavior

| Task | Implementation and evidence |
| --- | --- |
| 4B.1 contracts/state/idempotency | Frozen WorkItem uses existing ScopeContext and ProcessingPolicySnapshot; make_work_item accepts existing ProcessingShard. Identity binds full revision scope, policy, shard, stage/version, input digest and generation. Batch replay returns durable outcomes; conflicting batch inputs and changed execution budgets are rejected. DAG scope, missing dependencies, cycles, duplicate work and missing publication shards are rejected before admission. |
| 4B.2 leases/resources | SQLite resource capacities cover CPU, GPU, IO, FFmpeg, ASR and VLM. Admission, job claim and all resource leases commit atomically. Owner, monotonically increasing work fence, attempt and immutable input checks protect writes. Heartbeat is bounded by the original deadline; release is idempotent; supervisor recovery reclaims expired ownership. Two independent connections/owners contend for one resource without overclaiming. |
| 4B.3 fairness/backpressure | Shared immutable scheduler limits, global/tenant/video/shard quotas, persistent weighted tenant service, video rotation and priority aging. Queue admission is bounded and atomic. Disk/provider/GPU pressure and low-priority pause decisions defer new work; active work continues. External admission hooks run outside SQLite transactions. |
| 4B.4 checkpoints/retry | Durable versioned, digested checkpoints carry scope/input/policy/stage version, artifacts, coverage, next state and original attempt id. Scan/segment/frame/provider/index-projection crash recovery preserves deadline and attempt budget. Corrupt checkpoints fall back to a prior valid snapshot; no safe snapshot fails closed. Retry requires declared replay safety; uncertain unsafe effects become orphaned/manual_reconcile. |
| 4B.5 artifact/CAS/GC | Artifact namespace separates tenant/org/video/revision/policy/shard/stage/version/input/generation/attempt. Existing ArtifactRef identity and scope checks are retained. All declared required stages and shards must succeed with complete coverage before publication dispatch. Publication goes through an injected authority port; the media adapter invokes existing RevisionService readiness and CAS. A durable dispatch marker prevents simultaneous duplicate CAS calls. Lost responses require authority reconciliation. GC defaults to dry-run and protects canonical lineage, active generations, references, answers, audit freezes and leases. |
| 4B.6 async execution/cancellation | Actual bounded async worker pool drives batch/video/shard/stage dependencies and leased tool execution. A failed video does not stop other videos. Child task counts are bounded and tool calls within one leased stage are serialized. Cancellation reaches running handlers/children and waits for async cleanup before releasing capacity. Cleanup uncertainty quarantines capacity until supervisor recovery. Scheduler-hook failure preserves queued work; self-cancellation affects only that work. |

Stress/fault evidence includes 180 mixed-resource work items across three tenants, two concurrent schedulers over 24 work items, a 62-item dependency/failure-isolation workload, two-thread SQLite claim contention, two concurrent publication dispatchers, injected GPU OOM, network-timeout/rate-limit retry, expired leases, checkpoint corruption, partial coverage, cancellation during async finalization, and publication/ledger response-loss windows.

## Multi-video definition correction

The coordinator identified that `AgentDefinition.definition_hash` includes its frozen scope, while migration 0003 imposed `UNIQUE(name, version)`. A real `AgentService.start_run` for a second video's scope reproduced `CAS_CONFLICT` from that constraint.

New migration **0008 only** rebuilds `agent_definitions` with `UNIQUE(name, version, scope_digest)`. It preserves all original columns, definition hashes and rows, `agent_runs` references, and both immutable-definition triggers. Same name/version/scope with different contents is still rejected.

SQLite cannot change this table-level unique constraint with DROP INDEX. The migration temporarily defers FK checking during the parent-table rebuild, then runs a transaction-aborting guard over `pragma_foreign_key_check` before clearing SQLite's deferred DROP counter. Foreign-key enforcement is not disabled. The migration runner itself is unchanged.

Tests cover a populated upgrade with an existing run; old definition byte-for-byte preservation; unchanged earlier migration checksums; preserved old run; successful second-video start; same-video idempotent start; repeat migration; foreign_key_check; immutable update/delete rejection; same-scope duplicate rejection; and rollback of the entire new migration when existing FK corruption is injected.

**No changes to AgentService, runtime repository, shared runtime modules, old migrations, revision service, timeline or migration runner were necessary.** The worker performed no git staging, commits, checkout/branch switching, or reference-repository edits. Other workers' changes were preserved.

## Integration required from coordinator

1. Apply migration 0008 through the existing MigrationRunner and include it in final migration discovery/upgrade/repeat/checksum/FK review. It also carries the definition-scope correction above.
2. Construct `BatchRepository(connection, SchedulerLimits(...))` with a dedicated SQLite connection per repository instance. All scheduler instances sharing one DB must use the same limits; conflicting configurations are rejected. In particular, do not share its `sqlite3.Row` connection with MediaRepository, which expects tuple rows. Use a separate media-service connection to the same DB.
3. Register real async stage adapters using `VideoWorker({stage: StageHandler(execute, retry_safe=...)})`; construct WorkItem DAGs and PublicationRequest manifests using the existing typed authorities. Unsupported/missing handlers fail closed. StageResult must carry coverage and the expected generation.
4. Wire `VideoBatchScheduler` into ingestion/rollout composition. Public hooks are `submit_batch`, `schedule_next`, async `run_batch`, `resume_batch`, async `cancel_batch`, `publish_ready`, `flush_events` and `metrics`. Admission accepts a WorkItem and returns QueueDecision; it can read frozen rollout controls and current pressure. `repository.operational_report(batch_id)` exports durable success rate, attempts, recoveries, tenant dispatches, queue wait, resource utilization and CAS conflicts. `repository.progress(batch_id)` projects stage/shard progress.
5. Inject `RuntimeLedgerHook(runtime_repository, trace_sink=...)` through `event_hook`. Each work's `runtime_run_id` must identify an already-created AgentRun with the same scope digest. The hook uses existing append_ledger/list_ledger APIs, includes lease IDs and owner/fence/stage/shard metadata, and can replay after partial delivery without duplicate terminals. The trace sink must dedupe event sequence if needed. Durable scheduler events remain available when no sink is wired.
6. Supply `token_for(work)` with the existing Phase 4A CancellationToken for runtime deadline/cancellation/budget integration. Reuse the existing budget authority across attempts; do not create a fresh full budget on retry. WorkContext.call_tool consumes the existing tool-call budget and supplies a stable input-bound idempotency key and fencing token to its injected provider port.
7. Use `RevisionPublicationPort(existing_revision_service)` for media-only publication. It performs real scope lookup and `publish_if_ready`; it does not fabricate source/mapping readiness. Index-generation publication requires an injected PublicationPort backed by the Batch 5 authority. The port receives the full PublicationRequest, RevisionReadiness, and stable publication idempotency key, and must return the existing services.revision_service.PublishResult. The media-only adapter refuses generation requests.
8. On publication dispatch interruption, call `reconcile_publications(repository, batch_id, port)` from supervisor recovery. The port's `resolve_publication` must read a durable authority receipt and must not republish. The existing media service has no public receipt lookup; its adapter returns unknown and keeps manual_reconcile until the coordinator supplies an authority-backed resolver. Missing publication ports are blocked, never reported as published.
9. Wire `reclaim_expired_leases` into supervisor maintenance without editing shared runtime from this worker. Owner fencing rejects late writes after reclaim. Resource/provider implementations must respect lease revocation and fencing; physical effects in an uncooperative remote provider cannot be made exactly-once by SQLite ownership alone.
10. GC integration provides authoritative `active_generations`, existing typed `read_retention`, and atomic `delete_if_unreferenced(candidate)`. That last port must recheck references/active generation while protecting deletion, including for vector rows. Destructive cleanup requires the explicit approval flag; dry-run and failed-delete reports are implemented. No real object-store or Milvus deletion was performed here.

## Guarantee boundaries

Coordinator integration follow-up: `services/batch_service.py` now supplies
`BatchService` and `IndexPublicationPort`. The former persists selected rollout
contexts per batch (including multi-scope context maps), honors scheduler/indexing
flags, and preserves the legacy return protocol. The latter validates required
stage readiness and generation scope, publishes through VectorIndexRuntime,
and persists intent/result receipts. Lost responses are reconciled against newer
matching authoritative publication history; they are never blindly republished.
`reconcile_publications` retains manual-reconcile when the resolver is unavailable.
The worker supplied the tests and the coordinator implemented the final bridge:
`uv run pytest tests/integration/test_batch_index_bridge.py -q --tb=short`
reported **21 passed in 10.17s**.

- Queue ownership, checkpoint persistence, resource admission and state transitions are transactional SQLite operations; no async suspension occurs inside those transactions.
- Provider-side effects, billing, canonical writes and vector writes are only replay-safe when the injected adapter enforces the supplied idempotency key. The tests demonstrate the contract with an idempotent provider port. This report does not claim unconditional exactly-once provider effects.
- Publication after response loss is intentionally manual_reconcile until the publication authority resolves its durable outcome. A process that died in `publishing` requires the supervisor reconciliation hook before normal batch completion.
- Cleanup failures remain orphaned and retain their lease capacity until expiry/supervisor recovery; an unsuccessful abort is not reported as successful cleanup.
- Hardware GPU/OOM, distributed providers and production queue latency were simulated locally. The coordinator owns live-environment release gates and final review.

## Owned files

- `src/xihevideo_causal_qa/batch/`: contracts.py, repository.py, scheduler.py, queue.py, resource_pool.py, lease.py, fairness.py, backpressure.py, checkpoint.py, retry.py, artifact_scope.py, publication.py, orphan_gc.py, cancellation_bridge.py, runtime_hooks.py, __init__.py.
- `src/xihevideo_causal_qa/workers/video_worker.py`, `workers/__init__.py`.
- `src/xihevideo_causal_qa/migrations/0008_scheduler.sql`.
- `tests/runtime/test_batch_contracts.py`, `test_batch_scheduler.py`, `test_batch_cancellation.py`, `test_batch_runtime_hooks.py`, `test_batch_definition_scopes.py`, `test_resource_leases.py`, `test_tenant_fairness.py`, `test_backpressure.py`, `test_checkpoint_resume.py`.
- `tests/indexing/test_revision_cas_batch.py`.
- `.superpowers/sdd/batch7-report.md`.

## Final review corrections: R2 and R3

Date: 2026-10-07. Scope: only findings R2/R3 from
`.superpowers/sdd/batches5-8-review.md`. The coordinator-owned
`services/batch_service.py` and its bridge tests were not edited. The coordinator's
existing `batch/publication.py` changes were also preserved without edits in this
fix pass. No git staging, commits, or branch changes were performed.

### R2: cleanup/revocation retains actual resource capacity

The reproduced issue was real: expiry used to mark cancelled work terminal and
free CPU while its finalizer was still awaiting cleanup. Quarantined resources
were also released by the generic expiry sweep. These earlier behavior and
guarantee statements in this report are superseded by this section.

Migration 0008 now includes `scheduler_lease_cleanup`, recording cleanup,
revocation_pending, quarantined and confirmed reservations, cleanup heartbeat,
and the confirmation reference/time. All existing execution leases continue
counting against their resource capacity until confirmed release. Pending
cleanup/quarantine also consumes global, tenant, video and shard concurrency
slots, even when the work status is orphaned.

`reclaim_expired_leases` now requests revocation; it does **not** free capacity,
retry a work item or report cancellation complete on expiry alone. This applies
to standalone resource leases as well as work leases. Automatic retries after a
simulated crashed worker now explicitly require confirmation that the simulated
resource/process stopped.

Cancellation durably reserves the running work's resources. `_stop_child`
starts cleanup before signalling the child, waits in bounded intervals and
maintains a separate cleanup heartbeat while finalizers run. This heartbeat is
valid after cancellation/deadline and never changes the original WorkItem
deadline, execution lease deadline, retry count or budget. A failed heartbeat
write does not abort the finalizer or recancel it. The durable reservation remains
charged even if heartbeat storage is unavailable.

Owner acknowledgement releases only after awaited cleanup. If cleanup fails,
the quarantine persists across expiry and repository restart. A trusted injected
`ResourceRevocationAuthority.confirm_revocation(lease)` can instead return a
typed `RevocationConfirmation` with the exact lease ID, owner, fence, authority,
durable evidence reference and confirmation time. The external authority call
runs outside SQLite; the receipt is validated and fenced in a transaction.
Unknown, wrong-owner, wrong-fence, wrong-lease and stale confirmations cannot
release capacity. All of a work item's resources must be confirmed before retry.
Replaying an old confirmation cannot release a successor's lease.

Coordinator supervisor integration: inspect `repository.cleanup_reservations()`
and call `repository.confirm_lease_revocation(lease, authority=resource_manager)`
only through an authority that confirms the process/provider resource has
actually terminated or drained. `None` leaves the reservation unresolved.
Absent such a resource manager, keeping capacity reserved is intentional. The
scheduler does not equate lease fencing or elapsed time with physical revocation.

### R3: exact immutable checkpoint artifact lineage

The nonempty-frame regression reproduced the old-attempt namespace rejection.
Artifact validation now permits an exact immutable ArtifactRef inherited from a
validated prior checkpoint, while newly produced references must remain under
the current attempt's namespace. The original storage key, artifact ID, content
digest and all typed metadata are retained without copying or rewriting.

`load_checkpoint` validates persisted snapshots in sequence order, including the
checkpoint digest, work/scope/policy/input/stage/schema identity, attempt identity
and artifact namespace. Each snapshot may inherit only the exact artifact tuple
from the previous valid snapshot. This supports successive checkpoints combining
inherited and new references, while rejecting an unrecorded old-attempt file,
changed content at the same key, foreign-attempt keys even with a recalculated
checkpoint digest, and future/foreign attempt identities. A corrupt latest
snapshot still falls back to the last safe one; no safe snapshot fails closed.

### RED/GREEN evidence

- Initial focused run: **5 failed, 1 passed**. Failures reproduced early CPU
  admission during both cancellation and deadline cleanup, quarantine expiry,
  ordinary/standalone expiry and exact prior-artifact reuse. The already-passing
  negative test confirmed arbitrary old-attempt artifacts remained rejected.
- Added a valid-digest/foreign-attempt checkpoint regression, observed it fail,
  then verified safe lineage fallback after the fix.
- Added four hierarchical-quota cases and a cleanup-heartbeat storage-outage
  case: **5 failed** before correction, **5 passed** afterward.
- Added owner cancellation acknowledgement beyond the execution deadline:
  observed the old expiry guard fail, then corrected it to retain owner/fence
  checks without extending execution permission.
- The long-finalizer regression uses two independent repositories over the same
  SQLite file, a one-second lease, an explicitly advanced clock and an awaited
  finalizer. It verifies capacity remains held, the original batch remains
  running, cleanup heartbeat progresses after deadline, and the second scheduler
  can claim only after cleanup completion.
- Nonempty checkpoint recovery is tested after close/reopen, expired execution,
  confirmed revocation, a new attempt and terminal completion with the exact
  original ArtifactRef. Separate tests cover updated snapshots with old and new
  frame references, unchanged budgets and rejection cases.

Final command after all implementation edits:

```powershell
$batchTests = rg --files tests/runtime | Where-Object {
    $_ -like '*test_batch*.py' -or
    $_ -like '*test_checkpoint_resume.py' -or
    $_ -like '*test_resource_leases.py' -or
    $_ -like '*test_tenant_fairness.py' -or
    $_ -like '*test_backpressure.py'
}
.venv/Scripts/python.exe -m pytest $batchTests tests/indexing/test_revision_cas_batch.py tests/integration/test_batch_index_bridge.py tests/integration/test_batches5_8_migrations.py -q --tb=short
```

Result: **117 passed in 35.33s**, comprising 86 owned batch/publication tests,
21 coordinator bridge tests and 10 migration tests. Scoped `git diff --check`
exited 0 with LF/CRLF notices only. Final full-suite verification remains with
the coordinator.

Fix files: `batch/artifact_scope.py`, `batch/lease.py`, `batch/repository.py`,
`batch/scheduler.py`, `migrations/0008_scheduler.sql`,
`tests/runtime/test_batch_cancellation.py`, `test_resource_leases.py`,
`test_checkpoint_resume.py`, and this report. All older migrations and the
migration runner remain unchanged.

Final coordinator R2 follow-up: the resource authority may complete after the
method was entered. `confirm_lease_revocation` now reads the default clock after
the authority callback returns, so a legitimate fresh receipt is not rejected as
future-dated. Explicit test clocks retain deterministic behavior. The advancing
clock regression failed before the fix; resource/cancellation/checkpoint tests
then reported **46 passed in 4.60s**. Final full regression is coordinator-owned.

Final performance regression: the 180-task stress test exceeded its unchanged
15-second limit, with 162/174 tasks complete before cancellation. Profiling found
56,598 repeated `work_id` reads spending 10.794 seconds serializing and hashing
immutable work identities. `WorkItem` now computes its identity once in a private
inherited slot, outside serialized dataclass fields. The identity algorithm,
database payload and digest stay unchanged; replacements reconstruct the cache.
Scheduler/contracts/fairness/resource tests report **41 passed in 14.63s**, with
the 180-task stress case completing in **8.78s**. No timeout was widened.
