# Application Runtime Review and Closure

Date: 2026-10-11 (Asia/Shanghai).

Final coordinator evidence: [application-verification.md](application-verification.md).
The full root suite subsequently passed with real backends (1893 passed, two
Windows privilege skips), resolving the fresh-suite verification limitation
recorded below. Historical failures and the original review scope remain intact.

Baseline: `docs/superpowers/plans/2026-10-11-complete-application.md`, especially
Tasks 2-4, durable recovery, truthful dependency reporting, upload validation,
authentication, and secret-free errors. Reviewed the shared `phase3b-3c` worktree
at base commit `1b15495`, including uncommitted application changes.

Scope: `app/api.py`, `app/jobs.py`, `app/repository.py`, `app/bootstrap.py`,
`app/indexing.py`, `storage/filesystem_store.py`, and `storage/cached_store.py`.
Source paths below are relative to `src/xihevideo_causal_qa/`. Query-service and
ingestion behavior remain with their independent reviewers. Only ownership
interfaces were consulted; this review does not approve those implementations.
This closure pass changed only this report. No backend edits, commits, live
provider calls, production data mutations, or full regression run were performed.
Credentials, DSNs, private endpoints, raw diagnostic bodies, and local user
content are omitted.

## Spec Compliance Verdict

**Qualified pass for the reviewed application contracts; not full closure of
verification.** Authentication, upload validation, asynchronous jobs, durable
records, explicit callback outcomes, cancellation fencing, measured health, and
filesystem publication follow the plan in the inspected code. Jobs fixes are
present, but this review's SQLite timing failures prevent an unconditional fresh
test pass claim. Full integration verification belongs to the coordinator.

## Quality Verdict

**No open implementation findings remain in the reviewed scope.** R6 is closed
by the coordinator's client cleanup. The remaining qualification concerns test
timing and coordinator-owned full-suite verification, not an unresolved finding.
No new upload-authentication or CSRF bypass was found in the reviewed routes.
This is a scoped code review, not a production rollout decision.

## Original Findings and Closure

| ID | Original finding | Current evidence and disposition |
| --- | --- | --- |
| R1, P1 | A database exception while claiming/updating a job could terminate a worker and strand a running job. | Fixed in inspected code: `app/jobs.py:235`, `:264`, `:277` catch dispatch/worker failures and retry terminal writes without rerunning the callback. Recovery state makes health degraded. Regression cases at `tests/app/test_jobs.py:352`, `:384`, `:424`, `:462`. Fresh SQLite verification remains qualified by the timing failures below. |
| R2, P1 | A corrupted local cache hit was returned without checking remote-established integrity. | Closed by the accepted cache fix: `storage/cached_store.py:44`, `:60`, `:89`, `:113`, `:127`. SHA-256 and size metadata survive restart; every hit is verified, damaged/legacy entries are repaired from remote, and mismatched remote repair is rejected. Hashing uses 1 MiB chunks. Prior focused cache verification passed; see evidence below. |
| R3, P2 | Local uploads bypassed the storage layer's durable publication. | Closed: `app/api.py:483`-`:488` now delegates the fallback to `storage/filesystem_store.py:_publish`, preserving Windows write-through publication and POSIX directory synchronization. |
| R4, P1 | Query callbacks without an explicit terminal status could become successful jobs, including error-only results. | Fixed in inspected code: `app/jobs.py:331` rejects an error combined with a success state; `:344` requires an explicit recognized query status. Failed/cancelled results remain failed/cancelled; unresolved remains a valid audited outcome. Regression at `tests/app/test_jobs.py:409` covers empty, answer-only, running, error-only, and completed-with-error returns. |
| R5, P2 | API storage health was hard-coded to available. | Closed: `app/bootstrap.py:82` probes database/local storage and S3 availability only on a live check; `app/api.py:361` projects measured fields or reports unchecked. `DependencyHealth.get` at `app/bootstrap.py:121` caches explicit checks for 30 seconds and permits cached reads during a probe. Twelve focused status/bootstrap checks passed in this closure pass. |
| R6, P3 | Constructing a Milvus store before a failing runtime constructor leaked the client. | Closed: `app/indexing.py:71` now closes the constructed client when `VectorIndexRuntime` construction raises. The targeted invalid-root reproduction closed the client exactly once. |

## Additional Closure Checks

- **Database-outage health response, fixed during review.** An injected
  `repository.list_jobs()` database exception originally made `/api/status`
  return sanitized HTTP 500 even when storage already reported unavailable.
  Schrodinger added the guarded count at `app/api.py:369`. The same independent
  probe now returns HTTP 200, `status: unavailable`, `active_jobs: null`, and no
  exception text. Unknown job counts must remain unknown, not zero. A permanent
  regression is at `tests/app/test_api.py:482`.
- **Cancellation cannot publish a late answer.** `AppRepository.finish_job`
  (`app/repository.py:197`) ignores already-terminal jobs and checks expected
  running state inside the publication transaction. The updated cancellation
  branch clears answer/citations/gaps while preserving the core run ID;
  `request_shutdown` at `:232` clears queued query results too. Schrodinger owns
  the four new regression cases at `tests/app/test_repository.py:192` and `:215`.
- **Recovery and resource ownership.** `app/jobs.py:149` interrupts stale running
  work under exclusive ownership and registers orphaned pending queries.
  `:120` fences callbacks after PG lease loss. Shutdown signals callbacks and
  keeps the lease until worker cleanup. `app/bootstrap.py:31` closes the model
  client only after workers drain. Repository methods close their per-call
  connections, including rollback paths. Temporary Milvus health clients close
  in `finally` at `app/bootstrap.py:71`.
- **Health semantics.** Required dependency health includes agent, VLM,
  embeddings, Milvus, FFmpeg, and ffprobe. Catalog/handshake success alone remains
  unchecked inference; the composed service reuses the actual model client.
  ASR remains optional. Storage availability means a database `SELECT 1`, local
  temporary-file round trip, and, for S3, bucket availability. It does not certify
  S3 object-write permissions, power-loss durability, or future inference success.
- **Auth/upload boundary.** `app/api.py:172` checks host, mutation origin/fetch
  site, and authentication before consuming upload bytes. Public status omits
  protected details. Session cookies are HttpOnly/SameSite Strict; external bind
  requires a token. Filename, declared/chunked size, MIME/extension, media probe,
  and duration checks precede registration. Question JSON is bounded to 8,000
  characters. Error and metadata projections omit credentials and private paths.

## Former R6 Closure Evidence

`app/indexing.py:71` now wraps `VectorIndexRuntime` construction and closes the
Milvus client on an exception before re-raising. A fresh injected-client
reproduction passed: an invalid authority root raised the expected error and the
client close callback ran exactly once. Normal caller-owned runtime cleanup is a
separate path and remains unchanged.

## Verification Evidence

All new checks used disposable local data. Temporary test files were placed on
E:. No broad suite was run to completion in this closure pass.

| Evidence | Result |
| --- | --- |
| Reviewer: `python -m pytest tests/app/test_bootstrap.py tests/app/test_api.py -k status -x -q --tb=short` | 8 passed, 27 deselected; one existing Starlette/httpx deprecation warning. |
| Reviewer: `python -m pytest tests/app/test_bootstrap.py -k "service_shutdown or live_health or catalog_only or storage_check" -q --tb=short` | 4 passed, 3 deselected. |
| Reviewer: independent API outage probe before/after guarded count | Before: 500/internal_error. After: 200/unavailable, null count, no private diagnostic. |
| Schrodinger: API focused checks | Authenticated status, upload publication, guarded health count, and verified historical frame serving passed in the owner’s focused run. The fallback now uses `filesystem_store._publish`; no `os.link`-only path remains. |
| Reviewer: bounded real-SQLite worker probe | Passed: claim-write failure became retryable, the next analysis completed once, and an error-only query failed without an answer. |
| Reviewer: clock-controlled explicit refresh probe | Passed: ordinary reads did not probe; a second live call inside 30 seconds used cache; a call after 31 seconds probed again. |
| Reviewer: injected index-construction exception | Reproduced R6: constructed client was not closed. |
| Reviewer: post-fix R6 reproduction | Passed: invalid authority root raised the expected error and closed the injected Milvus client exactly once. |
| Schrodinger: `python -m pytest tests/app/test_repository.py tests/app/test_jobs.py -k postgres -q --tb=short`, with isolated native PG test configuration | Observed owner command output: 5 passed, 40 deselected in 52.33 seconds. This includes lease exclusivity, recovery on fresh connections, and lease-loss fencing. No DSN retained here. |
| Earlier accepted cache-fix verification | Prior task evidence: 12 focused corruption regressions passed; storage-focused run 101 passed, 3 skipped. These are historical results, not rerun claims for this closure pass. |

### Current Verification Limitation

The initial six-file scoped run was stopped after four failure markers while the
shared tree was still changing. It is not counted as a successful suite. A fresh
single test, `test_callbacks_run_async_and_results_persist`, failed at the
two-second callback-start deadline. A later focused failure-recovery run stopped
at `test_database_failure_does_not_kill_worker_or_strand_running_job[claim]` because
the second job did not complete within its wait deadline (1 failed, 19 deselected).

A separate disposable-repository probe measured initialization at 11.578 seconds
and one `create_video` at 2.750 seconds. That is evidence of substantial local
write latency, not proof that every timeout is environmental. These failures
remain visible; the jobs fixes are code-reviewed and the longer bounded probe
passed, but an unconditional fresh SQLite suite pass is not claimed. The
coordinator should use the final unchanged code snapshot and existing focused
regressions to settle this during final validation.

Schrodinger was contacted directly with the closure request, both timeout
observations, and the health finding. The health fix was independently rechecked.
Final whole-application tests and query/ingestion review closure remain with the
coordinator and their assigned owners.

## Final Browser Check

Date: 2026-10-11. The live server was `http://127.0.0.1:8765`; this was a
read-only browser check against video
`5d17fd2733da4a4090af489dda531bdf`. The page loaded the actual 640 × 360,
6-second media resource with `readyState = 4`, and all three image thumbnails
reported `complete` with `naturalWidth = 640`. The fourth evidence item was real
ASR text and correctly had no fabricated thumbnail.

At 1614 × 725, the 4-second evidence marker displayed
`00:04.000 – 00:04.100` and seeking landed at `currentTime = 4` with no media
error or active seek. The player height was 348.10 CSS pixels, `object-fit` was
`contain`, the evidence heading was at Y 614.04, document overflow was false,
and scroll position was zero. At 390 × 844, media remained decoded at 640 × 360,
the seek position remained 4 seconds, all thumbnails stayed loaded, document
overflow was false, and the responsive workspace navigation was visible. The
Playwright browser reported zero console errors in both viewports.

Archived screenshots:

- `reports/screenshots/browser-final-desktop.png`
- `reports/screenshots/browser-final-desktop-seek.png`
- `reports/screenshots/browser-final-desktop-full.png`
- `reports/screenshots/browser-final-mobile.png`
- `reports/screenshots/browser-final-mobile-full.png`

The repository smoke script could not be used because the standalone Node
environment has no `playwright` package. The equivalent Playwright browser
verification was run through the configured browser tool, including the checks
above. The screenshots were first written to the browser tool's permitted
workspace staging directory and then moved to the repository report archive;
no temporary C: screenshot remains.

The causal history item is still an evidence-gap result, as expected for the
current live data. Its known gaps are human-readable, while several provider and
candidate-specific diagnostic codes remain visible verbatim in the gap list
(`candidate:...:coverage_incomplete`, `provider_0:status_partial`, and
`verification_status:partial`). This is recorded as a live UI observation; no
unrelated code changes were made during this verification pass.
