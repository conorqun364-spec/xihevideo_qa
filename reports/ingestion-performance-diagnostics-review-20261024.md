# Independent analysis diagnostics integration review - 2026-10-24

## Finding

### CLOSED: P2 graceful shutdown left queued analysis metrics live and unpersisted

**Re-review status (2026-10-24): closed.** The parent fix at `app/jobs.py:434-440` reconciles retained telemetry after `request_shutdown()` returns from its committed transaction. `_complete_metrics()` finishes and removes only terminal jobs, leaving pending/running metrics with their existing owner. The new regression independently passed and confirms persisted cancelled diagnostics, removal from the manager, unchanged queued-job elapsed time after drain, and running-job metrics remaining incomplete until the callback is released. No further concrete issue was identified in this correction.

**Location:** `src/xihevideo_causal_qa/app/jobs.py:434` (shutdown transaction and the following recovery call); related admission code at lines 218-222 and terminal metrics cleanup at lines 132-138.

**Original defect, before the fix:** `submit_analysis()` creates and retains a telemetry object before a queued job starts. During `close()`, `repository.request_shutdown()` directly changed pending jobs to `cancelled` (repository lines 294-307), bypassing `_finish_job()` and `_complete_metrics()`. `_retry_failures()` only visited `_recovering`, and the stopped workers no longer executed ordinary pending jobs, so there was no later finalization path for those queued metrics.

**Previously observed consequence:** After shutdown had fully drained, the database job was cancelled but its live summary still said `stage='queued'`, `complete=false`; elapsed time continued increasing. The closed manager retained the object and its `analysis-metrics/<job_id>.json` file did not exist. GET `/api/jobs` could therefore return unfinished diagnostics for an already terminal job while the process retained the manager. The diagnostics disappeared after a true process restart instead of preserving a terminal record.

**Deterministic reproduction, using temporary metadata only:**

1. Create two videos and a `JobManager(max_workers=1)`.
2. Submit the first analysis and hold its callback with an event.
3. Submit the second analysis; it remains queued and gets its admission telemetry object.
4. Call `close(timeout=0)`, release the running callback, then call `close(timeout=3)` and verify it returns true.
5. Read the second job and its telemetry, then read telemetry again after 50 ms.

Original reproduction result, before the fix:

```text
job_status: cancelled
diagnostic_stage: queued
complete: false
retained_by_closed_manager: true
persisted: false
elapsed_still_increases: true
```

**Correction implemented by parent:** After the shutdown transaction succeeds, reconcile retained telemetry against authoritative job statuses and finalize/remove only those already terminal. Running callbacks keep their metrics alive until their existing drain and terminal publication path completes. The new test checks the persisted JSON directly as well as readback after manager drain; this re-review did not launch a separate process-restart test.

## Reviewed behavior

The review covered parent changes in `app/jobs.py`, GET `/api/jobs` in `app/api.py`, `run_process` in `app/preprocessing_adapter.py`, frontend `static/model.js` and `static/views.js`, `tests/app/test_analysis_diagnostics.py`, `tests/frontend/analysis-diagnostics.test.mjs`, and the ingestion performance plan. The shared telemetry reader, repository shutdown/terminal transactions, existing query telemetry ownership, and focused query tests were read as dependencies. Caption-owned implementation and tests were excluded from review.

No additional concrete defect was identified in the reviewed surfaces:

- Normal completion calls `finish_job()` before freezing metrics. Since the repository transaction context exits before the method returns, the terminal commit is included. Failed/uncertain publication retains the same metrics object for reconciliation.
- `activate()` binds context without finishing it, preserving JobManager ownership. Managed query execution reuses the object keyed by query ID; terminal replay preserves previous latency. Query cancellation, publication failure, recovery, and commit-then-connection-error cases passed their focused regressions.
- GET `/api/jobs` remains authenticated and adds analysis diagnostics via `read_telemetry()`. Persisted summaries are limited to 16 KiB, 64 unique stage records, constrained labels, finite nonnegative numeric durations, integer positive counts, and the exact permitted field sets. Invalid files are omitted without returning their contents. Query metrics remain in their separate directory/API path.
- The `media.process` measurement surrounds the existing subprocess function, including its cleanup path, without adding command arguments or subprocess output to telemetry. No subprocess behavior change was found in the timer wrapper.
- The frontend recognizes `waiting_resources` separately from preprocessing and renders only known ingestion duration labels through text nodes. The analysis addition is gated by job kind; focused existing query stage/elapsed rendering checks passed.

## Validation

Only focused checks and temporary reproductions were run; no broad suite was repeated.

- `.venv/Scripts/python.exe -m pytest tests/app/test_analysis_diagnostics.py tests/app/test_query_diagnostics.py tests/app/test_jobs.py -k 'diagnostics or query_metrics or reuses_managed or media_process_time' -q --tb=short` -> **15 passed, 31 deselected in 12.16s**. One existing Starlette/httpx deprecation warning.
- `node --test tests/frontend/analysis-diagnostics.test.mjs` -> **1 passed**.
- `node --test --test-name-pattern='diagnostics|stage|elapsed' tests/frontend/contracts.test.mjs` -> **4 passed**.
- Temporary API probe: unauthenticated GET `/api/jobs` returned 401; a valid persisted summary round-tripped; five malformed variants were omitted with HTTP 200 and no synthetic-secret leak (extra top-level field, NaN elapsed time, extra nested field, path-like stage, boolean count).
- Temporary lifecycle probe reproduced the P2 finding after every worker drained.
- Fix re-review: `.venv/Scripts/python.exe -m pytest tests/app/test_analysis_diagnostics.py::test_shutdown_freezes_and_persists_queued_analysis_metrics -q --tb=short` -> **1 passed in 0.99s**, with the same existing Starlette/httpx deprecation warning. This was the only test run during re-review; no broad suite was repeated.

The original two analysis tests covered successful live/completed diagnostics and a successful subprocess timer. The parent has now added `test_shutdown_freezes_and_persists_queued_analysis_metrics` to cover the previously missing queued-shutdown lifecycle.

This review made no production or test edits, no commits, and no live server/database access. Only this report was added. Parent integration and full regression remain parent-owned.
