# Ingestion Performance Implementation Plan

> **For agentic workers:** Use subagent-driven-development for the disjoint indexing and captioning tasks. Preserve the dirty working tree; do not commit unrelated work.

**Goal:** Remove abandoned-job blockage and reduce ingestion overhead without reducing sampling density or weakening evidence validation.

**Architecture:** Keep the existing immutable evidence and scheduler contracts. Recover application-owned abandoned work only under exclusive process ownership and termination verification. Add bounded caption concurrency, optional batched encoder support and exact-key readback; reuse operational telemetry for analysis jobs.

**Tech Stack:** Python 3.11, FastAPI, SQLite/sqlite-vec, existing HTTP model adapters, pytest, Node frontend tests.

## Global Constraints

- Preserve 3 FPS, CurveStream selection, original PTS, scope isolation and immutable index publication.
- Never infer physical termination from lease expiry alone. Do not loosen max_per_video.
- Retain original data/configuration/history. Do not print secrets or modify reference repositories.
- Conservative defaults: 2 concurrent caption requests across this ingestion service; embedding chunks of 32 inputs with bounded text budget.
- Do not run network-dependent tests against real models except an explicit bounded live smoke.
- Tests precede production changes. Existing partial fixes remain authoritative.

## Tasks

- [x] Recovery: add app-owned scheduler cleanup under JobManager exclusive startup ownership; verify abandoned subprocesses cannot continue writing before release. Scope cleanup to matching ingestion jobs, preserve unrelated scheduler work, and record terminal state/cleanup evidence. Test orphaned running and terminal app jobs, independent active owners, failure-closed recovery and retry admission. Files: app/jobs.py, new app/ingestion_recovery.py, tests/app/test_ingestion_recovery.py.
- [x] Captioning: retain batches of 4 and cache identities; use bounded concurrent requests with deterministic ordered publication on the owning SQLite thread, cancellation drains, failed batches do not publish invalid evidence. Add caption_concurrency and embedding_batch_size settings with validation. Measure preprocessing, captions, transcription and indexing; mark scheduler waiting separately. Files: app/ingestion.py, app/settings.py, tests/app/test_caption_concurrency.py, tests/app/test_settings.py.
- [x] Indexing: add optional encode_many with legacy fallback, chunk evidence input, validate all batch outputs, reuse existing local vectors, batch atomic vector writes, exact primary-key readback, and preserve the existing final reconciliation gates. Preserve resume/CAS semantics and metrics contract. Files: retrieval/encoders.py, retrieval/indexer.py, app/indexing.py, tests/indexing/test_batched_indexing.py. Parent integrates cancellation adapter in ingestion.py after worker handoff.
- [x] Analysis diagnostics: propagate bounded operational telemetry through analysis workers, expose per-job diagnostics with sanitized API projection, show queue versus processing state and elapsed time in UI. Files: app/jobs.py, app/api.py, app/telemetry.py, app/static/model.js, app/static/views.js and focused tests.
- [x] Integration: run targeted scheduler/app/indexing/frontend tests, independent review, full regression, verify live startup and bounded real ingestion when configured. Document measured request/readback reductions separately from unmeasured wall-clock speedup. Update README and .env.example.

## Verification Commands

```powershell
.venv/Scripts/python.exe -m pytest tests/app/test_ingestion_recovery.py tests/app/test_caption_concurrency.py tests/indexing/test_batched_indexing.py -q
.venv/Scripts/python.exe -m pytest tests/app tests/indexing tests/runtime -q
node --test tests/frontend/*.test.mjs
.venv/Scripts/python.exe -m pytest -q --junitxml=reports/ingestion-performance-20261024.xml
git diff --check
```

## Execution Ledger

2026-10-24: User approved preserving precision while optimizing recovery, telemetry, bounded VLM concurrency and vector batching. Existing service was unreachable during the proposal inspection; live state must be rechecked before restart.

2026-10-24 review: preserve all three existing full reconciliations around validation/publication; only repeated staging scans are removed. Recovery is startup-only and SQLite-only. Legacy media work has no process receipt, so recovery requires a host boot newer than the work/lease activity; same-boot and PostgreSQL recovery fail closed. Mixed batches, unrelated lease cleanup, cancellation history and lease-less running work receive regression coverage.

2026-10-24 completion: full regression 2388 passed / 35 skipped; final shutdown lifecycle fix independently passed 39 tests / 3 skips, followed by 86 batching/store/diagnostics tests. Frontend 43 tests passed. Six-second live CurveStream smoke completed in 9.181 seconds, with 4 evidence rows and 2 embedding requests (probe plus one batch). Desktop/mobile live browser checks passed. Legacy startup blockage recovered with zero open leases. See reports/ingestion-performance-2026-10-24.md for measurements, review closures and conservative recovery boundaries.
