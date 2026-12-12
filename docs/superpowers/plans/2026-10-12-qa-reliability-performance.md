# QA Reliability and Performance Implementation Plan

The user approved repairing the findings in `reports/qa-diagnosis-2026-10-12.md`.
Execute in this session using test-driven implementation and parallel agents for
disjoint components. No additional design approval is needed.

Goal: distinguish usable limited answers from failures, prevent premature QA,
remove avoidable latency and improve evidence recovery without weakening audits.

Architecture: retain the authoritative QueryEngine and immutable source evidence.
Use separate configurable metadata/object paths, structured per-query monotonic
timing, semantic failure mapping, bounded query-time evidence refinement and
deterministic routing for actions with no real choice.

Constraints: preserve the three existing user-modified core files. Reference
projects are read-only. No credentials in logs/reports/browser. Never fabricate
coverage, causes or speech. Retain original data on migration, use SQLite backup,
and only start the application after migration/recovery checks pass.

## 1. State and Interface

- [x] Add regression cases for not-ready API admission, failed historical provider
  results, successful limited answers, missing causes and elapsed/progress views.
- [x] Block questions before analysis is ready; render answer limitations
  separately from unresolved evidence and service failures. Preserve citations.
- [x] Map provider/runtime failures to failed with a safe error code and retry;
  retain genuine unresolved evidence with a specific, honest explanation.

## 2. Storage and Timing

- [x] Support XIHE_DATABASE_PATH and XIHE_OBJECTS_DIR independently of DATA_DIR.
  Keep defaults/backends compatible and job ownership bound to metadata path.
- [x] Record query admission/preparation, evidence, index connection, manifest,
  model, storage and workflow timings without prompt bodies or private paths.
  Persist bounded timing summary separately from immutable answer evidence.
- [x] Migrate this machine's small metadata/audit working set to SSD with backup,
  integrity checks and retained original media; keep bulk Docker data on E:.

## 3. Query and Evidence

- [x] Skip proposal model calls when neither action nor candidate nor policy
  requires choice. Keep the embedding policy decision and all code-owned gates.
- [x] Separate target-event confirmation from cause explanation. Independently
  verify transcript targets from actual audio instead of static frames.
- [x] Add bounded query-time frame refinement with original PTS, immutable
  dependencies and narrow verified spans. Do not certify missing frame gaps.
- [x] Keep recoverable per-candidate failures from discarding valid independent
  observations; distinguish inability to establish a cause from technical errors.

## 4. Verification and Delivery

- [x] Run targeted red/green regressions, full suite, UI contracts and actual
  desktop/mobile API/browser workflow. Test real visual, temporal, causal and
  speech questions plus history/restart and missing-service behavior.
- [x] Compare the previously slow red-square question with recorded phase
  timings; document exact results and remaining limits without invented SLAs.
- [x] Review changes, retain user edits, start local service and save report.

Acceptance: `reports/qa-fixes-verification-2026-10-12.md`. Final red-square
request 8.993 seconds (previous history 297.196); full regression 2020 passed,
35 environment skips, final targeted 10 passed, frontend 37 passed, real Milvus
1 passed. Real source-audio, semantic causal refusal, desktop/mobile history and
restart timing preservation verified. PostgreSQL/S3 were not revalidated live.
