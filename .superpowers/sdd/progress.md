# Implementation Progress

Batch 0: complete (implementation document and migration ownership contract; 4 tests passed)
Batch 1 / Phase 0: complete (contract baseline, frozen fixtures, and archived baseline batch2-phase0-baseline-v1 verified)
Batch 2 / Phase 1: complete (canonical causal tool pool and capability gates verified; integrated at 728c824)
Batch 2 / Phase 3A: complete (media revision, storage references, and PTS mapping verified; integrated at c28f114)
Batch 2 / Phase 4A: complete (runtime lifecycle, replay, cancellation, supervisor, and QueryEngine verified in the current merge)
Batch 3 / Phase 3B: complete (one-pass scan, adaptive motion peaks, smart segments, shards/windows, dynamic frame strategies, checkpoint/resume, and readiness)
Batch 4 / Phase 3C: complete (evidence projection, append-only observations, dedupe, versioned merge profiles, complete-link/medoid aggregation, EventOccurrence revisions, CanonicalEvent, and coverage-aware absence semantics)
Phase 3C to Phase 2 handoff: complete (storage occurrences are issued through the root-owned query occurrence authority; stale, invalid, mismatched, or unconfirmed rows are rejected)

Phase 4A Task 4A.1: complete (commits af79627..16b0b5b, review clean)
Phase 4A Tasks 4A.2-4A.6: complete (runtime suite: 178 passed; compileall and staged diff checks clean)
Batch 3/4 verification (2026-09-15): complete (events: 81 passed; preprocessing/frames: 45 passed; migration/document gates: 25 passed; full suite: 948 passed; compileall and diff checks clean)

Batches 5-8 (2026-10-07), branch codex/batches5-8 from 5202c25:

- Batch 5 / Phase 3D: implementation complete; real Milvus 2.5.10 SDK smoke included in the final full regression with no skips. See batch5-report.md.
- Batch 6 / Phase 2: single QueryEngine workflow complete; independent causal evidence, claim citations, root answer authority and pre-model cancellation/deadline guards verified. R1/R4/R6 closed. See batch6-report.md.
- Batch 7 / Phase 4B: scheduler and index bridge complete; cleanup capacity reservations, validated checkpoint artifact reuse and shared rollout publication fencing verified. R2/R3/R5 closed. See batch7-report.md.
- Batch 8 / Phase 5: local rollout controls reviewed, 152 focused tests passed. Real shadow ReAct and all 18 shadow occurrence cases added and verified. Production release remains blocked by deployment evidence/signoffs.
- Coordinator integration: AgentService frozen rollout entry, BatchService frozen admission, IndexPublicationPort receipts/recovery, migration/document updates and causal schema 2.1.0. Archived Phase 0 2.0.0 evidence unchanged.
- Final coordinator regression (2026-10-07, real Milvus enabled): **1523 passed, 0 skipped** in 103.32s. This includes R1-R6 fixes, the scheduler identity-cache performance correction, live Milvus, migrations, shadow, bridge and release tests.
- Whole-branch review: batches5-8-review.md. R1-R6 closed; final identity-cache review recorded there. Production release remains blocked by live PostgreSQL/object-storage/deployment evidence and human signoffs.
- Root integration: implementation commit fb8d57c merged into codex/phase0-1-3a-4a. Post-merge regression with the user's edits restored: **1523 passed, 0 failures, 0 skipped** in 129.51s, including real Milvus. Evidence: reports/batches5-8-postmerge-results.xml.
- Packaging smoke after final code changes: uv build succeeded; wheel includes all nine migrations. Artifacts: C:/Users/hl/AppData/Local/Temp/xihe-batches5-8-dist.
- Root checkout retains the user's unstaged edits in media/timeline.py, services/agent_service.py and services/revision_service.py. All original added lines were preserved; timeline.py and revision_service.py match the pre-merge contents after newline normalization. Backup diff: C:/Users/hl/AppData/Local/Temp/xihe-root-user-changes-before-batch8.patch. The older root stash predates this work and remains untouched.
- Local test Milvus stack: compose project xihevideo-causal-qa-test, URI http://127.0.0.1:19530. Process-local no_proxy/no_grpc_proxy includes localhost. No production deployment performed.

Standalone application delivery (2026-10-11):

- Root integrated application commit d2bfefc with the user's three core-file edits retained. Chinese browser workspace, FastAPI/CLI, real FFmpeg/model adapters, persistent jobs, evidence and audited queries are implemented.
- PostgreSQL and immutable filesystem/S3 backends are implemented. Joint PostgreSQL/S3 ingestion, query, restart and cold-cache media/thumbnail hash verification passed using dedicated local services.
- Final full root regression with real Milvus/PostgreSQL/S3: **1893 passed, 2 skipped** in 443.28 seconds. Both skips require Windows symlink privileges. Evidence: reports/application-final-pytest.xml.
- Corrected internal worker-stop signals being mistaken for user cancellation; regression was reproduced before the fix. Smoke queries now require complete traces and acceptable execution status. Provider failures are not counted as successful evidence-gap queries.
- Desktop/mobile browser checks passed with decoded media, three thumbnails, timestamp seeking, no overflow and zero console errors. Chinese gap labels preserve raw audit codes in the backend.
- Docker data migrated to E: with the original virtual disk retained. The current Milvus compose project is xihevideo-causal-qa-final-clean; etcd metadata uses the SSD after measured HDD fsync stalls. Vector data remains on E:.
- Windows start/stop operations and packaging are provided. Main application runs at http://127.0.0.1:8765. Local acceptance, restart commands, retained recovery data and limitations: reports/application-verification.md.
- Production release is still gated on target-environment evidence, representative model evaluation, operational drills and named human signoffs. No production deployment is claimed.
