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

- Batch 5 / Phase 3D: implementation complete; 188 scoped tests passed, one optional smoke skipped in that run; real Milvus 2.5.10 SDK smoke passed separately. See batch5-report.md.
- Batch 6 / Phase 2: single QueryEngine workflow complete; final review R1 fix in progress for independent causal evidence and claim citations. See batch6-report.md.
- Batch 7 / Phase 4B: scheduler complete; 70 scoped tests passed, actual scheduler/index bridge 21 passed and publication/definition integration 34 passed. Final review R2/R3 fixes in progress for cleanup capacity and checkpoint artifact reuse. See batch7-report.md.
- Batch 8 / Phase 5: local rollout controls reviewed, 152 focused tests passed. Real shadow ReAct and all 18 shadow occurrence cases added and verified. Production release remains blocked by deployment evidence/signoffs.
- Coordinator integration: AgentService frozen rollout entry, BatchService frozen admission, IndexPublicationPort receipts/recovery, migration/document updates and causal schema 2.1.0. Archived Phase 0 2.0.0 evidence unchanged.
- Final coordinator regression (2026-10-07, real Milvus enabled): **1523 passed, 0 skipped** in 103.32s. This includes R1-R6 fixes, the scheduler identity-cache performance correction, live Milvus, migrations, shadow, bridge and release tests.
- Whole-branch review: batches5-8-review.md. R1-R6 closed; final identity-cache review recorded there. Production release remains blocked by live PostgreSQL/object-storage/deployment evidence and human signoffs.
- Review updates: R1 fixed/re-reviewed (independent packet lineage + claim interval citations, 178 tests). R5 fixed/re-reviewed (batch index publication participates in rollout pause/pointer fence, 43 tests). R2/R3 Boole fixing cleanup resource hold and checkpoint artifact reuse. R4/R6 Carver fixing child answer authority and pre-model cancellation/deadline guards. Final re-review + full regression required.
- Packaging smoke: uv build succeeded; wheel includes all nine migrations. Rebuild after final code changes if delivering that wheel; current artifact is only a packaging check.
- Root checkout remains user-owned and dirty. Preserve media/timeline.py, services/agent_service.py, services/revision_service.py and any current canonical_event.py changes. Backup diff: C:/Users/hl/AppData/Local/Temp/xihe-root-user-changes-before-batch8.patch. Existing root stash predates this work; do not drop it.
- Local test Milvus stack: compose project xihevideo-causal-qa-test, URI http://127.0.0.1:19530. Process-local no_proxy/no_grpc_proxy includes localhost. No production deployment performed.
