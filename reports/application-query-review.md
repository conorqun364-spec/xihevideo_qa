# Independent Application Query Review

Coordinator update: the indexing constructor-failure observation below was
closed and reproduced in `application-runtime-review.md`. Final real-backend
regression and delivery evidence: [application-verification.md](application-verification.md).
The independent review's original verdict and reproductions are retained below.

Reviewed 2026-10-11 before integration. Scope: `app/query_service.py`, `app/query_providers.py`, `app/indexing.py`, and changes to `query/workflow.py`, `query/causal/answer_renderer.py`, `query/causal/phase_controller.py`.

Repository root: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`. All abbreviated source paths below are under `src/xihevideo_causal_qa/`. Production code was read-only; this report is the only source-tree write by this review. Reproductions used disposable databases and the existing test provider/SDK injection boundaries. No live provider requests or secret configuration reads.

## Current Final Verdict

**Spec compliance: PASS. Code quality: PASS for R1–R5.** The fixes and regressions are closed in the [Closure Review](#closure-review). Independent targeted verification passed **11 tests in 19.69s**. The separate indexing constructor-failure observation remains open and is recorded after the closure verdict.

## Initial Review (Historical)

The following FAIL verdicts and findings describe the pre-fix state. They are retained for audit history; the current verdict is the PASS above and in the Closure Review.

### Spec Compliance: FAIL

The implementation follows the intended real QueryEngine composition, but frozen replay, stale-source gating, verification coverage, and cancellation/result consistency need correction before integration. Baseline: application completion plan Task 4 and global constraints; frozen architecture plan requires replay from frozen snapshots and persisted observations only (line 44).

| Requirement | Result | Evidence |
| --- | --- | --- |
| Existing QueryEngine owns answers; no production test/fake paths | PASS | `app/query_service.py:135`, `:181`; `query/workflow.py:421`; reviewed production files contain no test imports, fake vectors, or canned provider-success paths. |
| Shared authority root and scoped, published vector runtime | PASS | `app/query_service.py:154`, `:163`, `:166`, `:168`, `:205`; `app/indexing.py:53`, `:59`, `:66`. Frozen contract, generation and source scope checked; localization seeds and retrieval share the exact root. Targeted original-query embedding and child-authority tests pass. |
| General answers use independently verified descriptions | PASS, with coverage limitation below | `query/workflow.py:294`; `query/causal/answer_renderer.py:100`, `:218`. No directional packet needed for descriptive QA; verified descriptions and coarse citations are retained. Current visible-state prompt addresses the reported static-scene rejection. |
| Ingestion gaps survive general, temporal and causal answers | PASS | `app/query_service.py:184`; `query/workflow.py:45`, `:152`; source-gap tests pass. `occurrence_verification_pending` is removed only after a confirmed occurrence. |
| Provider failure cannot become event absence | PASS | Injected HTTP 503 at localization, verification and directional stages yielded unresolved answers, explicit gaps, zero citations and null absence proofs. |
| New queries reject stale source revisions | FAIL | R1. Source byte equality is checked, lifecycle status is not. |
| Replay remains bound to frozen evidence and available artifacts | FAIL | R2 and R3. Missing original image is ignored; mutable application rows alter replayed citations. |
| Sparse or truncated verification cannot certify full candidate coverage | FAIL | R4. Eight sampled images certify an 18.1-second candidate. |
| Cancellation and replay agree on final result | FAIL | R5. Final-return cancellation is undone by the replay path. |

### Code Quality: FAIL

### R1 [P1] New queries can answer from a stale source revision

Location: [query_service.py:119](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/app/query_service.py:119), with readiness at line 127.

`MediaRepository.get_revision()` validates identity and storage checksum, but does not reject the revision's lifecycle status. `phase3c_ready` is derived from the mutable app `ready` flag and nonempty evidence rows. Calling the real public `MediaRepository.mark_revision_stale()` leaves those rows and the published generation intact; a new query still runs and answers.

Reproduced using `tests.app.test_query_service.fixture.__wrapped__` in a disposable directory: mark its source revision stale with reason `source_invalidated`, confirm status is `stale`, then call `answer()` on the untouched pending query. Output: `status=succeeded`, `answer_status=answered_with_limitations`, 11 provider calls, 2 citations, no stale-source gap.

Required fix: validate source lifecycle through `get_revision_metadata()` before granting query readiness/provider access. Define whether an explicitly historical query may use superseded media separately from new queries. Add a regression using `mark_revision_stale()` without artificially staling every descendant.

### R2 [P1] Replay reports complete after a cited source image is deleted

Locations: [query_service.py:300](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/app/query_service.py:300), [workflow.py:485](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:485).

The replay check covers tool observation artifacts. The workflow renames evidence references and lists only runtime observation artifact IDs; `history()` does not additionally resolve the immutable EvidenceSpan/artifact/image dependencies used to produce the answer. The original inspection image can disappear while history still certifies complete evidence.

Reproduced: execute the fixture query successfully, delete only its `event` thumbnail through `objects.delete()`, then call `history()` and `answer()` again. Output: `complete=true`, zero missing artifact IDs, replay `status=succeeded`, 2 citations.

Required fix: freeze and retain a manifest of evidence artifacts and inspected image dependencies for the query, validate their bytes/digests during replay, and surface missing dependencies as incomplete replay without provider calls. Do not require mutable app evidence rows for this manifest.

### R3 [P1] Citation projection reintroduces mutable evidence during replay

Location: [query_service.py:237](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/app/query_service.py:237), especially lines 249-251; replay dispatch at line 83.

`_result()` resolves every citation against current `app_evidence`, although the answer belongs to a frozen run. It checks only ID existence and interval overlap. Artifact identity, thumbnail lineage and description are not checked there. `StoredEvidence` performs those checks only on initial execution. A reanalysis also replaces these mutable rows, so removed IDs can break otherwise valid historical results.

Reproduced: complete a temporal query, replace the same `event` row using `save_evidence()` with description `UNVERIFIED REPLACEMENT`, artifact `unrelated-artifact`, and another thumbnail key while preserving its ID/time. Replay returned `status=succeeded`, the replacement description and artifact, with zero new model calls.

Required fix: render historical citations from immutable run-bound evidence and artifact references. Never use an unvalidated current display row as a historical claim or artifact authority. Add both mutation and row-removal/reanalysis regressions.

### R4 [P1] Truncated sparse verification upgrades full-span coverage

Locations: [query_providers.py:252](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/app/query_providers.py:252), line 301 and line 304; [workflow.py:285](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:285).

Verification takes the first eight image rows and unconditionally uses `_verification(..., complete=True)`. It neither reports truncation nor checks covered intervals. The workflow treats that flag as the gate for issuing a confirmed occurrence over the entire candidate span. A coarse full-span transcript candidate or a wide retrieved candidate can therefore turn a verified single visible state into a confirmed full-span occurrence.

Reproduced directly at the real provider adapter boundary: ten frames at 2-second intervals, each spanning 100 ms; candidate `[0,18100)`; deterministic provider confirms only the first frame. Exactly eight frames are inspected, but output is `status=succeeded`, `event_status=confirmed`, `coverage_complete=true`, evidence refs `['frame-0']`.

Required fix: distinguish successful inspection of sampled observations from complete candidate coverage. Split/narrow candidates to supported intervals, or return partial coverage with explicit truncation/sampling gaps and keep the wider occurrence unresolved. Preserve the useful single-frame general-QA path for its actual interval. Add a wide ASR/vector candidate regression as well as the bounded adapter case.

### R5 [P2] Final-return cancellation is reversed on replay

Locations: [query_service.py:187](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/app/query_service.py:187), lines 193-197 and 80-83; result persistence at line 270.

When cancellation arrives just after `AgentService.run_query()` has committed success, the application returns/persists `unresolved` with `cancelled`. The exception handler deliberately cannot change the already-terminal core run. The next call uses only `run_id` and replay completeness, ignores the saved cancellation outcome, and returns the successful answer. `_persist()` also writes query fields before JobManager's final cancellation/ownership transaction.

Reproduced by wrapping `AgentService.run_query` to set the cancellation event immediately after the original returns. First output: `unresolved`, gaps `['cancelled']`. Core history: `succeeded`, `answered_with_limitations`. A second call with a fresh unset event: `succeeded`, nonempty answer.

Required fix: choose one durable finalization winner and make replay honor it. Coordinate application result publication with JobManager's cancellation/ownership transaction; preserve historical core trace without silently resurrecting an application-cancelled result. Add a final-return race/replay regression, not only pre-call cancellation tests.

## Verification

Targeted command, with a new unique `--basetemp` under the worktree's ignored `.pytest_cache` on E:

```text
.venv/Scripts/python.exe -m pytest tests/app/test_query_service.py tests/app/test_indexing.py tests/causal/test_query_entry_guards.py tests/causal/test_react_workflow.py::test_provider_failures_never_become_absence tests/causal/test_react_workflow.py::test_full_query_reuses_existing_runtime_and_persists_answer_for_read_only_replay --basetemp=<unique-review-temp> -q --tb=short
```

Result: **49 passed in 109.52s**. The initial attempt used the default C: temp directory and produced 42 passes / 7 fixture-setup errors (`disk I/O error` / `database or disk is full`); C: had zero free bytes. No shared files were deleted. The E: rerun passed. No broad regression or live-provider suite was run.

All five findings were reproduced outside that existing suite with disposable test data. The fixture replaces only provider/remote SDK boundaries; the real repository, artifacts, core QueryEngine and facade stack run. R4 isolates the actual provider adapter with a minimal candidate/evidence container. The new cases are not covered by the current passing suite.

## Reviewed Source Identity

SHA-256 at report creation (concurrent worktree; findings refer to this snapshot):

| Path | SHA-256 |
| --- | --- |
| `app/query_service.py` | `E36F183091274C74EAF6A517714E35431B6975DA4E302BEE4EF2D5949605E7C4` |
| `app/query_providers.py` | `FB0DD7E7B68566D39654B96E30B74BD53AB4163ACED7CE809257671FC0354B12` |
| `app/indexing.py` | `60BEAC7F3CC88122DF53F07EC9DD3B3408A388EFE0E76B1ADAAF7846E18E3EFF` |
| `query/workflow.py` | `16A0E76CB71E2B3993BA68F0BFA67156EAFC5A929752625EE7BE1C4025A7AB8D` |
| `query/causal/answer_renderer.py` | `E8B2A223A74AF5C64A1DDD9272450B8FD895BC9264769EB546C844A1683A43FD` |
| `query/causal/phase_controller.py` | `245BC82AC059A4669B511565CF94B18F4D6CDF8A7B79421DE0849A92B1BCE27E` |

## Closure Review

Re-reviewed after Heisenberg's production fixes landed. Production query/core files remained read-only for this review. The first report's five findings are closed by targeted regressions and the current source:

| Finding | Closure evidence | Status |
| --- | --- | --- |
| R1 stale source lifecycle | `app/query_service.py:138-140` requires the persisted revision status to be `active` after scoped media validation. `test_stale_source_revision_blocks_new_query_before_provider_calls` marks the real revision stale and observes no provider calls plus `revision_mismatch`. | **CLOSED** |
| R2 missing frozen evidence/image dependency | `query_providers.py:175-195` writes a run-bound evidence dependency manifest; `query_service.py:346-385` validates scope, artifact bytes, and dependencies during history replay. `test_missing_frozen_source_image_makes_history_incomplete_without_provider_calls` and `test_frozen_manifest_retains_source_artifacts_and_rejects_corrupt_image` both prevent a successful replay. | **CLOSED** |
| R3 mutable citation projection | `query_service.py:387-388` projects replay citations from manifest rows, not current `app_evidence`; `_result` accepts the explicit immutable `evidence_rows` argument at `:257`. `test_replay_uses_frozen_manifest_after_app_evidence_is_mutated_or_removed` preserves original description/artifact identity with zero new model calls. | **CLOSED** |
| R4 sparse/truncated verification coverage | `query_providers.py:326-342` adds truncation and sampling gaps and returns partial/unresolved coverage; wide vector/transcript candidates are rejected by `test_wide_sparse_verification_is_partial_and_cannot_confirm_full_span` and `test_wide_transcript_candidate_never_becomes_full_span_occurrence`. | **CLOSED** |
| R5 cancellation/result replay race | `query_service.py:92-103`, `:295-314` honors durable cancelled/failed state and uses standalone CAS; `app/repository.py:218-224` makes managed `finish_job` the terminal publisher and clears losing query output on cancellation. Both `test_final_return_cancellation_is_durable_across_replay` and `test_job_manager_cancellation_after_core_success_clears_and_fences_replay` pass; the latter leaves the core trace `succeeded` but returns no resurrected answer. | **CLOSED** |

Independent targeted verification run:

```text
.venv/Scripts/python.exe -m pytest tests/app/test_query_service.py -k "stale_source_revision or frozen_manifest or frozen_source_image or wide_sparse or final_return_cancellation or managed_query or job_manager_cancellation or wide_transcript or manifest or corrupt" -q --tb=short
```

Result: **11 passed, 25 deselected in 19.69s**. This selection covers all five original findings and the new managed final-return, wide transcript/vector, protected-thumbnail, corrupt-image, manifest-deletion, and history-redaction regressions. No production files were edited by this review and no live provider calls or secrets were used.

### Final Verdict

For the reviewed R1–R5 surface, **spec compliance: PASS** and **code quality: PASS**, conditional on retaining the listed regressions. The initial report's overall FAIL verdict is historical and remains above as the pre-fix record; the closure verdict supersedes it for integration review.

## Additional Indexing Observation

Outside R1–R5 and outside this review's write scope, `app/indexing.py:66-72` constructs `MilvusStore` and then passes it to `VectorIndexRuntime`. If the runtime constructor raises, the newly opened client is not closed because the caller's `finally` block is not reached. Add a constructor-failure regression and close the store on that path before integration. This code-read observation was relayed to Heisenberg for the coordinator; it was not independently reproduced in this closure pass and does not change the R1–R5 closure verdict.
