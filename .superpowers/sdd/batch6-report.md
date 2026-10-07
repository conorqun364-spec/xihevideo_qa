# Batch 6 Phase 2 implementation and verification report

Worktree: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`.
Branch: `codex/batches5-8`. No commits, staging, switching, or old-repository edits.
Shared-worker changes were preserved. This worker did not edit AgentService,
RevisionService, media/timeline, package configuration, or existing migrations.
The user explicitly authorized the existing `runtime/query_engine.py` exception.

Public entry point is the EXISTING `runtime.query_engine.QueryEngine`:

```python
engine.run_query(
    request=None,  # derive QueryRequest from engine.snapshot after identity reservation
    context=trusted_context,  # must hold the exact engine.snapshot object
    config=QueryConfig(phase3c_ready=True, phase3d_ready=True),
    rollout_context=frozen_rollout_context,
    ports=QueryPorts(
        embedding_facade=embedding_facade,
        evidence_facade=evidence_facade,
        model=structured_choice_callback,
        legacy_handler=legacy_handler,
        candidate_sink=register_candidate,
    ),
)
```

Imports: `query.query_snapshot.QueryConfig`, `query.workflow.QueryPorts`.
Incoming QueryRequest may instead be supplied but must match every snapshot field.
`rollout_context` checks run.request_id, scope, base revision, generations and freezes
its digest (including rollout policy version). It maps the causal/retrieval/media
flags and preserves trusted readiness config. Feature-off/general requires the
existing legacy_handler and preserves its return protocol; no causal tools run.

The embedding facade must be the SAME instance used by the engine's configured
`CausalFacadeExecutor` composition. Use
`VectorIndexRuntime.for_snapshot(snapshot, seed_authority=context.localization_seed_authority)`
and `EmbeddingFacade(service, frozen_adaptive_policy)`. The workflow registers
newly issued localization seeds and reads full service results after ledger execution.
`candidate_sink(candidate, context)` registers dynamic candidates for the existing
verifier provider; it must perform local registration only. QueryRepository also
persists candidate audit metadata. No Milvus logic is duplicated in query.

The evidence facade must likewise be the SAME composed instance.
`EvidenceFacade(..., directional_provider=callable)` receives
`directional_provider(step, request, context)` with code-bound direction/span.
Return exactly `status, rows, coverage_complete, gaps, evidence_refs, provenance`.
Rows carry `evidence_ref, start_ms, end_ms`; explanatory rows additionally carry
`description, relation, causal_level, subject_refs`. The facade rejects interval
and source mismatches. Older two-provider constructor and facade methods remain.

Model callback receives phase, allowed_actions, candidate_ids and bounded observation.
It returns only action, optional requested_policy, optional candidate_id. It cannot
replace query text, raise budget, invoke final, sufficiency or re-open expansion.

## Implementation by task

| Task | Implemented behavior |
| --- | --- |
| 2.1 | Deterministic eight-kind routing from original text; Phase 0 QuerySnapshot reused; QueryConfig frozen with content digest; request/context/scope identity checked; rollout flags and policy digest pinned; trusted readiness remains independent. |
| 2.2 | First external tool is localization except root-issued same-snapshot fresh cache; cache always reverified; minimal locator roles; existing facade's parallel ordered reducer retained; source receipt checks, dynamic threshold, subject-compatible NMS and stable order; ranking/coverage audit persisted. |
| 2.3 | Existing EmbeddingRetrievalService port and VectorIndexRuntime used; original Query plus qualified root-issued seeds; code-owned use/skip/required/unavailable policy; no qualified seed makes zero service/provider calls and returns the old structured unavailable protocol. Branch scores, thresholds, probe traces and truncation remain in service-result audit. |
| 2.4 | Existing one-shot CausalTransitionController extended with code-owned unresolved issuance; one existing QueryEngine/ToolExecutor path; model choices restricted to the current permitted action; model final, policy injection, sufficiency bypass and post-verification expansion denied. |
| 2.5 | All qualified candidates considered within one verification budget; failure of first candidate permits second; one query-only fallback shared by empty localization and failed verification; budget never reset; boundary refinement atomic across selected occurrences with coarse rollback; multi-occurrence temporal answers; causal ambiguity or trusted confirmed selection. |
| 2.6 | Exact per-kind direction order, clipped atomic PTS windows, direction/source validation, bounded round and stop reason audit; unsearched ranges disclosed; packet audit includes target, causes, temporal edges, mechanisms, explicit audio/visual alignment, alternatives, missing evidence, modality coverage. |
| 2.7 | Root-issued fresh confirmed occurrences only; code-owned minimum evidence and claim audit; matching subject, source and direction/relation required; conflicts deny answers; sufficiency receipt and final gate required; reported/mechanism/inference wording; coarse times rounded in prose with precision tagged in citations; gaps cannot produce full answered. |
| 2.8 | Full successful, failed, feature-off, replay and reexecution routes through existing runtime; complete artifact digest checked before code consumes observations; bounded model projection; query audit and final answer in transcript; provider-free replay and artifact-missing denial; reexecution reserves new identity. |

## Additional composition hooks

- `QueryConfig.selected_anchor_candidate_id`: trusted frozen disambiguation.
  The chosen ID must belong to a confirmed occurrence; model output cannot set it.
- `QueryPorts.cached_anchors`: root-issued fresh occurrences for the same snapshot,
  run, trace, scope, base revision and generations. Forged/copied/stale values
  cannot skip localization. Accepted cached values still consume verification.
- `QueryPorts.cancellation_token`: existing CancellationToken, passed to the
  existing executor. Cancellation yields unresolved plus runtime CANCELLED.
- `EvidenceFacade(..., media_provider=callable)` accepts
  `media_provider(stage, span, request, context)`, where stage is `context` or
  `analyze`. Return the existing causal-provider fields `status, before, target,
  after, coverage_complete, gaps, evidence_refs, provenance`. Code binds the clip
  (default maximum 5000 ms), permits at most one context/analyze pair, and runs
  sufficiency once more. Out-of-clip results fail closed. Hidden intent never
  invokes this provider. Context output cannot inject facts into the packet.
- `engine.replay_query_trace(trace_id, mode="read_only")` delegates to the existing
  RuntimeSupervisor. Replay returns audit JSON, never newly minted authority.
  Interrupted execution requires read-only replay or a fresh reexecute run;
  it cannot silently resume by granting authority to persisted candidate JSON.

The general/feature-off route requires the legacy adapter, returns its original
object unchanged, and closes the existing AgentRun with terminal ledger. Legacy
exceptions are re-raised unchanged after failed-terminal accounting. Causal
unresolved remains an AnswerEnvelope semantic status; AgentRun uses its existing
failure/cancellation/deadline/budget terminal vocabulary.

Provider PARTIAL observations are intentionally retained as partial even though
the current ToolExecutor maps them to failed-terminal attempt accounting. Query
code accepts only the matching `causal_evidence_incomplete` partial artifact,
validates it, and keeps the gaps. No failed attempt is rewritten as success.

## Owned files

- Modified: `runtime/query_engine.py`, `query/intent_router.py`,
  `query/causal/contracts.py`, `query/causal/observation_validator.py`,
  `tools/causal/embedding_facade.py`, `tools/causal/evidence_facade.py`.
- Added: `query/workflow.py`, `query/query_snapshot.py`,
  `query/causal/phase_controller.py`, `candidate_ranking.py`,
  `candidate_verifier.py`, `localization.py`, `embedding_decision.py`,
  `temporal_plan.py`, `boundary_refiner.py`, `answer_renderer.py`,
  `evidence_packet.py` (the last nine under query/causal),
  `storage/query_repository.py`, `migrations/0007_causal_query.sql`.
- Tests: `tests/causal/test_phase2_policies.py`, `test_react_workflow.py`,
  `test_phase2_security.py`, `tests/retrieval/test_query_seed_expansion.py`.

The imported plan's QueryEngine.py spelling was corrected to the existing runtime
module per the user's explicit instruction. Verification/fallback orchestration
lives in the one workflow rather than duplicated agents/modules. No old migration
or migration-runner changes were made. Migration 0007 owns immutable snapshot,
config, overlay, anchor, packet, decision and answer audit records. Source data
and fact authority remain with the existing root/repositories.

## Verification

TDD records during the session: routing/policy tests first failed (22 missing
behaviors); full-loop tests first failed at the missing existing-engine entry;
then boundary, ambiguity, cancellation, fallback, seed-timeout, cache, media,
legacy terminal accounting, hostile claims, invalid model policy, precision and
packet audit regressions were each observed failing before fixes.

Commands and results:

- `pytest tests/causal tests/retrieval/test_query_seed_expansion.py tests/runtime/test_queryengine_runtime_integration.py tests/rollout -q`: 609 passed at that checkpoint.
- `pytest tests/retrieval/test_embedding_tool_contract.py tests/retrieval/test_query_seed_expansion.py -q`: 15 passed after restoring the old no-seed protocol.
- `pytest tests/retrieval/test_query_seed_expansion.py -q`: 10 passed, including real VectorIndexRuntime, real encoder/service/facade path with an inspectable Milvus SDK double (no production fallback).
- `pytest tests/causal/test_phase2_security.py tests/causal/test_react_workflow.py -q`: 50 passed after the final precision/packet/conflict changes.
- Full suite before the final precision/packet/conflict additions: **1420 passed, 1 skipped in 51.63s**.
- Latest worker full suite: **1437 passed, 1 skipped in 55.47s**. The remaining skip is the opt-in live Milvus smoke; the coordinator owns the final full-suite/release result.
- Migration repeat after query execution: no new migrations applied; 0001-0009 all recognized with matching checksums. `PRAGMA foreign_key_check` returned `[]`.

Archived sample trace, generated from the actual existing runtime:

```text
trace_digest: sha256:f16345b71fd692ff920e0c3a9faa963cf8dbe888166f44f647660379418422ac
ledger_digest: sha256:c91b62742052b7b49600000efe145aa06b824055e71763a3c41afe0cc0c5a10a
handler_calls: locate=1, verify=1, search_temporal_evidence=3, retrieve_causal_evidence=1
directions: before, target, after
answer_status: answered_with_limitations
gaps: after:21000-60000:not_searched; coarse_boundary
read_only_replay_complete: true
```

With embedding enabled, the dual-path fixture records one query encode/search and
one seed encode/search, then three verifications for three candidate occurrences.
An empty locator uses query-only search once with zero expansion and seed calls.
Model final denial before localization yields zero facade calls. A completed
full-window search plus refined boundary produces `answered`; partial/gapped
search produces limitations or unresolved.

## Coordinator follow-up

AgentService and rollout integration are coordinator-owned. The current public
method supports `engine.run_query(context=context, config=config,
rollout_context=rollout_context, ports=ports)` with no input request rebuilding.
Use the same composed facade instances, trusted root, snapshot, and seed issuer.
Continue to pin flags/readiness before execution and keep shadow metadata/artifact
storage isolated. The coordinator owns causal schema-version/current-baseline
documentation changes following the backward-compatible envelope additions.

Real environment rollout still needs actual model/evidence/media providers and a
Milvus URI; no production deployment or human sign-off is represented by local
tests. The live Milvus smoke test is skipped without `XIHE_TEST_MILVUS_URI`.

## Known limits and review handoff

- The workflow deliberately rejects automatic resumption of a partly executed
  run. Read-only replay is supported; reexecution uses a new run identity. Root
  authority is never reconstructed from stored JSON alone.
- Temporal retrieval performs one configured bounded window per direction and
  records `round_no=1`; it does not automatically grow through the entire video.
  Remaining ranges are disclosed as `not_searched`, and prevent a fully answered
  status. Wider trusted windows can be configured before the query is frozen.
- The structured model port is a synchronous callback. Query code enforces model
  turn count and schema restrictions and records each accepted choice, but token,
  cost and transport-time accounting for that callback must be provided by the
  coordinator's model adapter. Facade provider calls use the existing executor's
  durable accounting and cancellation path.
- Current root-issued receipt/seed/cache resolution uses the existing authority
  registries internally because the old authorities do not expose ID lookup
  methods. Exact object registration checks remain mandatory; public lookup
  methods would be a future contract cleanup owned with those authorities.
- Explanatory claims must cite the validated causal packet's evidence lineage
  and match the verified anchor's subject and temporal direction. Their evidence
  IDs may differ from anchor-verification IDs. Both lineages are retained in the
  sufficiency receipt, and anchor verification remains independently mandatory.
- No production provider/environment availability is inferred from unit tests.

Coordinator-reported evidence (not rerun by this worker): live Milvus smoke
**1 passed**; actual VectorIndexRuntime -> production CausalFacadeExecutor ->
existing QueryEngine Query+Seed integration passed; actual ReAct ShadowRunner
workspace/runtime replay and unchanged production-state checks passed.

Worker status: implementation and scoped verification handed off; quiescent for
coordinator review. No additional commits, staging, service edits, or background
processes remain from this worker.

## Coordinator review correction: causal claim lineage

Reproduced the reported false-negative with an actual QueryEngine workflow:
anchor verification cited `evidence:stop`, while the validated directional
provider returned distinct `evidence:before`, `evidence:target`, and
`evidence:after` IDs. Before the fix it returned unresolved/sufficiency_failed.
The regression was observed failing before implementation.

`answer_renderer.check_sufficiency` now resolves each claim against
`packet.evidence_refs`, after validating the packet's snapshot, scope and selected
occurrence identity. Anchor verification references are preserved separately and
combined with packet lineage in the code-owned sufficiency receipt. The final
gate still requires the exact root-issued anchor and its verification evidence;
model final denial and occurrence authority were not changed.

Claim rows must have valid global PTS intervals within the frozen query span and
correct temporal direction relative to the anchor. When a row supplies scope,
source checksum, revision, video, tenant, organization, timeline, or source refs,
those values must match the validated packet/source identity. A ref carried only
by the anchor, but absent from packet lineage, cannot authorize a causal claim.

The existing `AnswerEnvelope.citations` mapping format now also contains a claim
entry for each accepted explanation: `claim`, `evidence_ref`, `start_ms`,
`end_ms`, trusted `timeline_version`, `relation`, and `causal_level`. Existing
anchor citation entries remain intact. For the regression, the claim citation
points to `evidence:before` at 0-10000 ms while the separately verified anchor
remains at 10000-11000 ms. Read-only runtime replay preserves both entries.
No contract schema, migration, service, or shared runtime changes were needed.

Modified files for this correction only:

- `src/xihevideo_causal_qa/query/causal/answer_renderer.py`
- `tests/causal/test_react_workflow.py`
- `tests/causal/test_phase2_security.py`
- This report.

Verification after the correction:

```text
pytest tests/causal/test_react_workflow.py tests/causal/test_phase2_security.py -q
57 passed in 4.42s

pytest tests/integration/test_shadow_query_runtime.py
       tests/runtime/test_queryengine_runtime_integration.py
       tests/causal/test_answer_authority.py
       tests/causal/test_verification_evidence_facades.py
       tests/causal/test_react_workflow.py
       tests/causal/test_phase2_security.py -q
178 passed in 5.85s

git diff --check on the three changed code/test files: passed
```

Coverage includes independent directional IDs, each provider declaring its own
source, matching row scope/source and trusted citation timeline, forged row IDs
outside packet refs, attempted reuse of anchor-only evidence as a causal claim,
wrong scope/checksum/timeline/interval, model final denial, root-issued answer
authority, actual query execution, and shadow runtime replay. No known unresolved
gap remains for this correction. Worker is quiescent; final full-suite ownership
remains with the coordinator.

## Final Review R4/R6 Entry Guards

The worker added `tests/causal/test_query_entry_guards.py` and the necessary
fixture definition/parent overrides. The coordinator observed 16 failures and
one passing root-reexecution control, then implemented the guards in the existing
workflow. Before any callback or authority issuance, the full-query entry reads
the persisted definition, validates its hash, rejects persisted/execution child
definitions and rejects delegated parent relationships. A root reexecution keeps
its legitimate `parent_run_id == reexecutes_run_id` relationship.

Before every model proposal, the workflow reloads persisted cancellation and
deadline state, checks the frozen snapshot deadline, verifies the token belongs
to the run and calls its existing `guard_new_work`. Canceled/expired queries
produce zero further model calls and retain terminal run/ledger accounting.

Coordinator validation:
`uv run pytest tests/causal/test_query_entry_guards.py tests/causal/test_react_workflow.py tests/causal/test_phase2_security.py tests/integration/test_query_service_rollout.py tests/integration/test_shadow_query_runtime.py -q --tb=short`
reported **79 passed in 4.75s**. No new Agent, answer authority, schema, or runtime
status vocabulary was introduced.
