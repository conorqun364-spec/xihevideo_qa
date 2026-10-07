# Batches 5-8 whole-branch review

Date: 2026-10-07. Status: whole-branch and final narrow optimization reviews complete.
Current-content cutoff: 13:59:08 +08:00, with the inherited private-slot identity
cache. R1-R6 and intermediate optimization finding F1 are closed.

Workspace: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`.
Branch: `codex/batches5-8`. Base and HEAD:
`5202c25b8148fcf0746f59e3411f06a3fad1062f`.

The implementation is staged/uncommitted. This review covers the working content
against the baseline, including the late batch-service adapter, rather than an
empty base-to-HEAD commit diff. Sources reviewed include both supplied snapshots:
`C:/Users/hl/AppData/Local/Temp/xihe-batches5-8-review.patch` and
`C:/Users/hl/AppData/Local/Temp/xihe-batches5-8-review-final.patch`.
The latter has SHA-256
`7c05b1d5d6417546b01f582d5c2aaf14bd57b5e96a059ac4933bab9a1b354a5e`.
Line references below identify files at the original cutoff unless a follow-up
is stated. No actionable correctness, security, data-loss or required-behavior
finding remains open against the current reviewed content.

## Final narrow optimization re-review

### F1. Resolved: intermediate `cached_property` incompatibility

The earlier finding applied only to an intermediate `cached_property` edit.
That code is absent from the current file. I re-read the actual file after the
coordinator's correction and verified the inherited private-slot implementation.

Current locations:
[batch/contracts.py:57](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/contracts.py:57)
defines the non-dataclass `_WorkIdentity` base with `_identity_digest` as its only
slot; line 97 computes the digest during `WorkItem.__post_init__`; line 116 reads
it through the original property. `work_id` retains its existing derivation.

No identity formula or serialized field change was found. The digest is computed
using the unchanged `idempotency_key_for` after input validation/freezing.
The inherited slot is excluded from `dataclasses.fields`, and the repository's
canonical serializer iterates exactly those fields. `dataclasses.replace`
constructs a new instance and recomputes the identity. Persisted JSON decode also
constructs a new WorkItem and initializes the private slot.

Reviewer checks with existing fixtures passed: direct identity access; equality
with the original digest function; changed identity fields versus excluded
batch/budget/resource fields; replacement recomputation; canonical JSON and
digest roundtrip through `decode_work`; exclusion of the cache from dataclass
fields/payload; and exactly one digest computation per instance despite 100
repeated identity reads. No source or test files were changed by the reviewer.

Coordinator-reported final narrow verification: scheduler/contracts/fairness/
resources **41 passed in 14.63s**, including the 180-item stress case in **8.78s**
with the original 15-second limit retained. The reviewer did not repeat stress
or broad suites. F1 is closed; the current optimization is accepted with no
identity-semantics finding in the reviewed persistence and scheduler paths.

## Findings and disposition

### R2. Resolved P1: lease expiry releases capacity before canceled work finishes cleanup

Locations: [batch/repository.py:287](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/repository.py:287)
and [batch/scheduler.py:106](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/scheduler.py:106).
The unconditional expired-lease release is at repository line 292.

Reproduced with public scheduler/repository APIs, one CPU slot, a one-second lease
and a handler whose async finalizer waits on an event. After cancellation starts
the finalizer, advancing the clock beyond expiry and calling `claim_next` for
another batch produces:

```text
cleanup still running: True
original batch reported: cancelled
new work admitted while old resource still held: True
recorded cpu capacity: 1
```

The reported capacity belongs to the new claim; the old computation still holds
its resource. The monitor stops heartbeating while awaiting cleanup, and
`_reclaim` finishes the old work and releases its lease without cleanup or resource
revocation confirmation. Database write fencing does not stop physical resource
use. Expired quarantined leases also have no confirmation requirement before
their capacity is released.

This violates Phase 4B hard resource bounds and cancellation-after-cleanup.
Keep a durable cleanup/revocation hold and its capacity until cleanup or
authoritative resource revocation is confirmed. Live cleanup needs a
heartbeat/recovery path that remains valid after cancellation/deadline.
Follow-up: the durable cleanup reservation now retains physical resource capacity
and hierarchical admission slots. The focused tests cover cancellation/deadline
finalizers across expiry, quarantine/restart, authoritative revocation, exact
owner/fence proof and stale-owner writes. These original scenarios are corrected.

**Receipt-timing follow-up, also resolved:**
[batch/repository.py:374](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/repository.py:374)
previously compared `proof.confirmed_at` with `now` captured at line 361, before the external
authority call at line 369. A resource manager which confirms termination during
that call timestamps its receipt after the permitted upper bound. Reproduced
with the public API, a quarantined one-slot CPU lease, default real clock and an
authority taking 20 ms before returning a correctly bound timestamped receipt:
`cas_conflict: resource authority returned an invalid revocation receipt`, with
CPU capacity still held at 1. Fixed-time tests miss this ordering error. Capture
the receipt validation/completion time after the authority returns and add a
regression with an advancing clock.

Final re-review: current
[batch/repository.py:359](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/repository.py:359)
captures the default clock after the authority callback returns; explicit `now`
remains a deterministic injected completion time. The same real-clock, delayed
receipt reproduction now returns True and releases the CPU reservation. The
advancing-clock regression was inspected; the coordinator reports 46 passing
resource/cancellation/checkpoint tests after this change. The durable holds,
owner/fence checks and cleanup monitor remain intact. R2 is closed.

A briefly raised concern about standalone `release_resource_lease` after expiry
is withdrawn: this is an explicit owner cleanup acknowledgement, distinct from
automatic expiry recovery. The reproduction only demonstrated that acknowledged
release and did not show a caller releasing before cleanup or freeing a successor's
lease. It is not an additional actionable finding.

### R4. Resolved P1: the new query entry point issues answers for child definitions

Location: [query/workflow.py:127](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:127).
The entry checks at line 72 do not reject child runs/definitions.

Reproduced by creating and persisting a valid `AgentDefinition` with
`is_child=True`, `can_spawn_child=False`, `output_kind=evidence_proposal`, and the
default permissions with no authoritative writes. Constructing the existing
QueryEngine with that persisted definition and executing a temporal-localization
query returns:

```text
persisted child: True declared output: evidence_proposal
actual result: AnswerEnvelope answered_with_limitations confirmed occurrences: 1
```

The workflow unconditionally obtains a root-owned occurrence authority and answer
controller. Definition validation forbids an answer output type, but that
restriction is never checked at this new execution boundary. Phase 4A requires
children to return observations/evidence proposals and forbids child answer or
confirmed-fact authority.

Reject child execution at the public full-query entry before authority creation
or provider/model calls. Check the persisted grant and parent-run relationship,
not only a replaceable narrower execution definition. Test the actual
`run_query` path; existing definition-construction tests do not cover it.

Re-review: the entry now reloads the persisted definition, verifies its hash and
rejects either persisted or caller `is_child`, as well as a parent relationship
other than explicit root reexecution. These checks precede query freezing,
authority creation and both model/legacy callbacks. The new regressions cover
disguised persisted children, delegated runs, child reexecution and both feature
flag paths; root reexecution remains valid. A reviewer check additionally
confirmed that a narrower child execution definition under a persisted root
grant raises `definition_invalid` with zero facade calls. R4 is closed.
Current guard: [query/workflow.py:80](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:80).

### R5. Resolved P1: scheduler index publication bypasses rollout pause and pointer fencing

Location: [services/batch_service.py:124](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/services/batch_service.py:124);
its separate intent is written at line 117.
This late adapter was not in the final patch snapshot and was reviewed directly.

Reproduced through the actual IndexPublicationPort and VectorIndexRuntime with
in-memory metadata and the existing inspectable Milvus test double: publish
`base-old`, stage `base-new`, durably pause the scope and freeze `base-new`, then
let a previously queued batch publish:

```text
traffic paused: True target frozen: True
batch publication: True active: base-new
still paused: True
```

BatchService checks pause only when first freezing admission. A batch already
admitted retains its enabled flags, and IndexPublicationPort performs CAS without
checking pause, generation freeze or an unresolved pointer operation. Its
`batch_index_intent` is invisible to
`RolloutRepository.pointer_operation_unresolved`, which recognizes only
`publish_intent` and `rollback_intent`. Therefore scheduler publication can also
race an unresolved canary/rollback operation outside the scope-wide fence.

Phase 5 requires pause/freeze before restoration and locking uncertain pointer
operations. Use the same transactional scope-wide publication fence for all
pointer writers and enforce pause/freeze at publication, including batches
admitted before the pause. CAS against an expected revision alone does not
implement the rollout lock.
The coordinator owns the R5 fix; existing receipt resolution must remain
available without permitting a fresh dispatch through a paused scope.

Re-review: the coordinator added a transactional pause/unresolved-operation check
before new batch intent, and the shared fence now recognizes batch index intents.
The reviewer repeated the three blocker scenarios against current code:
explicit pause, pending canary intent and pending rollback intent each produce
CAS_CONFLICT with zero publisher calls and retain base-old. An injected lost
response holds the shared fence; resolving its authoritative receipt makes no
second CAS and preserves an explicit operator pause. The coordinator reports
43 passing combined bridge/canary/rollback tests. R5 is closed for these scenarios.
Current guard: [services/batch_service.py:115](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/services/batch_service.py:115);
shared fence: [rollout/repository.py:74](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/rollout/repository.py:74).

### R3. Resolved P2: resumed stages cannot retain validated checkpoint artifacts

Location: [batch/artifact_scope.py:37](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/artifact_scope.py:37),
called by the repository for both checkpoints and completion.

Reproduced by checkpointing a typed frame ArtifactRef in attempt 1, expiring the
lease, claiming attempt 2 and loading the checkpoint. `load_checkpoint` returns
the saved frame, but
`complete(..., StageResult(artifacts=restored.artifacts))` fails with
`revision_mismatch: artifact escaped attempt scope`. Only the new attempt prefix
is accepted. A resume retaining completed output must copy/recreate it or omit
it from the output manifest, contrary to checkpoint reuse and artifact
idempotency in Phase 4B task 4B.4.

Permit exact immutable references from a validated prior checkpoint while
retaining current-attempt confinement for new output. Continue rejecting arbitrary
other-attempt artifacts. Recovery coverage must include nonempty artifacts.
Re-review: checkpoint loading now validates artifact lineage in historical order;
only exact immutable references from that validated checkpoint may cross attempts.
New output must still use the current attempt namespace. Retry/restart and
confirmed-revocation recovery with nonempty artifacts pass, as do rejection tests
for mutated or unrecorded old-attempt references and a forged checkpoint artifact
with a valid checkpoint digest. R3 is closed.
Current lineage validation:
[batch/repository.py:505](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/batch/repository.py:505).

### R6. Resolved P2: already-canceled queries still invoke the model callback

Location: [query/workflow.py:164](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:164).

With a CancellationToken canceled before `run_query`, a recording model callback
is nevertheless invoked once at `anchor_localize`. Only the later ToolExecutor
check stops work: the reproduction records one model call, zero facade calls,
then an unresolved answer. A model call can incur cost or block after cancellation
even though this query has no authorization to start new work.

Guard every model call using the runtime's persisted cancellation/deadline state
and supplied token before invoking the callback. Test zero model calls for an
already-canceled or expired query. This finding concerns the demonstrated missing
pre-call guard, not speculative behavior of a remote model provider.

Re-review: each proposal reads the current persisted cancellation/status/deadline,
checks the frozen deadline and validates the supplied token's run identity before
`guard_new_work` and any callback. This also applies with no model configured.
The original already-canceled token reproduction now produces an unresolved
answer, zero model calls, zero facade calls and a persisted cancelled run. An
unrelated-run token is rejected with zero facade calls. The added tests cover
four cancellation/deadline sources before entry and before verification, including
terminal ledger accounting. The coordinator reports 79 passing combined guard,
workflow, security, query-service and shadow tests. R6 is closed.
Current pre-call guard: [query/workflow.py:166](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/workflow.py:166).

## Resolved during this review

### R1. P1: independent causal evidence and claim citations

Original final-snapshot locations: `query/causal/answer_renderer.py:56`
(anchor-only claim filter) and `:79` (anchor-only citations).

The original QueryEngine reproduction returned `unresolved` with persisted
`claim_evidence_missing` when the anchor cited `evidence:stop` and valid,
same-subject directional rows cited `evidence:before/target/after`. The successful
old fixture also accepted a before claim at `[0,10020)` but cited only the target
interval `[10020,10980)`. Phase 2 tasks 2.6-2.7 require independently gathered
causal evidence and claim-to-evidence citations; the worker's conservative-policy
note was not an equivalent implementation.

The coordinator assigned the fix to Carver. Current code separates anchor
verification refs from packet claim lineage, checks claim scope/direction/range,
and emits separate claim citations. I reran the same independent-source scenario
after this change:

```text
answer_status: answered_with_limitations
sufficiency reason: minimum_evidence_satisfied
claim evidence_ref: evidence:before
claim interval: [0,10000)
timeline_version: timeline-v1
```

R1 is resolved for the reported scenario. The new regression tests also cover
foreign source/timeline/scope and a claim ref absent from packet lineage; they
were inspected, not independently rerun as a broad suite. The reviewer made no
implementation changes.
The coordinator subsequently reported 178 passing tests for this fix, including
shadow integration. That reported result supplements the reviewer's direct
scenario recheck.
Current implementation: [answer_renderer.py:78](E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/src/xihevideo_causal_qa/query/causal/answer_renderer.py:78)
for sufficiency and line 156 for rendering.

## Separate verdicts

**Spec compliance: PASS for the reviewed implementation scope.** The decomposition matches the
execution plan: Milvus owns vectors, the existing QueryEngine hosts one workflow,
bounded work/leases/checkpoints exist, and rollout has durable audits and CAS.
All six identified requirement violations, including the R2 receipt-timing
follow-up, were corrected and rechecked. Production deployment evidence and
operator signoff remain the documented release gates.

**Code quality: PASS; no remaining blocking review findings.** The fixes retain
scope, authority, lineage and lease fencing checks and have regressions at the
actual entry points. The final private-slot optimization has been inspected and
checked against identity/persistence semantics. This verdict does not represent
a deployment authorization or a claim that the coordinator's final full-suite
rerun has already finished.

## Reviewed strengths and boundaries

- Milvus search constructs tenant/organization/video/source revision/timeline/
  channel/model/contract/generation/status and registered-key filters before ANN.
  Retrieved metadata is checked again. No concrete pre-ANN scope leak was found.
- Index publication validates scope, mappings, manifests and projection while
  holding a metadata CAS transaction. Historical publications remain available
  for pinned queries and rollback. No independent cross-scope CAS defect was
  found in IndexRepository or IndexReleasePort.
- Canary publication/rollback itself durably journals intent before external CAS,
  pauses after uncertainty and prevents competing operations. The corrected
  scheduler adapter now participates in that shared fence.
- AgentService persists effective query settings at creation and reconstructs
  the same settings after service recreation. Existing frozen queries keep their
  revision/generation/flag identity. No additional query-freezing defect was found.
- Required-stage publication, artifact namespace isolation, stale-owner write
  rejection, no-seed expansion suppression, provider-free replay and scoped
  shadow storage are implemented and backed by focused tests.
- The 18 occurrence cases and real ReAct shadow integration are present. The
  occurrence acceptance report accurately distinguishes its test projection from
  the production answer renderer.

Scheduler publication recovery has an explicit `reconcile_publications` hook.
A hard stop in `publishing` must pass through that supervisor hook before normal
`run_batch` completion; direct resume otherwise remains pending. The worker
report documents this integration boundary, so this review does not present it
as an additional undisclosed defect. Likewise, the documented absence of
production environment/signoff evidence is a release gate, not a code bug.

## Evidence and scope

This review used source/patch inspection and isolated in-memory behavior
reproductions with `.venv/Scripts/python.exe -B -`. No source or test files,
branch, HEAD, index or commits were changed by this reviewer. Only this requested
report was written with apply_patch. A focused run of resource leases, the two
live-cleanup scenarios and checkpoint recovery passed 35 tests in 3.73 seconds.
The subsequent real-clock revocation reproduction exposed the R2 follow-up and
was repeated successfully after its correction. Query entry/cancellation guards
were also rechecked with isolated existing-fixture scenarios. No full-suite,
Docker, Milvus environment or broad build checks were rerun.

Latest coordinator/worker evidence acknowledged, not independently claimed:
full suite 1437 passed/1 skipped; Batch 5 scoped 188 passed plus live Milvus 1
passed; Batch 7 scoped 70 passed; Batch 8 scoped 152 passed; late batch bridge
21 passed and publication/definition 34 passed. Published index -> actual
CausalFacadeExecutor -> QueryEngine Query+Seed, full ReAct in ShadowRunner with
provider-free replay and unchanged production, and all 18 shadow occurrence
cases were reported passing.

Final coordinator evidence after the receipt-timing correction and private-slot
identity cache is **1523 full-suite tests passed, zero skipped in 103.32 seconds**,
including real Milvus. The run includes all migration, ReAct, child/cancellation,
18-case occurrence, shadow, scheduler, bridge, rollout and release checks. The
180-task stress test completed in 8.78 seconds under its existing 15-second limit.
The focused resource/cancellation/checkpoint suite passed 46 tests; the broader
scheduler/publication/migration handoff passed 117 tests; and the R4/R6 combined
entry-guard run passed 79 tests.

This result is the final coordinator verification after all reviewed code edits.

## Final Verdict

Spec compliance: **PASS**. Code quality: **PASS** for the reviewed scope. The
production release decision remains separately **BLOCKED** until live PostgreSQL,
production object storage, deployment rollback drills and named architecture,
operations, data and security signoffs are supplied.

Requirements reviewed: execution plan; Phase 3D, Phase 2, Phase 4A, Phase 4B and
Phase 5 plans; applicable main-plan answer/evidence requirements; Batch 5/6/7
reports, Batch 8 review and occurrence-release review. Whole-branch production
changes, migrations, relevant regression tests, late batch adapter and current
worker refinements were included.

The requesting-code-review skill/template was applied directly because no
general-purpose reviewer subagent dispatcher is exposed in this session.
No new chat was created and no external messages were sent.

Final disposition: R1-R6 and F1 closed. Separate spec-compliance and code-quality
verdicts are PASS for current reviewed content. No code, test, branch, index or
commit changes were made by the reviewer; only this report was updated. This
assessment covers the stated cutoff, not later unreviewed changes.
