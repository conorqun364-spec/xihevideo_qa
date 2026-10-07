# Phase 5 Acceptance Audit: Inherited Phase 3C

Date: 2026-10-07

Checkout: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`

Branch: `codex/batches5-8`

## Result and Scope

The offline events acceptance suite passes: **161 tests**. This includes 18 independent,
parameterized architecture-plan cases, 18 exact artifact replay checks, and the existing
observation, deduplication, repository, replay, bridge-prevention, and query-authority
adapter tests. Case 18 passes with three independent queue occurrences and real duplicate
lineage within each lifecycle.

This is an events-layer acceptance result, **not an unconditional Phase 5 production
release or live deployment claim**. The answer text in this matrix is a test-side protocol
projection from actual fresh, published occurrences. It is not the production QueryEngine
renderer. Final QueryEngine rendering and external database/provider integration remain
separate acceptance responsibilities. The inherited claim that all of main-plan section
9.1 had already been covered was unsupported.

Changes are confined to `src/xihevideo_causal_qa/events/**`,
`src/xihevideo_causal_qa/storage/occurrence_repository.py`, `tests/events/**`,
`tests/fixtures/events/**`, and this requested report. This audit performed no staging or
commits. During the final check, another worker had staged shared-worktree changes,
including the events files; that index state was preserved. Concurrent changes outside
these paths were left to their owners.

## Requirements Reviewed

- Main plan: `docs/superpowers/plans/2026-08-08-xihevideo-rag-causal-qa-final-architecture-plan.md`,
  section 9.1, with sections 7.9 through 7.13 for merge, verification, and answer semantics.
- Phase plan: `docs/superpowers/plans/phases/2026-09-05-xihevideo-rag-phase-3c-occurrence-implementation.md`,
  tasks 3C.5 through 3C.7 and the checked-off exit gate.
- Existing events implementation, storage publication/revision code, events tests, and the
  storage-to-query occurrence adapter.

The inherited matrix test exercised case 1 and an unknown-case-ID rejection only. Merely
listing IDs 1 through 18 in production code did not constitute 18-case acceptance.
The old runner generated `matrix-occurrence-revision-*` strings without publishing an
occurrence, hardcoded provisional/coarse metadata, and always reported empty coverage gaps.

## Findings and Repairs

| Finding | Evidence and repair |
| --- | --- |
| Optional-profile persistence crashed | `persist_aggregation(result)` read `ProvisionalCluster.version`; the field is `profile_version`. The regression reproduced `AttributeError`. Profile inference now uses the correct field and preserves retry idempotency. |
| Stale, invalid, or unresolved candidates could prove absence | With all three absence booleans true, the old code treated every candidate lacking a fresh confirmation as evidence of absence. All nine freshness/verification combinations are tested. Obsolete or unresolved candidates block absence; only fresh exclusions can support it. |
| Mixed fresh/obsolete results concealed limitations | Such results formerly returned plain `answered`. They now retain only eligible IDs and return `answered_with_limitations` with reasons. |
| Old fresh revision could answer after a stale successor | Eligibility now selects the latest supplied revision per logical occurrence before considering freshness. Reversed input order is tested. Conflicting payloads at one revision fail with `CAS_CONFLICT`. |
| Candidate outside declared coverage could answer | Eligibility checks the entire candidate interval against the union of coverage atoms and explicit gaps. Out-of-coverage candidates yield unresolved status and cannot enable absence. |
| Verification coverage was a label-only check at publication | A complete label over unrelated ranges or ranges with an implicit hole previously allowed publication. Publication now requires temporal coverage of the entire cluster span. Adjacent, unsorted coverage atoms without a hole still pass. |
| Confirmed label could carry an unresolved semantic conflict | Publication now rejects a non-null conflict summary instead of publishing the disputed action. Supporting and contradicting evidence remain in the fixture and verification inputs. |
| Long-action merge could ignore a declared missing middle shard | Aggregation and `can_join` accept optional typed coverage. A join spanning an uncovered interval remains unresolved, even when a long-duration profile permits the pairwise temporal gap. Technical gaps do not create excluded/event-absent observations. |
| Rejected join decisions were not reachable from cluster decisions | Cluster decisions now retain all evaluated join IDs and candidate cluster IDs, including rejected alternatives. Pairwise hard gates and medoid references remain inspectable and replayable. |
| Matrix invented publication evidence | The runner accepts actual published occurrences and declared coverage through optional keyword arguments. Without publication inputs it returns no occurrence revision IDs. It preserves real replay/canonical links, per-occurrence status/precision cardinality, and actual gaps. Matrix schema is `1.1.0`. |
| Empty technical result could not be represented | Empty typed aggregation inputs now produce an empty aggregation and persist its profile metadata. Case 15 exercises this path with unavailable-provider coverage and an unresolved answer. |

## Fixture and Replay Design

`tests/fixtures/events/occurrence_matrix_v1.json` is the versioned input and expectation
fixture (`schema_version=1.0.0`, `fixture_version=section-9.1-v1`). It stores full raw
observations, local and global ranges, actual PTS and requested bounds, source revisions,
model/evidence provenance, merge-profile selections, verifier/boundary outputs, exact
expected members and global spans, duplicate groups, rejection reasons, and expected
answer projections. Expected membership and times are explicit JSON values rather than
derived from the implementation output.

`tests/fixtures/events/occurrence_matrix_v1/case_01.json` through `case_18.json` store actual
replay artifacts: observations, complete profile values/checksums, deduplication decisions,
aggregation and pairwise decisions, publication failures, SQL occurrence revision payloads,
persisted decisions, matrix results, and rendered protocol answers. Runtime `created_at`
values are removed from replay comparisons; fixed original observation timestamps remain
in the input fixture. Revision IDs, members, evidence, mapping and decision digests, profile
identity, and answer content are compared exactly. Tests never regenerate these snapshots.

The runner uses migrated in-memory SQLite through the actual `OccurrenceRepository`.
It appends and reads back observations, persists duplicate relations and aggregation,
publishes typed verifier/refiner results, checks publication retries, reads authoritative
membership rows and fresh revisions, and links canonical events. Every case is rerun with
reversed input order, with identical matrix digests and normalized artifacts required.

The four-shard and 90-minute fixtures use explicit acceptance profiles with sufficient
pairwise temporal tolerance and duration limits. The latter has a 120-minute duration
limit. These are versioned fixture profiles, not changes to production defaults or
claims of production calibration. Complete-link still checks every pair, and separate
tests enforce the duration cap and reject merging across a missing middle shard.

## Eighteen-Case Coverage

All times below are original-video global half-open ranges in milliseconds. Identifiers
use the `c<ID>-` prefix in the JSON fixture.

| ID | Case | Exact expected result and principal assertion |
| --- | --- | --- |
| 1 | Two shards | `[207000,214000)`, members A/B, one confirmed occurrence; shard cut is not an event boundary. |
| 2 | Four shards | `[120000,240000)`, members A/B/C/D with onset/ongoing/ongoing/offset; every complete-link pair passes. |
| 3 | Repeated stop | A `[207000,214000)` and B `[521000,528000)` remain separate. |
| 4 | Different subjects | A/person-1 `[360000,368000)` and B/person-2 `[362000,369000)`; explicit-subject rejection is retained. |
| 5 | Duplicate windows | A/B retained in one `[310000,314200)` occurrence and one root-evidence duplicate group. |
| 6 | Boundary collision | A/B coarse `[209000,211000)` is verified then refined to `[209800,210240)` across the cut. |
| 7 | Ninety-minute action | A through I form one `[0,5400000)` occurrence; nine 10-minute observations, explicit 120-minute profile cap. |
| 8 | Hard cut | A `[400000,404000)` and B `[404000,408000)` remain separate unresolved clusters; both publication attempts are rejected. |
| 9 | Replay | A `[602000,608000)` and replay B `[1100000,1106000)` remain two media occurrences; both receive canonical-linked revision 2; actual event time remains unknown. |
| 10 | Stream-copy offset | A `[183520,186520)`; actual first PTS 179520 plus local `[4000,7000)`. Wrong requested-start mapping `[184000,187000)` is rejected. |
| 11 | Refinement failure | Confirmed A `[750000,758000)` retains coarse precision and approximate wording when the refiner is unavailable. |
| 12 | Association failure | A `[207000,210000)` and B `[210000,214000)` remain unresolved; no forced cross-subject publication or absence. |
| 13 | Source/timeline mismatch | Only current A `[207000,214000)` publishes. Stale B is excluded with `cross_timeline_mapping_rejected`; partial coverage is disclosed. Existing repository regressions separately verify append-only stale successors and exclusion from fresh listing. |
| 14 | Model conflict | Two `[207000,214000)` clusters with emergency-stop/normal-parking labels retain supporting and contradicting evidence; both unresolved verification results reject publication, regardless of confidence. |
| 15 | Technical failure | No observation, cluster, or published occurrence; unavailable provider and `[0,60000)` gap produce unresolved status. Supplementary tests cover every incomplete coverage status paired with every provider status. |
| 16 | Global-only answer | A `[183520,186520)` renders `03:03.520-03:06.520`; no local `[4s,7s)` or shard-range leakage. |
| 17 | One continuous fall | Eight members A through H remain traceable; four duplicate groups, one coarse `[900000,903000)` cluster, one refined `[900080,902960)` occurrence. |
| 18 | Three queues | `[60000,80500)`, `[300000,320500)`, `[900000,920500)`, each with four members: onset, its duplicate, terminal, its duplicate. Six duplicate groups total; three occurrences in stable temporal order. |

Case 18's initial fixture incorrectly expected deduplication between an onset and a
terminal observation. Those observations describe different lifecycle states and must
remain distinct. The correction adds real same-state duplicates for both states in each
queue. Deduplication behavior was not weakened, and the expected three global occurrence
ranges remain unchanged.

## Verification Evidence

- Baseline targeted inherited tests: **15 passed**, despite the two reported bugs being
  untested and only one matrix row being exercised.
- First added regression run: **12 failed, 35 passed**. Failures reproduced the optional
  profile crash, invalid absence/limitation behavior, and temporal publication coverage bugs.
- After those fixes: **47 passed** in the targeted absence/repository files.
- Additional safety run: **5 failed, 61 passed** for stale successor selection, out-of-range
  eligibility, unresolved publication conflicts, coverage-aware joins, and rejected-join lineage.
- After the safety fixes and case 18 correction: **143 passed** in `tests/events`.
- Final events suite with all 18 saved replay artifacts:
  `pytest -q tests/events --tb=short` -> **161 passed in 6.41s**.
- `git diff --check -- src/xihevideo_causal_qa/events src/xihevideo_causal_qa/storage/occurrence_repository.py tests/events tests/fixtures/events`
  passed. Git emitted only the checkout's normal LF-to-CRLF notices.

## Integration Boundaries and Remaining Release Evidence

1. Existing positional signatures remain callable. `aggregate_occurrences` and `can_join`
   gain optional `coverage=`; the matrix runner gains optional `coverage=` and `occurrences=`.
   Query consumers should pass actual declared coverage to benefit from join-gap rejection.
   Legacy calls without coverage still provide provisional clustering only; publication
   separately requires complete verifier coverage of the occurrence span.
2. `derive_coverage_aware_status` remains an eligibility helper, not an authority-issued
   absence proof. Its bounded-scope and verifier booleans must come from trusted orchestration.
   The helper cannot discover omitted revisions or verify an external query's search scope.
   Callers must use current repository revisions and the frozen query scope. Query contracts
   and their proof/authority rules were not changed.
3. The matrix uses frozen typed provider/verifier/refiner outputs. It validates their handling,
   not model accuracy, real media extraction, production profile calibration, or external
   provider availability.
4. The answer projection in `tests/events/matrix_support.py` verifies the section 7.13
   protocol using actual published global times, subjects, coarse/refined precision, replay
   flags, and eligibility. Disclosure prose is a fixture input. Actual QueryEngine answer
   rendering, causal edge restrictions, and the complete section 9.1 user-facing release gate
   require the other worker's integration tests.
5. No live service, production database, deployment, rollout, or external notification was
   performed. The full shared-worktree suite was not rerun here; the reported verification
   is the requested events suite, including its existing query adapter tests.

## Changed Paths

- `src/xihevideo_causal_qa/events/coverage.py` (new temporal coverage helper)
- `src/xihevideo_causal_qa/events/canonical_event.py`
- `src/xihevideo_causal_qa/events/occurrence_aggregator.py`
- `src/xihevideo_causal_qa/events/occurrence_matrix.py`
- `src/xihevideo_causal_qa/storage/occurrence_repository.py`
- `tests/events/matrix_support.py` (new fixture/publication/replay runner)
- `tests/events/test_event_occurrence_matrix.py`
- `tests/events/test_event_absence_semantics.py`
- `tests/events/test_occurrence_repository_regressions.py`
- `tests/fixtures/events/occurrence_matrix_v1.json`
- `tests/fixtures/events/occurrence_matrix_v1/case_01.json` through `case_18.json`
- `.superpowers/sdd/occurrence-release-review.md`

## Phase 5 Shadow Occurrence Integration Sidecar

Follow-up date: 2026-10-07. This addition links the real 18-case events pipeline to
`ShadowRunner.run_shadow_query` and its disposable `ShadowWorkspace`. It changes only
`tests/integration/test_shadow_occurrence_matrix.py`, `tests/events/matrix_support.py`,
and this report appendix. It does not change the rollout implementation, QueryEngine,
the versioned fixture, or the expected replay artifacts.

The matrix helper now accepts an optional migrated SQLite `connection=`. With an external
connection it constructs the actual `OccurrenceRepository` against that connection and
leaves connection cleanup to the caller. Existing calls still create and close their own
repository. ShadowRunner therefore owns migration and disposal in the new integration test.

Each of the 18 independently parameterized cases:

- Executes the existing deduplication, aggregation, verification/refinement handling,
  occurrence publication, canonical linking, and protocol projection inside the supplied
  shadow connection. The callback returns actual execution artifacts rather than static
  stage metadata.
- Compares all normalized artifacts with its existing versioned JSON replay artifact and
  its answer with the existing fixture expectation. No parallel set of case expectations
  or snapshots was introduced.
- Reads occurrence revision payloads and authoritative membership rows directly from the
  shadow connection after the helper returns, and checks observation IDs, the persisted
  merge profile, and SQLite foreign keys. These reads detect a helper that silently creates
  a separate database or prematurely closes the borrowed connection. The empty technical
  case still executes aggregation/profile persistence and retains its unresolved result.
- Seeds a separate production-side test database with a real confirmed occurrence and its
  members, then compares every row and column in all 11 occurrence/evidence tables before
  and after the shadow run and replay. Rollout checkpoints and audit rows are the intended
  separate metadata writes; occurrence rows remain unchanged.
- Requires exactly two new object keys: `<shadow namespace>/matrix.json` and
  `<shadow namespace>/trace.json`. The namespace must begin with `shadow/`; the existing
  production artifact must retain its bytes. Both shadow artifacts contain the real case
  results, and the trace payload digest is checked.
- Confirms ShadowRunner closed its disposable database while leaving the production-side
  connection available.
- Reconstructs ShadowRunner from the persisted rollout repository and object store, then
  checks direct replay and idempotent `run_shadow_query` against the saved trace. Execution,
  fixture verification/refinement, SQLite connection creation, migrations, object writes,
  and object deletes are replaced with failing guards during replay. The callback count
  remains one, SQLite `total_changes` does not increase, and all artifact keys and bytes
  remain identical.

Verification:

- Red: `pytest -q tests/integration/test_shadow_occurrence_matrix.py --tb=short` produced
  **18 failures** before the helper supported borrowing the workspace connection; each
  attempted shadow run recorded the unsupported-argument `TypeError` as unresolved.
- Green: `pytest -q tests/integration/test_shadow_occurrence_matrix.py tests/events --tb=short`
  produced **179 passed in 9.15s**, comprising all 18 shadow cases and all 161 events tests.

This closes the offline occurrence-matrix-to-shadow linkage gap. The inputs remain frozen
provider/verifier fixtures and the answer remains the events protocol projection. The
coordinator's separate real QueryEngine shadow integration is still responsible for that
path. The production-side database in this test is a seeded local SQLite fixture; no live
production database or deployment was accessed, and no staging or commit was performed
by this sidecar task.
