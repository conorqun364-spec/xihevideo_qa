# Compact timestamp provenance review - 2026-10-24

## Verdict

**Approved for the focused v2 codec/repository scope; both findings are closed.** Independent re-review verified ordered row-content integrity, immutable row identities, complete shared-content idempotence, serialization outside the writer transaction, and a locked snapshot recheck that rejects intervening writes. No new actionable regression was found in this bounded re-review.

**Spec compliance: pass for the reviewed codec and repository changes.** Linear provenance storage, exact PTS/history, v1 reads, scope binding, whole-group persistence, corruption rejection, and the serialization/transaction boundary are covered. This verdict does not approve the separate compactor, database activation, or a full-suite result.

**Offline compactor addendum verdict: approved for the reviewed implementation; the P1 validation blocker is closed.** Independent re-review found no new concrete issue and reproduced the 104-test passing result. The staged real candidate must still pass the planned patched-validator run before activation; this review did not execute it or certify the candidate's current contents.

## Closure and fix verification - 2026-10-24

The parent reported red-first execution of **7 failing regressions followed by 26 passing tests**. This reviewer independently ran the current focused codec and revision integration tests after the fixes, including the permanent concurrent-change test added by the parent: **27 passed in 1.38 s**.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/storage/test_compact_mapping_provenance.py tests/media/test_integration_revision_timeline.py -q --tb=short -p no:cacheprovider
~~~

### P1 closed: row content and immutable identity are bound

mapping_provenance.py:25-26 now hashes the scope, shared mapping metadata, and ordered row payloads, including boundary flags. Lines 58-59 reject duplicate primary keys, and lines 65-77 verify the group digest plus each row's immutable pts-row hash identity, ordinal, row_count, scope, and SQL/payload correspondence. encode_compact(scope, mapping, row_payloads) retains its signature.

The focused regressions now reject the original boundary-only edit, matching SQL/JSON PTS edit, same-count row substitution, and duplicate-input examples. A fresh service-level probe repeated the originally publishable false-to-true boundary edit: the repository raised MAPPING_INVALID, readiness was not publishable, and publish_if_ready returned published=false.

### P2 closed: validation precedes the writer lock with a race check

media_repository.py:554-576 reads and decodes the existing group and compares complete shared metadata plus row payloads before entering the write transaction. Lines 577-581 acquire the writer lock, reread the exact group, and raise CAS_CONFLICT if it differs from the validated snapshot. An unchanged existing group returns idempotently; an empty unchanged group is inserted atomically.

Independent instrumentation around both modules' canonical_json and sha256_digest calls recorded **zero calls inside the writer transaction** for a new commit and identical retry (7 calls on the initial three-row fixture, 19 on retry). The locked reread and equality comparison intentionally remain proportional to stored data; no constant-time lock duration or production latency claim is made.

A synthetic test used **two real SQLite connections to a disposable database** and committed a competing change after snapshot validation but before the first connection acquired its writer lock:

| Intervening change | Result | Other connection's commit |
| --- | --- | --- |
| Change an existing row's created_at | CAS_CONFLICT | Preserved |
| Delete the existing group | CAS_CONFLICT | Preserved; no group resurrection |
| Insert the previously absent group | CAS_CONFLICT | Preserved; no duplicate insert |

Each rejected attempt left the first connection out of transaction. Retrying after the competing first insertion then succeeded idempotently. The parent's permanent changed-group regression is also included in the 27-test passing run.

### Additional closure and retained limits

- The inherited shared-content idempotence gap is now closed: same-version timestamp/failure-reason changes are rejected. An independent v1 probe verified that an identical retry leaves legacy JSON untouched and that changed timestamps or failure_reasons raise MAPPING_INVALID.
- The decoder remains a generator that can yield a prefix before a later row fails validation. Repository consumers exhaust it before returning a mapping. The compactor must still validate/consume the full group before committing a conversion; that separate implementation was not inspected in this re-review.
- Existing v1 read-time semantic weaknesses identified in the original review are not claimed to be hardened by the v2 changes. Legacy read compatibility remains intentional.
- The strengthened v2 digest is incompatible with records produced by the earlier, pre-fix v2 prototype. No deployed pre-fix v2 compatibility was requested or certified. The separate compactor must use the current encoder when generating candidates.
- No source/test edits, live services, production database writes, schema migration, restart, or full-suite run were performed by this reviewer. Scoped diff checking passed.

Re-reviewed source hashes:

| File | SHA-256 |
| --- | --- |
| storage/mapping_provenance.py | 7747BAA26ADF502B231C287407A824FB35E677666CDE3C54F198D149F67FBCFD |
| storage/media_repository.py | BE83CA581E07F6C07DC675B02A9FD5211B994259E3F61F3606D3CACB5DD9569A |
| tests/storage/test_compact_mapping_provenance.py | 40919FD5C615A2CA7CB286A05277C46D80708C926F139C7A5F58551F9BEA6B90 |

## Offline compactor addendum - 2026-10-24

**Scope:** storage/compact_mappings.py, scripts/compact-mapping-metadata.py, their immediate codec/repository contracts, and tests/storage/test_mapping_compaction.py. No production database, active service, canonical lock, or running parent compaction session was accessed or changed by this reviewer.

### P1 closure after semantic-validation fix

**Current verdict: the reviewed compactor code blocker is closed.** _validate_semantics at compact_mappings.py:118-176 now validates required common fields, exact scalar/timestamp types, nonempty timestamp evidence, recognized ordering/status, and failure-reason shape. It validates the compact projection through MediaRepository before conversion is committed. For mappings marked valid, it reconstructs the frozen policy, verifies its persisted hashes, and invokes validate_mapping to check evidence-derived rows and the immutable mapping-version content digest. Both legacy conversion and existing-v2 validation call it (lines 274 and 283).

Mappings marked mapping_invalid retain their historical status and contents after structural/readability checks; they are not incorrectly required to pass the valid-mapping error/monotonicity rules. Unknown extension metadata remains preserved by the existing exact semantic comparison.

**Independent verification:** The current focused run passed **104 tests in 36.53 s**:

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/storage/test_mapping_compaction.py tests/storage/test_compact_mapping_provenance.py tests/media/test_integration_revision_timeline.py -q --tb=short -p no:cacheprovider
~~~

This includes 23 consistently malformed shared-header cases applied to both legacy and compact groups, including all seven original reproductions; each candidate is rejected with a failed report and unchanged source/group data. Additional regressions cover unreadable created_at, forged valid mapping-version identity, valid source/candidate preservation, nested extensions, and mapping_invalid history in both representations. No new actionable correctness or preservation issue was found in this bounded re-review.

The parent-provided data/validate-compact-candidate.py was inspected as text, not executed. It requires the prior validated/non-provenance-preserved report, invokes the patched convert_mappings and requires zero converted groups/rows, reads every revision's mappings through MediaRepository, reconciles group/row counts, checks integrity/foreign keys, and compares the candidate's byte hash before/after. It performs no activation. The earlier CLI used pre-fix code, so its success report alone is superseded by this required patched validation. Passing that real-candidate run is still an operational prerequisite; no result for it is claimed here.

Reviewed closure hashes:

| File | SHA-256 |
| --- | --- |
| storage/compact_mappings.py | 5B044D658C8D00BE4D8643C83F7F77FDFC71534BC1EB491065B87AA9566E40F1 |
| tests/storage/test_mapping_compaction.py | E463AFA976FEAB1DF7AC71F9B08CC026404909508D386EAD2AF588C813DF3DCE |
| data/validate-compact-candidate.py | 3A07FA70805EDDC8D8935C9AB067EB1BCD96380B2B202F026541542C19321E64 |

Only this report was edited during closure. No source/test changes, live mutation, real-candidate access, full-suite run, or activation was performed.

### Original compactor verdict (historical)

**Changes requested before candidate activation.** The source/candidate separation, linear Python memory behavior, preservation checks, group rollback, and candidate VACUUM are supported by the evidence below. The original malformed-header validation gap prevented treating status=validated as sufficient application-level validation. The following finding and evidence are retained as history and are superseded by the closure above.

### [P1, closed] Validate known shared metadata before certifying the candidate

**Locations:** src/xihevideo_causal_qa/storage/compact_mappings.py:158-165, 183-199, 327-329.

The legacy path verifies that mapping is a dictionary and that its exact JSON matches across all rows. It does not check required shared fields, their types, timestamp-pair shape, or their validity. _verify_compact compares the new codec's output back to that same unchecked dictionary; the codec's digest/identity checks establish consistency, not whether shared mapping fields are well formed. SQLite integrity, foreign keys, and the non-provenance inventory cannot detect these malformed JSON values.

**End-to-end reproduction:** For each case below, a separate disposable source database had the same edit applied to the shared mapping dictionary in every legacy row. compact_database backed it up, converted it, passed inventory/integrity/foreign-key checks, VACUUMed the candidate, and wrote status=validated:

| Consistent legacy-header defect | Compactor result | Subsequent repository read |
| --- | --- | --- |
| Missing source_origin_ms | validated | ContractError |
| Missing timestamps | validated | Accepted |
| Empty timestamps | validated | Accepted |
| requested_start_ms=false | validated | Accepted via integer coercion |
| Original timestamp pts=false | validated | Accepted |
| timestamp_order="bogus" | validated | Accepted |
| failure_reasons is a string | validated | Accepted |

Every probe preserved the source file's SHA-256. The first case is an immediate example of a candidate certified as validated that the application cannot read. The other cases demonstrate why merely invoking the current repository reader would not fully satisfy the requested malformed-type/evidence rejection.

The existing malformed-input tests modify only one row's common metadata, so cross-row equality rejects them; they do not exercise a consistently malformed whole group.

**Requested change:** Validate required known mapping fields and timestamp entries before generating or accepting v2 provenance. Reject missing/empty timestamp evidence and invalid exact numeric, boundary, status/order, and failure-reason types using the established mapping contracts; compare the required shared/row semantics without dropping unknown extension fields. Apply appropriate validation to existing v2 groups as well. Add whole-group malformed-header cases through compact_database, asserting a failed report, unchanged source, and no successfully certified candidate. Preserve the current exact semantic comparison and streaming legacy behavior.

This finding does not require changing the running read-only-source to disposable-candidate operation. Its successful completion alone does not clear activation; fix and revalidate, or apply an equivalent independent validator to the candidate first.

### Original verified compactor behavior and limits

| Area | Evidence and assessment |
| --- | --- |
| Source protection | The orchestration resolves distinct source/output/report paths, rejects existing outputs and reserved sidecar aliases, opens source with mode=ro and query_only, and uses SQLite backup to a newly created candidate (compact_mappings.py:263-310). Tested source bytes/hashes remained unchanged. No source VACUUM or activation occurs. |
| Operational boundary | The CLI does not acquire the application's canonical lock itself. The parent reports the service stopped and the lock held while copying a read-only backup into a disposable candidate. That external ownership is an explicit precondition, not something this review independently inspected. |
| Streaming legacy JSON | _group_rows retains scalar rows only; legacy provenance is read and parsed one row at a time, retaining one common header plus row payloads (lines 67-73,146-179). It does not retain all repeated full timestamp blobs. |
| Measured Python memory | Converting 80 timestamps used a 1,641,464-byte tracemalloc peak for 1,881,322 bytes of legacy JSON. At 160 timestamps, peak was 3,230,077 bytes for 7,391,166 bytes of legacy JSON. Compact JSON was 74,868 and 149,513 bytes. This supports linear Python memory behavior for the conversion loop; it is not a 9 GB process-RSS benchmark and excludes SQLite native allocations. |
| Remaining scaling work | All group keys and a group's scalar rows/payloads are retained. Each repeated v1 header must still be parsed and compared, so CPU/I/O scales with the large legacy representation. The converter holds a transaction for each group on the disposable candidate; it is not the online repository write path. |
| Full preservation for valid inputs | Legacy common headers are compared with exact sorted JSON, including numeric types, and every row payload is preserved and compared after encoding. Unknown nested mapping/row extensions pass the corrected fixture and an independent equivalent probe. SQL rows and identities are compared after UPDATE. |
| Schema, counts, other tables | _inventory hashes typed values for every table, excluding only mapping provenance_json, includes schema and SQLite identity pragmas, and compares before conversion, after conversion, and after VACUUM (lines 230-253,314-329). A synthetic trigger changing unrelated compaction_history caused candidate non-provenance content changed, a failed report, and unchanged source. |
| Partial failures | One owned transaction per mapping group; update failure and progress interruption roll back the current group. Previously committed groups remain valid. Candidate failure is reported and retained, never activated. The decoder is exhausted before each update/readback validation finishes. |
| Scope/type checks | Existing tests pass for cross-scope rows, mixed versions, duplicate JSON keys, nonfinite JSON, scalar SQL/payload mismatch, bad row boundary type, and v2 anchor/digest/count defects. Shared-header shape/type validation has the P1 gap above. |
| VACUUM | Only the candidate is vacuumed, then integrity, foreign keys, and full non-provenance inventory are rechecked. Successful test candidates have freelist_count=0 and preserve source semantics/table contents. |
| CLI/reporting | Explicit paths, numeric progress, sanitized error type, fsynced JSON report, nonzero failure exit, and refusal to overwrite existing candidates/reports are covered. There is no auto-swap or service restart. |
| Restartability | convert_mappings validates and skips existing v2 groups. The CLI deliberately refuses an existing candidate; restarting an interrupted candidate requires explicit ownership and calling the converter, or a fresh output path. |

### Original addendum verification and operational status

Initial focused run:

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/storage/test_mapping_compaction.py -q --tb=short -p no:cacheprovider
# 26 passed, 1 failed in 11.89 s
~~~

The failure was a fixture NameError: test_unknown_nested_provenance_is_preserved referenced index without enumerate. The worker corrected it during review. This reviewer then ran that exact corrected test: **1 passed in 0.41 s**. Thus all 27 reviewed compactor cases have passed across the focused run and corrected-case rerun; there was no redundant broad-suite rerun. The parent additionally reports the worker's **46 tests green**, which is recorded as external evidence rather than an independently inspected run.

Independent disposable probes covered the seven consistently malformed headers, exact preservation of nested extension values, tracemalloc scaling, and rejection of an unrelated-table mutation caused by a trigger. An initial probe encountered a temporary-file cleanup error because the probe left a SQLite connection open; it was corrected to close connections and rerun successfully. That was a probe issue, not a compactor finding.

The parent reports the real CLI is running as session 19332 from backup to disposable candidate, with the service stopped and canonical lock held, and **no activation**. This reviewer did not poll or interact with that session, and does not claim it completed or passed validation.

Reviewed production hashes, unchanged during this addendum:

| File | SHA-256 |
| --- | --- |
| storage/compact_mappings.py | A2018C56BB869B53BBB64F47D635E7DED55B8A98F2F5B808BF3359EAC4D0D806 |
| scripts/compact-mapping-metadata.py | B2C9733132E1A5FB0AE5570ADDFDD14CDE2DE91C36E1A9D14E35945F23587D66 |

Only this report was edited by the reviewer. The worker's test correction and all shared-tree changes were preserved.

## Original verdict (historical)

**Changes requested for the reviewed v2 codec/repository scope.** The representation removes quadratic JSON duplication, preserves unchanged row IDs and exact fractional timestamps, supports v1 reads, and commits new groups atomically without a schema migration. However, the v2 integrity check does not bind the actual row set or boundary flags, and idempotent retries still parse/hash the full mapping under the writer transaction.

**Spec compliance: partial.** Linear storage and the new-write preparation boundary pass. Deduplication/content-corruption rejection and the requirement to compute shared metadata outside the writer transaction are incomplete. Two actionable findings follow, with inherited weaknesses distinguished from new-format gaps. Source fixes belong to the parent; the separate compactor implementation was not reviewed.

## Original findings (closed)

### 1. [P1] Bind the complete row set and boundary flags to the v2 integrity check

**Locations:** src/xihevideo_causal_qa/storage/mapping_provenance.py:25-26, 63-70; downstream use at storage/media_repository.py:821 and 846-863.

The digest covers scope, the shared mapping header, and a count. It does not cover row payloads or unique row identities. The decoder only checks that each row payload agrees with the corresponding SQL columns and that is_boundary is a boolean. It never verifies those values against the anchor timestamps, immutable row ID, or the mapping version's content identity. Count agreement therefore does not establish that a group contains the original distinct rows.

**Confirmed reproductions using disposable SQLite fixtures, with no digest recomputation:**

- Replace one non-anchor row's SQL columns and provenance with another non-anchor row's values, retaining the target primary key. A five-row group still decodes successfully with local PTS [0, 3000, 3000, 9000, 12000], losing the original 6000 row. Foreign-key checking passes. Passing the same row object twice in a five-element group is also accepted. A simple deletion is correctly rejected, so the missing-row test does not cover this substitution.
- Change original_pts from 3000 to 3017 in both SQL and that row's JSON. The unchanged digest passes and the returned mapping disagrees with the anchor's original timestamp evidence. In a full-coverage fixture, the equivalent interior-row edit remains publishable and publish_if_ready succeeds.
- Flip only the final reference row's is_boundary from false to true in a mapping built from two observed timestamps without duration-proved terminal coverage. Before the edit, coverage is incomplete. After the edit, list_pts_mappings succeeds, coverage becomes complete, and publish_if_ready succeeds. The header, mapping_digest, row_count, SQL PTS values, and foreign keys remain unchanged.

Duplicate PTS are subsequently caught by the service's monotonicity check, but the codec/repository incorrectly accepts the group; the boundary and interior original_pts examples demonstrate that later publication checks do not cover every gap.

**Attribution:** The boundary weakness also reproduces with legacy v1 provenance. This is an incomplete integrity guarantee in the new v2 representation, not evidence that v2 newly introduced the old publication weakness. The new count/digest mechanism must not be treated as proof that compact groups preserve all original rows.

**Requested change:** Validate unique immutable row identities and bind the ordered row payloads, including is_boundary, into group integrity once, or validate every row against the anchor timestamp evidence and immutable identity. Preserve exact PTS and linear work; do not hash the full timestamp array separately per row. Add regressions for duplicate-reference substitution at unchanged count, duplicate primary-key input, boundary-only edits, and matching SQL/JSON PTS edits. These should raise MAPPING_INVALID before a mapping is returned or considered publishable.

### 2. [P2] Move existing-group decoding/hashing out of the writer transaction

**Locations:** src/xihevideo_causal_qa/storage/media_repository.py:535-566; the resulting full-header hash is at mapping_provenance.py:63.

New candidate serialization and row-ID hashing are correctly prepared before BEGIN IMMEDIATE (media_repository.py:515-534). On an idempotent retry, however, the existing-group branch calls _decode_stored_mapping while already holding the writer transaction. The decoder parses all provenance JSON, hashes the full anchor timestamp list, reconstructs every row, and the repository rebuilds both identity tuples before returning. Legacy existing groups still contain the repeated full timestamp list, making their decode particularly expensive under the lock.

A trace around header_digest for a 100-timestamp/101-row mapping recorded:

| Operation | Header hash calls | connection.in_transaction |
| --- | ---: | --- |
| First commit | 1 | false |
| Identical retry: candidate preparation | 1 | false |
| Identical retry: existing-group validation | 1 | true |

This leaves retry-time CPU work serializing SQLite writers, contrary to the plan's explicit outside-transaction requirement. No production latency claim is made from this deterministic observation.

**Requested change:** Decode and compare a stable existing-group snapshot before acquiring the writer lock, then verify under the lock that the snapshot/identity is still current before returning or inserting. Preserve race-safe same-version conflict detection and whole-group atomicity; do not simply remove the locked check. Add a regression asserting header serialization/hash happens outside the write transaction on both a new insert and an idempotent retry, plus a concurrent-change regression for the final recheck.

## Original behavior and integration cautions

### Same-version idempotence omits shared timestamp content (now closed)

media_repository.py:568-574 compares row identities, source origin, requested start, order, and status, but not the shared timestamps or failure_reasons. Direct repository commits with the same version and rows but changed timestamps, an empty timestamp list, or changed failure_reasons return success while retaining the old content.

This was reproduced against both HEAD and the current repository, so it is an inherited defect rather than a new v2 regression. The public RevisionService.commit_mapping validates the full incoming mapping first and rejects these malformed candidates; the gap is in the repository contract and direct callers. The new v2 header now hashes these fields, so the current idempotence check is also weaker than the new persisted identity. A follow-up should compare the full canonical shared content for both v1 and v2; tests should distinguish an identical retry from changed same-version timestamps/failure reasons. The existing regression at tests/storage/test_compact_mapping_provenance.py:102 covers only a source-origin change.

### decode_group can yield a valid prefix before rejecting a later row

mapping_provenance.py:64-70 validates and yields one row at a time. In a 51-row group with a bad digest only on the final row, 50 rows were yielded before ContractError. The repository consumes the complete generator before returning its StoredPtsMapping, so no repository partial-return defect was observed.

The compactor must consume/validate the whole group before committing conversions, or keep its entire group conversion in an exception-rolling-back transaction. This is an integration caution for the separate agent, not a claim that its unreviewed implementation commits partial groups.

## Original verified behavior

| Requirement | Result |
| --- | --- |
| Linear JSON storage | Pass. 50/100/200 input timestamps produced 51/101/201 stored rows and 47,250/94,003/187,537 UTF-8 JSON bytes, respectively. Exactly one anchor in each group. The parent's added 100-to-1000 timestamp scaling test also passes. |
| Shared metadata prepared once for new writes | Pass. One header hash before BEGIN IMMEDIATE; row payloads, provenance strings, and row IDs prepared before the transaction. Each insert still performs constant-size fraction formatting inside the transaction. |
| Complete-group persistence | Pass. Each first commit uses one BEGIN IMMEDIATE and one COMMIT. A temporary trigger failing a later insert rolled back the entire new group, preserved all previous-version rows, and left no transaction open. |
| Exact PTS and history | Pass for valid round trips. Fractional PTS values and original row IDs match the pre-existing identity algorithm. Existing integration coverage verifies immutable version/history behavior and exact fractional storage. |
| v1 compatibility | Pass for valid legacy records, without rewriting them. Legacy validation weaknesses are not silently classified as newly introduced regressions. |
| Scope binding | Pass. Altering each of tenant, organization, video, revision, checksum, timeline, and mapping version on a group member is rejected. Repository reads select by revision tenant/org/video identity. |
| Missing/mixed/malformed groups | Pass for missing/duplicate anchors, short groups with an intact anchor, mixed v1/v2, incorrect digest, SQL/JSON row mismatch, invalid JSON, null JSON, and boolean row_count. Same-count row substitution fails the intended integrity requirement as finding 1 describes. |
| Same-content retry | Pass. An identical mapping leaves stored rows unchanged. Full shared-content conflict detection is the inherited gap described above. |
| No schema migration | Pass in this diff. No migration files changed; v2 uses the existing provenance_json column. |
| Offline compactor and activation | Not reviewed. No compactor writes, database swap, VACUUM, service restart, or production database access was performed. |

## Original verification evidence

**95 focused tests passed** across three bounded invocations. No full suite, live model/service, or production database was used. Python bytecode and pytest cache writes were disabled:

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/storage/test_compact_mapping_provenance.py tests/media/test_integration_revision_timeline.py -q --tb=short -p no:cacheprovider
# 17 passed in 0.65 s (before two additional parent tests appeared)

.venv/Scripts/python.exe -B -m pytest tests/storage/test_media_migration.py tests/media/test_pts_mapping.py -q --tb=short -p no:cacheprovider
# 76 passed in 0.64 s

.venv/Scripts/python.exe -B -m pytest tests/storage/test_compact_mapping_provenance.py::test_missing_row_is_detected_even_when_anchor_survives tests/storage/test_compact_mapping_provenance.py::test_tenfold_more_timestamps_has_linear_storage_cost -q --tb=short -p no:cacheprovider
# 2 passed in 0.65 s
~~~

Additional Python-stdin probes used in-memory SQLite, temporary fixture files, the actual codec/repository/service, a late-insert failure trigger, and header-hash instrumentation. They reproduced the findings and verified size scaling, all seven scope fields, atomic rollback, historical row-ID compatibility, v1 boundary behavior, and existing-group hashing under the writer lock. No source or test files were added or edited for these probes. Scoped git diff --check passed; the migration diff was empty.

## Original scope and preservation

Read the requested plan, mapping_provenance.py, the HEAD-to-working-tree media_repository.py diff, and test_compact_mapping_provenance.py. Read immediate mapping contracts, migration constraints, and service publication validation to check the findings' actual consequences.

HEAD: 7b8548588767e49ac043d98820edce32b1c6f887. Production inputs retained these hashes through the review:

| File | SHA-256 |
| --- | --- |
| storage/mapping_provenance.py | D953F620E75045E89B879F2B1B173334DEFA9B2A2C853750FA07251EA3C34228 |
| storage/media_repository.py | E5FD48FCAC342E11889D753880D2ECD028815C5AC4AD3E391F91BF4464635B56 |

The parent appended two tests during review; both were read and run, with the final test-file hash 9FFF791C07902D5875FF747EF91B055BB199CA8EA5ED55FF7CDB0177FA0ABF3D. Those edits were preserved. This reviewer changed only this report and made no source changes, commits, production database changes, or restarts.
