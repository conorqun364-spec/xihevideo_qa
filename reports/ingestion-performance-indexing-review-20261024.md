# Vector batching focused review - 2026-10-24

## Verdict

**Quality: approved for the focused indexing scope; both P2 findings are closed.** The fixes and red-first regressions are implemented and the focused green run passes. No outstanding implementation change is requested by this review. The full-suite result remains pending; this is not a claim that the full suite has passed.

**Spec compliance: pass for the reviewed indexing requirements.** Embedding timing now has explicit ownership, including the contract-discovery request; initialized local lookups are read-only while retaining immutable schema validation and lazy missing-schema initialization. True batching, normalization/cardinality validation, local resume, scope isolation, rejection atomicity, and immutable publication remain covered. The plan now explicitly requires preserving the existing final reconciliation gates (plan line 24 and the review ledger at line 42); all three gates remain unchanged.

## Closure and fix verification - 2026-10-24

The original findings and their reproductions are retained below as review history. They describe the pre-fix code, not the current implementation. Original line references and hashes are historical unless stated otherwise.

| Finding | Closure | Verification |
| --- | --- | --- |
| P2-1: duplicate embedding telemetry | Closed. app/indexing.py:17 introduces the shared _embed_with_timing helper. GuardedModels explicitly owns embedding timing (app/query_providers.py:60); unwrapped models are timed by the helper. TextEmbeddingProvider and discover_text_contract both use that helper, with no additional model requests. | Controlled-clock tests cover guarded/raw single and batch calls, success, transient retries, and retry exhaustion. A physical 250 ms request records count=1 and 250 ms. For 65 evidence items, raw and guarded runtime composition records exactly four requests: one contract probe plus 32/32/1 evidence batches. Raw probe success and failure are timed, and a guarded model created before telemetry activation still records once. |
| P2-2: per-vector schema-write transactions | Closed. retrieval/sqlite_store.py:196 validates the persisted collection signature and partition generation using SELECTs. Only a missing collection/partition invokes lazy ensure; initialized lookups do not begin a write transaction. Immutable validation runs on every lookup rather than relying on a readiness cache. | Actual SQLite traces show 65-item staging drops from 133 to 4 BEGIN/COMMIT pairs and from 266 to 8 schema DML attempts: one lazy initialization plus three atomic vector batches. Fully persisted resume performs zero encodes, zero vector upserts, zero write transactions, and zero schema DML. Query-only connections work, missing collection/partition initializes once, and signature/generation/contract/database mismatches still fail closed. |

**Red-first evidence:** Before production fixes, the focused test file reported **18 failed, 45 passed in 7.58 s**, reproducing double counting, the missing raw probe timing, and excess/read-only-incompatible SQL writes. After the fixes, the same command reported **63 passed in 6.12 s**:

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/indexing/test_batched_indexing.py -q --tb=short -p no:cacheprovider
~~~

The passing run includes the existing three-reconciliation assertion, invalid output/readback rejection, partial resume, immutable-conflict rollback, legacy providers, and cancellation checks. Scoped diff checking passed. The fixes changed only app/indexing.py, app/query_providers.py, retrieval/sqlite_store.py, and tests/indexing/test_batched_indexing.py. retrieval/indexer.py, retrieval/encoders.py, and retrieval/composition.py were unchanged, verified by hashes at handoff. Prior shared-tree changes were preserved.

### Parent-reported integration status

- The parent reported **955 targeted tests completed cleanly** before the final source-stable handoff. This is parent-reported context, not an independent rerun or a substitute for validation of the final patch.
- After the fixes landed, the parent reported a **6-second live smoke passed in 9.18 seconds**, with **exactly two embedding calls: one contract probe and one evidence batch**. This confirms the reported request count for that smoke; it is not a comparative performance benchmark. This reviewer did not run or independently inspect the live smoke.
- The latest parent report says the **full suite is 35% complete with no failures so far**. The run is still in progress; its final outcome is pending and is not recorded as passing.

This closure update changes documentation only. No additional implementation, live requests, database operations, or test runs were performed for the report update.

## Original review verdict (historical)

**Quality: changes requested.** Two confirmed P2 issues remain: nested query wrappers double-count embedding telemetry, and the new exact-key lookup path increases SQLite write-transaction overhead despite reducing vector upsert calls. No new scope escape, invalid-vector publication, immutable-publication bypass, or local resume/re-encoding defect was found in the reviewed paths.

**Spec compliance: substantially implemented, but not a complete pass.** True batching, bounded chunks, legacy encoder fallback, normalization/cardinality checks, local persisted-vector reuse, atomic local vector writes, exact-key validation, cancellation handoff, and CAS/history preservation are verified. Finding 1 violates the metrics contract. The literal "one final reconciliation" requirement is also not implemented: successful build/publication still performs three full reconciliations. That point is disclosed in the implementation report and preserves existing safety gates; it is a plan discrepancy, not a new correctness regression.

## Original findings (closed)

### 1. [P2] Query embeddings are counted and timed twice

**Changed location:** src/xihevideo_causal_qa/app/indexing.py:39-46, especially the new model.embedding measurement at line 45.

**Trigger:** The normal query path constructs GuardedModels at app/query_service.py:247 and passes it to build_index_runtime at lines 309-310. GuardedModels._call already measures the same model.embedding stage around embed at app/query_providers.py:64-81. TextEmbeddingProvider.encode now delegates to encode_many, so both singleton query calls and batch calls enter both timers. QueryTelemetry adds each nested measurement independently (app/telemetry.py:139-155).

**Reproduction:** A controlled clock with the actual TextEmbeddingProvider, GuardedModels, and QueryTelemetry produced this result in all four combinations of encode/encode_many and success/timeout:

~~~text
Actual model calls: 1
Actual simulated model time: 250 ms
Reported model.embedding: count=2, total_ms=500.0
~~~

This is a metrics correctness regression on existing query execution, even though vectors remain correct. It contradicts the once-per-attempt implication in reports/ingestion-performance-indexing-20261024.md:12. The new timing tests use an unwrapped SimpleNamespace model (tests/indexing/test_batched_indexing.py:224-273), so they cannot detect the production composition.

**Requested change:** Establish one owner for timing each physical embedding attempt, while retaining measurement for ingestion's unwrapped models. Add a composition regression passing GuardedModels into TextEmbeddingProvider and assert one count and 250 ms for one successful or failed 250 ms call; include retry counts. Preserve timing coverage for both query and ingestion callers.

### 2. [P2] Exact-key reads introduce two schema-write transactions per vector

**Changed locations:** src/xihevideo_causal_qa/retrieval/indexer.py:94-97 and 125-126.

**Trigger:** The indexer calls lookup_vector before encoding and again after the write for every item. The existing helper is not a read-only point lookup: retrieval/sqlite_store.py:196-199 calls ensure_collection, which opens a connection transaction and executes collection/partition INSERT OR IGNORE statements (sqlite_store.py:117-131). Thus a 32-item chunk performs 64 schema-write transactions in addition to its single vector-write transaction. Fully persisted chunks still perform these schema writes when there is no embedding or vector upsert to do.

**Reproduction:** SQLite set_trace_callback compared the HEAD indexer and working-tree indexer against the same current SQLite store and separate disposable 65-item fixtures. HEAD code was loaded into memory using git show; no source was changed. Counts cover staging only:

| Operation | HEAD indexer | Working-tree indexer |
| --- | ---: | ---: |
| Encoder requests | 65 singleton | 3 batches: 32/32/1 |
| Vector upsert calls | 65 | 3 |
| Full generation scans | 65 | 0 |
| Exact-key lookups | 0 | 130 |
| Vector DB BEGIN/COMMIT pairs | 65 | 133 |
| Collection/partition INSERT OR IGNORE attempts | 130 | 266 |
| Vector DB SELECT statements | 455 | 594 |

A retry with all 65 vectors already persisted made **zero encodes and zero vector upserts, but still 130 BEGIN/COMMIT pairs and 260 schema insert attempts**. The application-level write counter therefore understates transaction and writer-lock work. This is a measured transaction-count regression and avoidable serialization cost, not a claim that total wall-clock ingestion is slower. Model batching and removal of quadratic scans still provide real benefits. Durable writes/fsyncs were not inferred from transaction counts.

**Requested change:** Ensure the collection/partition once per stage or chunk and use a pure exact-key SELECT for subsequent reuse/readback, or introduce scoped multi-key lookup with the same lineage/checksum validation. Preserve atomic vector upserts and publication validation. Extend performance regression tests to count actual vector-database transactions/schema DML, not only CountingStore.upsert_vectors and query_rows calls (tests/indexing/test_batched_indexing.py:48-66,100-127).

## Original spec assessment (historical)

| Requirement | Assessment and evidence |
| --- | --- |
| True provider batching | Pass. Registry calls optional provider encode_many once (retrieval/encoders.py:118-136); TextEmbeddingProvider sends the list to models.embed (app/indexing.py:35-49). A probe composing the real text provider and ingestion cancellation adapter recorded 32/32/1 model calls and vector writes for 65 inputs, using a fake endpoint implementation. |
| Deterministic bounded chunks | Pass. IndexGeneration sorts/deduplicates evidence IDs; indexer.py:75-89 preserves order, with defaults of 32 inputs and 128 KiB of source bytes. Oversized artifacts remain intact singletons as documented. Tests cover item/byte limits and no truncation (test_batched_indexing.py:100-112,284-301). This is a source-byte budget, not a token limit. |
| Normalization/cardinality | Pass. Registry validates exact output count and all vectors before return; indexer independently checks count and persisted normalization before writing (encoders.py:128-136; indexer.py:107-123). Fresh probes reject short/long batches, wrong dimensions, NaN, infinity, zero L2 norm, booleans, nonnumeric values, and norm overflow without validation retries. L2 output is converted to float32. |
| Legacy providers/retries | Pass. Providers with only encode retain individual retries/normalization (encoders.py:125-127); the indexer also preserves encode-only adapter fallback (indexer.py:109-111). Tests verify retry order/exhaustion, role/seed checks, and remote legacy compatibility. |
| Exact-key readback/scope | Correctness pass; performance issue 2. SQLite selects by collection, partition, and primary key (sqlite_store.py:198-199). Full metadata and checksum comparisons precede binding (indexer.py:102-105,135-140). Injected foreign tenant, wrong key, and missing final row each failed with zero mappings and no active revision. |
| Resume without re-encoding | Pass for local vectors. Only missing indexes are encoded/written (indexer.py:96-123). Existing tests cover fully and partly persisted chunks. An extra probe interrupted binding after two of four entries, reopened the vector store, and completed publication with no further encode or vector upsert; all four mappings were restored. |
| Atomic vector rejection | Pass for the local backend and current chunk. All encoded outputs validate before upsert; SQLite rolls back earlier inserts on a late immutable conflict (sqlite_store.py:174-193; test_batched_indexing.py:367-387). Invalid batch/readback tests leave no mappings for that chunk. |
| Immutable publication/CAS | Pass within this review. Scope/digest/modality/generation checks remain enforced. Ready generations are not rewritten. Publication holds the metadata CAS transaction and revalidates the projection (storage/index_repository.py:242-261). Tests cover foreign scope, stale/corrupt data, competing publishers, historical restore, and failed replacements preserving the old pointer. |
| Cancellation handoff | Pass in the current tree. app/ingestion.py:185-194 delegates encode_many with before/after cancellation checks and existing provider-error translation. Focused integration verifies a contract probe then one four-item request, cancellation, no vector writes/publication (tests/app/test_caption_concurrency.py:355-378). |
| Metrics contract | Fail: finding 1. Raw-model timing/thread-context/retry/optional-telemetry tests pass, but nested production query wrappers duplicate measurements. |
| One final reconciliation | Partial/deviation. Local staging has zero full scans; successful build/publication has three (test_batched_indexing.py:123-126). Details below. |
| Sampling/original PTS | No changed behavior in reviewed batching code. Row metadata copies original timestamps without resampling (indexer.py:30-35). Full sampling/CurveStream functionality is outside this focused review. |

### Rejection and publication boundaries

Atomicity is per vector chunk and at active publication, not a rollback of all staging. A 35-item probe with an invalid second chunk retained the first 32 staging mappings, returned failed, exposed zero ready records for the new generation, rejected publication, and retained base-1 as active. Metadata bindings are individual transactions; a later bind failure may retain earlier mappings, but the failed generation stays unqueryable and verified resume repairs it. These behaviors preserve resumability and are not defects.

No-re-encode is local-store-specific, as the plan states. Legacy stores without lookup_vector scan once per chunk and may re-encode failed, non-ready generations. Milvus was exercised only through its SDK double; no new claim of remote storage atomicity or remote reuse is made.

### Original reconciliation deviation (resolved)

Closure: the plan now states that existing final reconciliation gates are preserved. The following text records the original wording and concern; it no longer represents an outstanding discrepancy.

Plan line 24 says "one final reconciliation." Current runtime performs completion reconciliation (retrieval/composition.py:34), manifest validation reconciliation (composition.py:40,77-80), and publication reconciliation through _authority_inputs (composition.py:82-100). The implementation report discloses three scans at line 10, and the new test requires three.

This preserves pre-existing integrity/CAS checks and is not a new regression. Reconcile plan/report wording with the intended invariant, or separately prove how a validated completion result can be reused before publication. Do not remove CAS-time revalidation merely to meet a scan count. These passes still reread and hash every source artifact.

## Original review verification

All checks used in-memory metadata fixtures, disposable temporary SQLite databases, controlled clocks, and mock model/Milvus transports. No live service, real model request, real application database, or full suite was used. Python bytecode writes and pytest's cache provider were disabled.

1. Focused batch/legacy/runtime/failure/CAS/manifest tests: **106 passed in 7.48 s**.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests/indexing/test_batched_indexing.py tests/indexing/test_vector_runtime.py tests/indexing/test_index_failures.py tests/indexing/test_generation_cas.py tests/indexing/test_revision_cas_batch.py tests/indexing/test_manifest_authority.py tests/app/test_indexing.py -q --tb=short -p no:cacheprovider
~~~

2. Targeted SQLite scope/atomicity and actual cancellation handoff: **12 passed in 4.39 s**.

~~~powershell
.venv/Scripts/python.exe -B -m pytest tests/indexing/test_sqlite_store.py::test_search_excludes_foreign_scope_even_when_keys_are_known tests/indexing/test_sqlite_store.py::test_invalid_batch_is_atomic_and_schema_drift_fails tests/app/test_caption_concurrency.py::test_cancellable_encoder_many_checks_before_and_after_batch tests/app/test_caption_concurrency.py::test_cancellable_encoder_many_preserves_provider_retry_semantics tests/app/test_caption_concurrency.py::test_cancel_after_embedding_batch_prevents_vectors_and_further_requests -q --tb=short -p no:cacheprovider
~~~

3. Additional Python-stdin probes verified actual text-provider/cancellation composition, store reopen after partial metadata binding, wrong-key/foreign-scope/missing-row rejection, later-chunk failure, malformed vectors, nested telemetry, and baseline/current/resume SQL statement counts. All assertions passed, including assertions reproducing both findings. No probe file was added.

4. Scoped git diff --check passed:

~~~powershell
git diff --check HEAD -- src/xihevideo_causal_qa/retrieval/encoders.py src/xihevideo_causal_qa/retrieval/indexer.py src/xihevideo_causal_qa/app/indexing.py
~~~

The implementation report's prior 230-test/ingestion runs and TDD history are author-reported context, not independently rerun or certified here. No production wall-clock speedup was measured.

## Original review scope and preservation

Primary inputs: implementation report, plan, HEAD-to-working-tree diff for the three requested production files, and new tests/indexing/test_batched_indexing.py. Immediate store/repository/publication/model/telemetry/cancellation contracts were read only to verify the requested invariants and actual composition. Backend-selection changes in app/indexing.py were treated as prior dirty-tree context, not attributed to this batching task.

HEAD: 7b8548588767e49ac043d98820edce32b1c6f887. Scoped production files, batching tests, and implementation report retained their initial SHA-256 hashes through verification:

| Input | SHA-256 |
| --- | --- |
| retrieval/encoders.py | A990EEE1AEC63153FCBA141FB0E8B1C18681021586EC60A372DE5D2E331D3513 |
| retrieval/indexer.py | 9EE306078ED2776A44B847DEDEB79D5BBE0450F996606B170E638B1DBB8A20D4 |
| app/indexing.py | B57ECA4EE2C659C30CD973837540D36C6CFA2A2C42D977DE024D4FAB8555EB20 |
| tests/indexing/test_batched_indexing.py | 8F8BB43E37D2A137095D023AD2EE318E514F9EE63FC8769C6E7407440CF47817 |
| Implementation report | A23A675A35F07A2E5EFF6C764350D6F909B609F898434383A675C1BF55A24B80 |

Concurrent external changes to the plan and ingestion integration were observed and reread. The indexing requirement at plan line 24 remained unchanged; the final cancellation adapter was verified. This review changed only this report, made no source/test edits or commits, and did not revert dirty-tree changes.
