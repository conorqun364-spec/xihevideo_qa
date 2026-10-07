# Batch 5 Phase 3D implementation and verification report

Finalized 2026-10-07. Batch 5 implementation writer is quiescent for coordinator
review/commit. This final update changes only this report; no further implementation
edits or full-suite reruns were performed.

Worktree: `.worktrees/phase3b-3c`, branch `codex/batches5-8`.
Owned migration: `src/xihevideo_causal_qa/migrations/0006_vector_index.sql`.
No commits/staging/switching or edits to the shared runtime, facade, old migrations,
revision_service, agent_service, media/timeline or package metadata.

## Public composition API

Import `VectorIndexRuntime` from `xihevideo_causal_qa.retrieval.composition`.
Constructor:

```python
runtime = VectorIndexRuntime(
    repository,        # IndexRepository(sqlite3.Connection); migrated idle connection
    store,             # MilvusStore(client) or MilvusStore(uri=..., token=..., database=...)
    encoders,          # EncoderRegistry with explicit EncoderContract -> provider registrations
    objects,           # existing ObjectStorePort, read(storage_key) -> bytes
    artifact_lookup,   # callable(artifact_id) -> existing ArtifactRef
    authority_root,    # factory-issued Phase0AuthorityRoot owned by the composition root
)
build = runtime.index_evidence_revision(
    scope, evidence_ids, encoder_contract,
    generation="generation-id", base_index_revision="base-id",
)
publication = runtime.publish_base_index_revision(("generation-id",), expected_active)
restoration = runtime.restore_base_index_revision("previous-base-id", expected_current)
health = runtime.reconcile_generation("generation-id")
service = runtime.for_snapshot(snapshot, seed_authority=trusted_seed_authority)
# Existing facade receives the returned service and the frozen candidate policy.
```

`publish` / `restore` return existing `IndexPublishResult` (published/error_code/
active_revision/previous_revision). The persistent restore port is
`IndexRepository.restore_base_index_revision(base_revision, expected_current, validate)`;
the runtime supplies real fresh validation, never a success-only stub. Historical
publication protects vectors and allows pinned historical query snapshots.

Coordinator: register real encoder providers and artifact lookup, add optional
`pymilvus` dependency; no production environment was supplied. Expose runtime
publication/restoration at the rollout boundary. Do not reset a query snapshot
to a new generation in place. Use explicit deployment URI/token/database inputs.

Query worker: pass the exact root-issued `LocalizationSeedAuthority` used by
`TrustedQueryContext` into `for_snapshot`; use returned service with existing
`EmbeddingFacade(service, policy, known_seeds=...)`. Original query comes only
from the frozen snapshot. No facade edit is performed by this worker.

Tasks 3D.1 through 3D.7 are implemented and verified. No production deployment or
human release sign-off is implied by the local real-server smoke.

## Current integration findings

- Runnable service now subclasses existing `EmbeddingRetrievalService`; `service.query_contracts`
  exposes exact `IndexManifestAuthority`-issued identities. `service.is_bound_to(snapshot,
  root, seed_authority)` checks the trusted handoff. Root must own the localization authority.
- The earlier two facade no-qualified-seed regressions were corrected by the query
  worker; the latest complete retrieval/indexing run passes. No facade changes made here.
- Opt-in real SDK smoke: `XIHE_TEST_MILVUS_URI=http://127.0.0.1:<port>` then run
  `python -m pytest tests/indexing/test_live_milvus.py -q`. Also accepts the older explicit
  `XIHE_RUN_MILVUS_SMOKE=1` with `MILVUS_URI`. Optional `MILVUS_TOKEN` / `MILVUS_DATABASE`.
  Uses a random encoder identity to derive a unique collection; only that collection is
  removed. Tests real projection, readback, manifests, search, publish/CAS conflict,
  restore, historical query, orphan reconciliation/protected queue and cleanup.
- Source evidence requires the persisted Phase 3A original revision and a real scoped
  ArtifactRef lookup. stale/invalid source revisions block build, query and restoration.

## Live host command (verified connection)

The Windows host has HTTP_PROXY/HTTPS_PROXY set, with no NO_PROXY. gRPC connection
to a healthy localhost Milvus times out unless the test process bypasses that proxy.
This command connected and executed actual Milvus create/upsert/readback/manifest/search:

```powershell
$env:XIHE_TEST_MILVUS_URI='http://127.0.0.1:19530'
$env:NO_PROXY='127.0.0.1,localhost'
$env:no_grpc_proxy='127.0.0.1,localhost'
.venv/Scripts/python.exe -m pytest tests/indexing/test_live_milvus.py -q
```

Server: Docker `milvusdb/milvus:v2.5.10`; Windows SDK `pymilvus 2.5.18`.
Live smoke exposed real `Hit(UserDict)` named-primary-key response handling, now
supported and regression-tested. The live test uses a 45-second explicit per-RPC
timeout for local Docker; default production adapter timeout remains configurable.
**Real Milvus smoke result: 1 passed in 43.73 seconds (exit 0).** This used the
production MilvusStore against the server above, not the fake client. First attempts
identified the host proxy issue, the real SDK Hit mapping format, and a server-side
10-second create_partition deadline; the fixes above were verified with a complete
subsequent successful execution. No collections outside the UUID-derived smoke
collection were dropped; coordinator-owned containers were left running.

**Independent coordinator confirmation: 1 passed in 47.87 seconds.** Coordinator
reported the same endpoint with process-local `no_proxy=127.0.0.1,localhost` and
`no_grpc_proxy=127.0.0.1,localhost`, with
`XIHE_TEST_MILVUS_URI=http://127.0.0.1:19530`. This is independently reported
verification, separate from the directly observed 43.73-second run above.

Real SDK compatibility fixes included in the final tested implementation:

- Accept `pymilvus.client.abstract.Hit`, a `UserDict`/Mapping rather than a plain dict.
- Resolve the custom `milvus_primary_key` when the SDK does not return an `id` alias;
  reject conflicting outer/inner primary keys and continue checking the exact
  registered key, full scope fields, evidence lineage and time span.
- Accept real numeric encoder values including NumPy float32 through `numbers.Real`;
  reject boolean/nonfinite/wrong-dimension values, normalize and checksum at actual
  Milvus FLOAT_VECTOR float32 precision.
- Validate real SDK field dtype/dimension, AUTOINDEX metric, primary field and load
  state; preserve strict failure semantics for schema drift and malformed hits.
- Use an explicit 45-second timeout only for the local Docker smoke. The adapter's
  configurable default remains 10 seconds; no production environment or proxy
  configuration is silently changed.

Latest focused command: `python -m pytest tests/indexing tests/retrieval
tests/integration/test_vector_react_composition.py tests/integration/test_rollout_index_bridge.py
tests/integration/test_batches5_8_migrations.py -q`: **188 passed, 1 opt-in skipped**.

## Implementation by task

| Task | Implementation | Failure semantics and verification |
| --- | --- | --- |
| 3D.1 | `retrieval/records.py`, `storage/index_repository.py`, migration `0006_vector_index.sql` | Existing EmbeddingRecord/VectorIndexEntry reused. FK plus unique constraints enforce mapping identity. Metadata has no vector arrays; manifest metadata rejects nested vector payloads. Pending records are not queryable, scalar/JSON divergence fails closed. |
| 3D.2 | `retrieval/milvus_schema.py`, `retrieval/milvus_store.py` | Real MilvusClient SDK, lazy optional import; remote URI required, no Lite fallback. Fixed schema/ANN metric/dimension validation, float32 normalization/checksum, upsert count/readback, flush/load, Strong reads, complete filters and registered-key allowlist before ANN. Wrong scope/key/schema/nonfinite/dimension/load/timeout fails closed. |
| 3D.3 | `retrieval/encoders.py`, `retrieval/indexer.py` | Explicit encoder contracts and provider registry for frame/text/ASR/OCR/audio/action evidence. Bounded retry only for transient encoder failures. Scoped ArtifactRef, byte digest, Phase 3A revision, Phase 3C evidence freshness and occurrence lineage are revalidated. No occurrence confirmation or answer generation. |
| 3D.4 | `retrieval/manifest.py`, `retrieval/generation.py`, persistent repository CAS | Manifest counts/content digest/model/metric/schema/queryability checked against readback using existing IndexManifestAuthority. Ready staging precedes publication. SQLite BEGIN IMMEDIATE publication/restoration CAS persists history and keeps old generations. Independent connections cannot both win. Historical snapshots remain usable after publish/restore if still valid. |
| 3D.5 | `retrieval/score_calibration.py`, `retrieval/candidate_policy.py` | Contract-bound cosine/IP/squared-L2 calibration into [0,1]; unsupported unbounded metrics need explicit calibration. Absolute floor plus best*ratio, deterministic ordering, geometric probe expansion, hard limit and qualified-but-unscheduled reporting. |
| 3D.6 | `retrieval/search.py`, `retrieval/fusion.py` | Frozen original query always encoded; every issued seed searches independently. Seeds reuse compatible span-covering vectors or an explicitly permitted seed encoder. Complete-link time overlap avoids chaining unrelated events; root-family folding, weighted RRF and maximum capped seed vote preserve branch raw/calibrated scores/ranks. Failures preserve other healthy branches. |
| 3D.7 | `retrieval/composition.py`, service public contract handoff, reconciliation | Runnable service subclass for existing facade; exact Phase 0 contracts, trusted root-owned seed authority, fixed snapshot identity and policy ID. Readiness/freshness rechecked per branch. Structured traces/gaps/caps, candidate-only results, no exhaustive coverage claim. Orphans only queued, all historical publications protected from deletion. |

## Public interfaces and integration details

- `IndexRepository.get_generation(id)`, `get_manifest(generation_id)`, `get_active(scope)`,
  `get_published_revision(base_revision)`, `get_ready_records(scope, generation_id)`,
  `records(generation_id)`, `entries(generation_id)` provide typed persistent reads.
- `VectorIndexRuntime.publish_base_index_revision(generation_ids, expected_active)`
  accepts one generation per channel for the same source scope and target base revision.
- `VectorIndexRuntime.restore_base_index_revision(base_revision, expected_current)`
  calls the persistent restore port with fresh remote/source/manifest validation.
  A validation failure or CAS conflict does not change the current pointer.
- `VectorIndexRuntime.for_snapshot(snapshot, seed_authority=None, calibrations=None)`
  returns an `EmbeddingRetrievalService` subclass. Its `query_contracts` are actual
  identity-registered `QueryEmbeddingContract` objects issued by the existing
  IndexManifestAuthority at the trusted composition boundary, not reconstructed IDs.
  The Phase 0 root has no index-authority factory; this implementation reuses its
  existing manifest authority API rather than editing the shared authority root.
- `service.is_bound_to(snapshot, authority_root, seed_authority=None)` allows the
  caller to check the exact trusted binding. The facade should pass its own trusted
  snapshot and the same localization seed authority, never model-supplied filters.
- Existing service entry points remain `search_video_embeddings(snapshot, policy)`
  and `expand_similar_occurrences(snapshot, seeds, policy)`. Backward-compatible
  CandidateSearchResult additions: `branch_traces`, `qualified_but_not_scheduled`,
  `coverage_complete` (default false). No shared schema digest was rewritten.
- Source lookups need actual `original_video_revisions` metadata and an ArtifactRef
  resolver. Missing source/artifact or stale/invalid revision is not an empty match.
- Encoder providers implement `encode(value, *, role, contract)`. Evidence values
  are verified artifact bytes; query values are original text; permitted seed values
  are root-issued RetrievalSeedSpan objects. Provider adapters remain caller-owned.
- `CalibrationContract` can be supplied by similarity-contract ID. Default unit-vector
  cosine/IP calibration maps [-1,1] to [0,1]; squared-L2 maps [0,4] to [1,0]. Raw
  scores are preserved. Optional query rewrites are not substituted for original text.
- Trace policy/calibration IDs, per-branch status/probes/best/threshold, source of seed
  encoding, truncation, and gaps are exposed for coordinator telemetry integration;
  shared `runtime/telemetry.py` was not changed.

## Tests and evidence

Tests were added before their corresponding behavior/fixes and observed failing:
initial composition missing (20 failures), public retrieval missing (15 failures),
calibration/probe contract gaps (10 failures), then specific manifest tampering,
source invalidation, scalar/JSON divergence, SDK mapping and NumPy float32 failures.
Each was fixed and rerun. Actual live failures were retained as diagnostic evidence
above and not reported as successful Milvus validation.

New owned test files:

- `tests/indexing/test_vector_runtime.py`
- `tests/indexing/test_index_failures.py`
- `tests/indexing/test_milvus_store.py`
- `tests/indexing/test_generation_cas.py`
- `tests/indexing/test_live_milvus.py`
- `tests/indexing/vector_support.py` (inspectable SDK fake, metadata/artifact fixtures)
- `tests/retrieval/test_vector_search.py`
- `tests/retrieval/test_score_calibration.py`
- `tests/retrieval/test_candidate_policy.py`
- `tests/retrieval/test_fusion.py`
- `tests/retrieval/test_retrieval_service_integration.py`

The 188-test focused run includes existing authority/contracts/migrations, new
failure tests, the coordinator's real-facade/QueryEngine integration and rollout
restore bridge. The separately enabled real Milvus smoke passed all operations,
including wrong dimension/nonfinite rejection and schema drift detection, two
generations, CAS conflict, restore, pinned history and protected orphan queue.

An earlier concurrent full-suite run observed 1405 passed, 1 skipped and 9 failures
in other workers' in-progress fixture/scheduler paths. Those paths were not edited
here. Coordinator subsequently reported a clean full-suite run (1420 passed,
1 skipped); the latest directly verified 188-test run is the scoped final evidence.
No full-suite rerun was performed after the coordinator took ownership of final
suite verification. Final local checks also parsed all 17 affected Python modules
and completed `git diff --check` without whitespace errors (Git emitted only its
existing LF/CRLF conversion notices).

## Limits and remaining coordinator actions

- Keep the optional SDK dependency and deployment configuration under coordinator
  ownership. Supply real embedding providers/artifact authority; the production
  adapter never substitutes the test RecordingEncoder or FakeMilvusClient.
- Wire rollout to the runtime publish/restore methods (coordinator bridge exists),
  and telemetry to the returned traces. No shared service/runtime edits were made.
- SQLite is the currently specified local metadata authority. No PostgreSQL adapter
  or PostgreSQL live verification is claimed.
- Full generation readback and artifact digest checks favor correctness; large
  production generations will need benchmarked validation caching/streaming under
  equivalent invalidation guarantees. No latency or production recall SLA is claimed.
- Historical generation cleanup is intentionally protected; reconciliation only
  records cleanup candidates and never drops published history. Retention policy
  and authorized deployment cleanup belong to rollout.
- No commits, staging, branch changes, old-repository edits, old SQL changes, or
  migration runner changes were performed. No production release was performed.
