# Indexing performance implementation - 2026-10-24

Implemented the indexing task from `docs/superpowers/plans/2026-10-24-ingestion-performance.md` in the existing dirty worktree. Prior edits were preserved; no commits, real database access, or real model requests were made.

## Behavior and measured reductions

- The encoder registry optionally dispatches to provider `encode_many`, retaining per-item `encode` fallback. It validates cardinality, dimensions, finite values and normalization, converts to persisted float32 precision, and retries only `TimeoutError` / `ConnectionError` with the existing bounded policy.
- Evidence is processed in deterministic generation order, with 32 inputs and 128 KiB of source bytes per chunk by default. An individual oversized artifact is sent intact as a singleton. The application passes `getattr(settings, 'embedding_batch_size', 32)`.
- A 65-item fixture now makes three embedding requests and three vector writes (32/32/1), instead of 65 of each. These are measured request counts, not a claim of production wall-clock speedup.
- Local staging performs zero full-generation scans, using existing `lookup_vector` for reuse and readback. The full build/publication retains its three existing reconciliation scans (completion, manifest validation, CAS publication). The five-item remote legacy fixture uses one batch write and four scans including those three reconciliations, instead of five writes and eight scans.
- Entire encoder output and entire readback are validated before new mappings become queryable. Existing atomic SQLite writes and immutable conflicts remain authoritative. A late conflicting write rolls back other inserts in the chunk. Committed vectors are reused without embedding or rewriting them, including a partially populated chunk after a retry.
- Both text-provider methods time the actual `models.embed(texts)` call once per attempt under `CURRENT_TELEMETRY.measure('model.embedding')`. The optional import lives only in the application provider; core retrieval has no telemetry dependency. Empty/invalid inputs make no model request.

## Cancellation adapter handoff

```python
EncoderRegistry.encode_many(
    self, values: Sequence[object], contract: EncoderContract, *, role: str
) -> tuple[tuple[float, ...], ...]

TextEmbeddingProvider.encode_many(self, values, *, role, contract)
```

The indexer calls `encoders.encode_many(payloads, contract, role='evidence')`, passing a tuple of source byte payloads. Outputs correspond to input order. Parent `_CancellableEncoder.encode_many` should mirror the existing `encode` cancellation/exception handling before and after delegation to `self.encoders.encode_many(values, contract, role=role)`. A cancellation exception after the request prevents that chunk's writes and subsequent requests; the existing publication fence remains necessary when all vectors are reused. No ingestion adapter was edited here.

## Verification

- TDD: the original 29 new regression cases failed before production edits, then passed. The five additional telemetry assertions failed with missing timing records before the timing wrapper was added. The new test file now contains 37 passing cases, including mixed persisted-vector reuse and late-conflict atomicity checks.
- Final focused command: `.venv/Scripts/python.exe -m pytest tests/indexing tests/app/test_indexing.py tests/app/test_local_indexing.py tests/app/test_local_reindex.py tests/app/test_telemetry.py --ignore=tests/indexing/test_live_milvus.py -q --tb=short` -> **230 passed, 1 skipped in 33.77s**. The skip is the host's unavailable symbolic-link capability. Live Milvus tests were explicitly excluded.
- Separate ingestion compatibility run: `.venv/Scripts/python.exe -m pytest tests/app/test_ingestion.py -q --tb=short` -> **28 passed in 55.03s** (before the subsequent optional telemetry wrapper).
- Timing regressions verify exact elapsed time and attempt counts using a controlled clock, including successful/failed calls through `asyncio.to_thread`, retries, and unavailable telemetry.
- Scoped `git diff --check` passed.

## Files changed by this task

- `src/xihevideo_causal_qa/retrieval/encoders.py`
- `src/xihevideo_causal_qa/retrieval/indexer.py`
- `src/xihevideo_causal_qa/app/indexing.py`
- `tests/indexing/test_batched_indexing.py` (new)
- `reports/ingestion-performance-indexing-20261024.md` (new)

No changes were made by this task to `sqlite_store.py`, settings, ingestion, jobs, composition, or telemetry implementation.
