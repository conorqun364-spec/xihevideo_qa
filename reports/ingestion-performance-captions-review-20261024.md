# Caption concurrency review - 2026-10-24

## Findings

No actionable correctness or safety defects found in the reviewed caption-concurrency changes. No implementation or test files were edited during this review. This report is the only authored file.

Reviewed current working-tree versions of `app/caption_batches.py`, `app/ingestion.py`, `app/settings.py`, and `tests/app/test_caption_concurrency.py`, with targeted reads of the scheduler, worker, object-store and bootstrap contracts. This review is independent of the pending indexing review.

## Evidence by concern

- **Bounded shared slots:** `caption_batches.py:12-14,38-65,79-95` uses one semaphore per ingestion service. Slots include pending results and stay held through owner-thread publication, bounding both model requests and buffered responses across concurrent analyses. An iterator with pending work never waits for another slot, avoiding cross-analysis deadlock. `ingestion.py:289-291` caps the configured width by the model HTTP pool. Bootstrap creates one shared ingestion service.
- **Deterministic publication:** requests run in workers while cache access, artifact/evidence writes and observation publication stay on the owning SQLite thread. The deque yields input order, and `validate_captions` reconstructs requested timestamp order. `ingestion.py:533-570` retains four-frame batches and closes the generator if publication fails. Invalid responses are validated before cache or evidence writes.
- **Cancellation and draining:** checks occur before requests, while waiting, after requests and before publication. `caption_batches.py:84-95` joins all workers before outstanding slots are released; `ingestion.py:387-401` drains the enclosing stage task before the persisted scheduler reservation can be released. The direct cancellation probe confirmed that the full VLM capacity remains leased after the first of two blocked requests exits, until the second physically terminates. No further requests or index publication occurred.
- **Retry/cache behavior:** the unchanged cache identity includes scope, model, `caption-v1`, original PTS and thumbnail digest. Cache hits are revalidated. Failed attempts drain and cache valid siblings on the owner thread, while cancellation prevents subsequent caching. A later failed request stops additional submission; a valid earlier prefix remains ordered and replayable. Scheduler retry classification and attempt limits remain authoritative.
- **Persisted scheduler limits:** `ingestion.py:363,366-368,439` reserves the effective caption width within existing worker-derived capacities and retains `max_per_video=1`. It does not derive or rewrite persisted global capacities from the caption setting. `BatchRepository` still rejects inconsistent persisted configurations. The persisted-limits regression confirms a narrower caption setting uses a smaller lease while leaving `scheduler_config` byte-for-byte unchanged.
- **Settings:** defaults are two caption requests and 32 embedding inputs. Exact integer checks reject booleans and bound caption concurrency to 1-8 and embedding batch size to 1-128; environment parsing covers both settings.

## Verification

All test data used temporary storage or in-memory state and model doubles. No real databases or models were accessed.

1. `.venv/Scripts/python.exe -m pytest tests/app/test_caption_concurrency.py tests/app/test_settings.py -q --tb=short` -> **83 passed in 11.55s**.
2. Existing scheduler integration regressions `test_provider_retry_runs_under_scheduler_reservation`, `test_cancel_drains_provider_before_releasing_reservation`, and `test_scheduler_failure_does_not_become_user_cancellation` -> **3 passed in 9.77s**.
3. Read-only in-memory probe: block request 0, fail request 1 first, confirm no requests 2-5 start, publish/cache only valid prefix 0, and reuse all slots afterward -> **passed**.
4. Read-only pytest plugin probe using the existing temporary `real_ingestion` fixture: block two caption requests, cancel, release only the first, assert VLM leased capacity remains 2 and publication remains absent, then release the last and assert all reservations clear -> **passed**. Together with the existing lease/telemetry test, this invocation reported **2 passed in 4.58s**. No probe files were written.

## Residual coverage limits

The two direct probes above are not permanent tests; retaining their asymmetric failure/drain cases would improve regression coverage. Global caption width is scoped to the shared `IngestionService`; independent service instances rely on persisted scheduler capacities. No fairness guarantee or live model throughput measurement was assessed. A changed `max_workers` still requires agreement with persisted scheduler configuration, as before; changing caption concurrency alone preserves that configuration.

## Reviewed file fingerprints

SHA-256 fingerprints were rechecked after verification so concurrent integration edits can be distinguished from this review snapshot:

| File | SHA-256 |
| --- | --- |
| `src/xihevideo_causal_qa/app/caption_batches.py` | `31DF01E7006E0756343DE970F9318BF517B5B570436D6540F9F83A26BE974BD2` |
| `src/xihevideo_causal_qa/app/ingestion.py` | `B5FFD56236A305F9D80540D70AD627871F461ACCCB7A5D66D5056177272D96D5` |
| `src/xihevideo_causal_qa/app/settings.py` | `00DF1628811B3B0B61F15F3DB27E048198125FD552BB2149399CBF9FD9B0E661` |
| `tests/app/test_caption_concurrency.py` | `8D327FD2F2309C2A80BD3DF2A1A5400C3626C6DD6DDCE984E50613CE182AC884` |
