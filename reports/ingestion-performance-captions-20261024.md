# Bounded ingestion captioning - 2026-10-24

## Implementation

- `Settings.caption_concurrency` defaults to 2 and accepts integers 1..8. `Settings.embedding_batch_size` defaults to 32 and accepts integers 1..128. Both have typed `XIHE_` environment/config-file parsing; booleans, fractional values, and invalid bounds are rejected without echoing values.
- Effective caption concurrency is `min(caption_concurrency, max_workers)`, matching the current `ModelClient` HTTP pool. Raising only caption concurrency above `max_workers` has no effect. No provider edit is needed for this effective cap; independently increasing HTTP concurrency beyond the worker setting would require a separate provider-pool change.
- A semaphore shared by all analyses on one `IngestionService` bounds submitted requests and retained results through owner publication. Each stage has a bounded local executor and sliding window; it never queues the complete video. Another analysis cannot cause a deadlock by taking the remaining slots because an owner with pending results consumes those before waiting for additional capacity.
- Caption batches remain four frames, with the same scope/model/`caption-v1`/PTS/thumbnail-digest cache identity and unchanged prompt. Cache reads are validated. HTTP requests, image payload construction, and response validation run in workers; cache writes, SQLite access, audit artifacts, evidence, and observations stay on the original caption-stage owner thread in source-frame timestamp order.
- A failed batch stops new submission. Already started siblings drain and valid sibling responses are cached by the owner before the failure is returned. The scheduler retains its existing attempt budget and exponential backoff; a subsequent stage attempt makes HTTP calls only for uncached batches. Invalid outputs and corrupt caches fail without becoming evidence or triggering an internal retry loop.
- Cancellation stops submission, makes workers check cancellation before HTTP and after return, and joins all submitted workers before the stage releases its scheduler reservation. No cancelled response is published or cached. Publication failures also drain workers and release every service slot.
- Scheduler capacities retain the existing persisted layout: all resource capacities, including VLM, equal `max_workers`. The caption stage reserves its effective request width. `max_per_video=1` and existing shard/tenant constraints are unchanged. Caption concurrency changes therefore do not cause a persisted `scheduler_config` mismatch.

## Telemetry contract

The parent owns `QueryTelemetry` creation, completion, `analysis-metrics` persistence, API projection, and UI. Ingestion uses the existing bound `CURRENT_TELEMETRY`, with `asyncio.to_thread` propagation and a fresh copied context per caption request. No prompts, image payloads, credentials, URLs, or response contents enter operational metrics.

Stage timing names are `ingestion.preparation`, `ingestion.waiting_resources`, `ingestion.preprocessing`, `ingestion.captions`, `ingestion.transcription`, and `ingestion.indexing`. Individual HTTP calls use `model.vlm` and `model.asr`, nested within the corresponding stage. Durations include failed attempts. The final application job-stage alias is **`waiting_resources`**, including the initial 5% marker; preprocessing starts at its existing 10% marker. The parent provides `media.process` and the indexing task provides `model.embedding`.

## Encode-many cancellation handoff

The originally requested follow-up is now implemented in `_CancellableEncoder.encode_many(values, contract, *, role)`: check cancellation before delegation, call `self.encoders.encode_many(values, contract, role=role)`, convert retryable `ProviderError` into `ConnectionError('embedding_provider_retryable')`, preserve terminal provider errors, then check cancellation again before returning vectors. No further cancellation-adapter edit is required.

The integration regression cancels after the first four-input evidence embedding response. It observes requests of sizes `[1, 4]` (contract probe, evidence batch), no vector rows, no base index publication, and no remaining scheduler leases. The single-value adapter and publication fences remain in place.

## Verification

- TDD baseline: 36 failures and 39 passes before production edits, including serial-request overlap failures and missing settings.
- The new encode-many and timing-label regressions failed before the adapter and label changes; the persisted-capacity test reproduced the configuration conflict before restoring the original capacity layout.
- An intermediate integrated run passed 110 tests. A later broader run exposed one test-only assumption about HTTP worker start order (176 passed, one failed). That assertion now compares the submitted batches independently of worker start order; ordered publication is tested separately.
- Final focused command: `.venv/Scripts/python.exe -m pytest tests/app/test_caption_concurrency.py tests/app/test_settings.py tests/indexing/test_batched_indexing.py -q --tb=short` -> **120 passed in 13.39s**. This includes 21 caption/adaptor tests and the integrated real-media fixture with temporary metadata and fake HTTP transport.
- Broader integration command: `.venv/Scripts/python.exe -m pytest tests/app/test_caption_concurrency.py tests/app/test_settings.py tests/app/test_ingestion.py tests/indexing/test_batched_indexing.py tests/runtime/test_batch_scheduler.py tests/runtime/test_resource_leases.py -q --tb=short` -> **175 passed, 2 failed in 99.96s**. Failures were `test_curvestream_can_be_selected_for_production_ingestion` (`decoded_frame_not_in_source_pts` in preprocessing) and `test_mixed_resource_stress_exports_durable_rollout_metrics` (its 15-second timeout). Both passed together on immediate targeted rerun without implementation changes: **2 passed in 18.57s**. These intermittent failures are reported rather than represented as a clean combined run; neither out-of-scope implementation was changed.
- Scoped `git diff --check` passed; final Python sources and tests compile successfully.

Tests cover actual concurrent overlap, bounded lookahead/backpressure, shared-service admission, deterministic owner-thread publication, legacy `chat(messages, json_mode=True)` models, exact cache replay, successful sibling reuse, invalid output rejection, cancellation while running or waiting for slots, publication-error drains, context propagation, resource reservations, persisted scheduler compatibility, embedding cancellation, and existing ingestion/scheduler regressions. Counts and overlap are measured in controlled local tests; production wall-clock speedup has not been measured.

## Files changed by this task

- `src/xihevideo_causal_qa/app/ingestion.py`
- `src/xihevideo_causal_qa/app/settings.py`
- `src/xihevideo_causal_qa/app/caption_batches.py` (new)
- `tests/app/test_caption_concurrency.py` (new)
- `tests/app/test_settings.py`
- `reports/ingestion-performance-captions-20261024.md` (new)

Prior model-generation, sampling, and vector changes were preserved. No commits were made. No jobs, API, indexer, provider, or preprocessing-adapter files were edited by this task. Tests use temporary databases/media and fake model transports. The live server/database and the reported stale ffmpeg lease were not inspected or changed. Recovery hardening and integration documentation remain parent-owned. No ASR parallelism, GPU work, or cache rebuilding was added.
