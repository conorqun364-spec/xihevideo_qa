# Local Vector Database Verification

## Implementation

The default backend is SQLite + sqlite-vec 0.1.9. Vectors are persistent in
`E:/code/my/_code/xihevideo_causal_qa/data/vectors.sqlite3`, separately from the
application metadata database. Normal Windows startup and application Compose
deployment do not start or require Milvus. The old backend is available only
when explicitly selected for compatibility.

Scope, revision, allowed primary keys and timestamps filter candidates before
exact distance ranking. Published vector rows are immutable; conflicts roll back
the batch. Interrupted rebuilds reuse validated, durably stored vectors and
publish with compare-and-swap after readback reconciliation. Inner product uses
direct float32 component products instead of deriving it from cosine similarity.

Embedding and answer generation still use the configured real model services.
This change does not introduce synthetic embeddings or fixed answer text.

## Existing Data

Before migration, application metadata was backed up using SQLite backup to
`data/backups/before-local-vectors-20261017.sqlite3` (9,087,111,168 bytes).
The original metadata, source videos, immutable evidence and query histories
remain in their existing locations. Old index generations and Docker volumes
were retained.

| Video | ID | Migrated Vectors |
| --- | --- | ---: |
| qa-smoke.mp4 | c4e99a55ad4c447f9529fef3f3f2ec08 | 4 |
| live-audio-video.mp4 | 3f8c54e8ff574a5c8beb5e3a75838a6d | 4 |

The real `reindex-local` command rebuilt both ready videos from original evidence,
validated and published new generations. A second invocation returned
`already_ready` for both. The previously failed duplicate video was not changed.
The long-running analysis for `video(1).mp4` was cancelled before the switch and
was resubmitted after restart as job `4edff215789b4a9ea83de152afea630e`. It was
observed running in the preprocessing stage at 5% after submission; it remains
an asynchronous task and is not represented as completed here.

## Live Verification

After restart, `/api/status` reports `sqlite_vec: available` and has no Milvus
provider row. A browser check confirmed the Chinese local-database label and
available state.

Both published generations passed reconciliation after reopening the database.
Real model embeddings for a video-content question returned four scoped vector
hits per video with source timestamps. Embedding calls took 212.7 and 110.9 ms;
local searches took 2.7 and 1.8 ms on this eight-vector dataset.

Live query `b3d164c2bd974082a683d3ca85c1e87f` succeeded with a model-generated
answer and three timestamped citations. It identified the green and red squares,
distinguished audio claims from visual observations, and retained the original
sampling limitations. Elapsed time was 39.69 s, with 34.08 s in VLM calls and
4.36 s in agent calls. This verifies the application answer path; independent
direct-search checks above verify vector retrieval even when the agent chooses
localization without embedding search.

## Automated Checks

- Local indexing/reindexing and full indexing tests: 131 passed, 1 optional live
  Milvus test skipped.
- Frontend tests: 42 passed.
- Independent review reproducers confirmed concurrent write rejection, atomic
  rollback, partial-build reuse, recovery after publication and stable inner
  product ordering after restart.
- Full regression: 2252 passed, 35 skipped and 3 failed in unrelated FFmpeg
  source-PTS decoding tests (`test_ingestion` and two temporal refinement
  tests). No vector-store test failed. The same temporal file passed in an
  isolated run earlier, so this remains an intermittent pre-existing media
  regression requiring a separate fix and is not attributed to SQLite migration.

## Limits

The local backend performs exact search, suitable for this single-machine corpus;
these tiny-dataset timings are not an ANN-scale performance benchmark. Larger
corpora require measurement before changing throughput expectations. Remote
model latency is unaffected by changing the vector database. Migrating an index
retains its original evidence density; it does not resample old videos.

Back up the vector database together with metadata and objects. Changing
`XIHE_VECTOR_DATABASE_PATH` does not move existing vectors; a new empty store
requires a validated rebuild. Historical manifest/field names retain Milvus
terminology solely for compatibility, while new local manifests and retrieval
provenance identify `FLAT` and `sqlite-vec:scoped_exact`.
