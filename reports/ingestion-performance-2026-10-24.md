# Ingestion Performance Verification - 2026-10-24

## Delivered

- Caption requests use a shared bounded width of 2 by default, capped by the
  HTTP/worker setting. Four-image batches, source ordering, response validation,
  cache identity and cancellation drains are preserved.
- Embeddings use batches of 32 inputs, with a 128 KiB source-text budget. Matching
  stored vectors are reused; point readback avoids per-item generation scans.
- Initialized SQLite point lookups do not start write transactions. The existing
  three validation/publication reconciliation gates remain unchanged.
- Analysis jobs persist elapsed and per-stage timings. Raw and guarded embedding
  models have a single timing owner, including the initial contract probe.
- Exclusive local startup reconciles only verified abandoned application work,
  preserving other batches and cancellation history. Legacy media cleanup needs
  a later host boot; expiry and executable-name guesses are not termination proof.

## Controlled Performance Evidence

The 65-evidence staging fixture uses 3 embedding calls and 3 vector upserts
(32/32/1), instead of 65 individual calls/writes. Actual vector-database
transactions are 4: initial schema creation plus 3 atomic batch writes. The
reviewed pre-optimization implementation used 65 transactions; an intermediate
point-lookup implementation used 133 and was corrected before live startup.
Schema DML attempts are 8, and staging performs no full-generation scans.
Fully persisted staging resume makes no embedding calls, vector upserts or
vector-database write transactions. These counts are not wall-clock guarantees.

## Live Validation

Started this checkout on http://127.0.0.1:8765 with CurveStream, caption width 2,
embedding batch size 32 and SQLite vectors. Existing model configuration was
reused without copying credentials. The historical October 17 work was older
than the October 19 host boot; startup cancelled that work with
`application_restarted` and confirmed zero open scheduler leases.

One bounded smoke uploaded the existing six-second `live-audio-video` fixture:
video `a06dc07ecfd74a5b9e3f548cdea99114`, job
`803c4b9a826d45788ba34c5a52dacd4e`. It completed and produced 4 evidence rows
(3 CurveStream-selected frame captions plus 1 ASR segment), with playable byte
ranges and locally stored vectors. The 3 FPS decoding base and existing adaptive
selection semantics were not changed by this optimization.

| Measurement | Seconds |
| --- | ---: |
| Admission through terminal commit | 9.181 |
| Preparation | 0.453 |
| Scheduler/resource waiting | 0.283 |
| Preprocessing | 0.797 |
| Caption stage | 5.047 |
| Transcription stage | 1.172 |
| Indexing stage | 0.907 |
| Actual VLM call, nested in caption stage | 4.922 |
| Actual ASR call, nested in transcription | 0.828 |
| Embedding calls, probe plus one batch | 0.250 |

Nested and concurrent durations overlap; do not sum them as wall-clock time.
This small adaptive fixture needed only one caption request and therefore does
not measure live multi-request concurrency speedup. Concurrent overlap and
capacity retention were tested with controlled blocked providers. No before/after
production throughput multiplier is claimed.

Live health confirmed VLM, embedding, ASR and sqlite-vec availability, available
metadata/object storage and zero active jobs. Agent inference was not invoked.
The browser smoke passed desktop and 390-pixel mobile layouts, media playback,
thumbnail loading, evidence timestamp navigation and zero page/console errors.
Screenshots are under `data/ingestion-performance-browser-20261024/`.
The live job panel also matched API elapsed/stage values on desktop and mobile,
with no horizontal overflow.

## Verification

- Targeted backend integration: 955 passed, 7 skipped before final review fixes.
- Frontend unit tests: 43 passed.
- Latest recovery boundary tests: 20 passed.
- Shutdown diagnostics plus job lifecycle: 39 passed, 3 PostgreSQL skips.
- Index batching, SQL counts and timing ownership: 63 focused tests passed.
- Full regression: 2388 passed, 35 skipped, 2 deprecation warnings in 400.75s;
  `reports/ingestion-performance-20261024.xml` retains the result. Skips cover
  unconfigured PostgreSQL/Milvus/S3 integration and Windows symlink privileges.
- The final queued-shutdown fix landed after the full run started; the fresh
  diagnostics/job lifecycle run passed 39 tests with 3 PostgreSQL skips, and
  the subsequent batching/store/diagnostics run passed 86 tests.
- Final frontend rerun: 43 passed; `git diff --check` passed.
- Code review reports cover captions, recovery, indexing and analysis diagnostics.

## Boundaries

No GPU decode change, ASR/visual pipeline overlap or automatic long-video
reprocessing was introduced. Existing history is retained. A failed long video
still requires the user to start analysis again; this smoke did not rebuild it.
Same-process quarantined work is not auto-recovered on resubmission. Startup
recovery requires exclusive local ownership; same-boot legacy media work and
PostgreSQL prior-host work fail closed until termination can be proven.
The live server remains on port 8765, with zero active jobs and zero unreleased
scheduler leases after the smoke. No required verification process remains running.
