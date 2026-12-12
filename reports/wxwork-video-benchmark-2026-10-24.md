# WXWork Video Processing Benchmark - 2026-10-24

## Scope And Result

User requested real video timing using files under
`C:/Users/hl/Documents/WXWork/1688854850727613/Cache/Video/2026-07`.
Six source MP4 files were inspected; two audio/video files were uploaded as new
videos and processed sequentially against the running application. Source files
were not modified. No application code or configuration was changed during this
measurement. The existing 3 FPS base / CurveStream policy and local SQLite
vector backend remained active. No other application job was active at admission.

**Neither run became ready.** The long video failed during preprocessing; the
short video completed all four processing stages but failed final publication.
The timings below are observed times until failure, not successful loading times
and not a before/after optimization comparison. The prior six-second fixture's
success does not establish readiness or performance for these real inputs.

## Measurements

Runs started at 17:48:39 and 17:51:41 on October 24, 2026 (Asia/Shanghai).

| Measurement | video.mp4 | video(2).mp4 |
| --- | ---: | ---: |
| Source duration, seconds | 62.740 | 16.166992 |
| Source size, decimal MB | 15.301 | 2.768 |
| Resolution | 720 x 1280 | 720 x 1280 |
| Upload API, seconds | 0.319 | 0.271 |
| Analysis admission HTTP request, seconds | 0.040 | 0.025 |
| Preparation, seconds | 4.594 | 0.985 |
| Preprocessing, seconds | 128.125 | 10.094 |
| Caption stage, seconds | Not reached | 39.047 |
| Transcription stage, seconds | Not reached | 2.734 |
| Indexing stage, seconds | Not reached | 1.375 |
| Scheduler waiting / publication interval, seconds | 0.015 | 1.938 |
| Server analysis elapsed through terminal state, seconds | 132.979 | 56.419 |
| Client upload through observed terminal state, seconds | 133.831 | 56.740 |
| Result | Failed: database_unavailable | Failed: ingestion_publication_failed |

The client polled once per second, so its observed completion carries about
1.02 seconds of polling uncertainty. Server elapsed excludes upload. The
`ingestion.waiting_resources` timer also covers final publication, not just
resource contention; publication does not have an isolated timer in this build.
Small unallocated elapsed time includes admission, dispatch and terminal commit.

The first 128 KiB media range returned HTTP 206 in 0.0073 and 0.0089 seconds
respectively after each run. These are local HTTP range timings, not full browser
decode/first-frame/playback measurements.

## Model And Database Detail

- Short video: 5 VLM requests consumed 75.328 cumulative request-seconds under
  concurrency; the actual caption-stage wall time was 39.047 seconds (69.2% of
  server analysis elapsed). The two values must not be added.
- Short video: ASR model request 1.282 seconds; embedding probe plus one evidence
  batch 0.406 cumulative seconds. These are nested in stage times.
- Long video: database execution accumulated 54.161 seconds and commit 10.486
  seconds. Media subprocess calls accumulated 10.359 seconds. These timings
  overlap the higher-level stages and do not account for all Python work.
- No captions, ASR or embeddings ran for the long video. Zero published evidence
  was exposed by the application for either failed run.

## Confirmed Failure Evidence

### Long Video: Timestamp Persistence And Lock Contention

Server traceback reports `sqlite3.OperationalError: database is locked` in
`BatchRepository.transaction()` at `BEGIN IMMEDIATE`, during scheduling and
cleanup, followed by application `database_unavailable`.

The preprocessing code commits PTS rows in one transaction.
`storage/media_repository.py:_mapping_provenance` includes every source timestamp
in each row's JSON. Read-only inspection of this run confirms:

- 1,882 mapping rows; each sampled row contains all 1,881 source timestamps.
- Sampled JSON rows are approximately 534 KB each.
- Total `provenance_json` length is 1,005,844,677 bytes, or 959.248 MiB, for this
  15.3 MB source file. This is JSON content size, not total SQLite file growth.

This demonstrates repeated metadata expansion and a long writer transaction;
the scheduler simultaneously needs SQLite writer access. More precise CPU/I/O
attribution would require separate profiling, which was not injected into this
baseline. Reducing remote model latency cannot fix this pre-model failure.

### Short Video: Sub-Millisecond Coverage Boundary

All four scheduler work items are `succeeded`; publication is `manual_reconcile`
with reason `ContractError`. A read-only call to the existing readiness validator
confirms the sole failure reason `mapping_coverage_partial`:

- Source mapping ends at `2069375/128 = 16166.9921875` ms.
- Stored expected duration is `16167` ms.
- Difference is only `0.0078125` ms.
- `RevisionService._mapping_coverage` requires the rational mapping end to be
  at least the integer duration with no quantization allowance.

Thus all model/index stages finish, but the final media-readiness check rejects
this real input. No publication bypass or forced ready state was applied.

## Artifacts And Remaining State

- Long video ID: `fcce03f7d82243a287d9cfc64e3172d4`; job
  `1a6564167f1645e28dd0f29d06f387bb`.
- Short video ID: `9b4ae0ff994e46ef951be6019b24cf10`; job
  `1dd000d312e0403ba8772323258bef6c`.
- Raw progress/results: `reports/wxwork-video-benchmark-20261024.jsonl` and
  `reports/wxwork-video2-benchmark-20261024.jsonl`.
- Service remains running on 127.0.0.1:8765, with zero active application jobs.
  The first failed run left one scheduler lease unreleased; it was not forcibly
  cleared. No FFmpeg/ffprobe processes or temporary ingest workspaces remained
  at the final inspection.

Next repair priorities are compact shared timestamp provenance with bounded
transaction/heartbeat behavior, exact-time versus integer-duration publication
validation, and drained failed-work recovery. They were diagnosed, not changed
as part of this timing-only request. Both inputs require retesting after repair.
