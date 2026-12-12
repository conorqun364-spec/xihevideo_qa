# Local Storage And Timestamp Compaction

## Findings

Embeddings already reside in `data/vectors.sqlite3` using SQLite + sqlite-vec.
The pre-maintenance backup contains 33 float32 vectors of dimension 1024,
135168 vector bytes, and passes SQLite integrity checks. JSON metadata in the
vector table identifies evidence/scope; it is not the numeric vector payload.

The active metadata database was
`C:/Users/hl/AppData/Local/XiheVideo/causal-qa-20261012/application.sqlite3`,
10167582720 bytes before maintenance. The excessive size is primarily repeated
`original_pts_mappings.provenance_json`: every source-frame row repeated the
complete timestamp list. The 62.740-second WXWork `video.mp4` alone produced
1882 mapping rows with 1881 source timestamps repeated in each, totaling
1005844677 bytes of JSON. This expands quadratically with frame count and holds
the metadata writer transaction long enough to interfere with scheduler writes.

Independent JSON files in that active runtime directory before maintenance:

| Category | Files | Bytes | Purpose |
| --- | ---: | ---: | --- |
| objects | 109 | 126502 | Immutable observations, captions/ASR and source-time evidence |
| query-metrics | 17 | 9160 | Bounded query stage durations and completion state |
| analysis-metrics | 3 | 2079 | Bounded ingestion stage durations and completion state |

These 129 files total 137741 bytes. Consolidating these small files would not
address the multi-gigabyte repeated JSON inside the metadata database. Source
media and frames remain in object storage; query results/history and publication
manifests remain in the metadata database.

## Changes

- Versioned timestamp provenance stores shared metadata/list once per group,
  with exact per-row coordinates and scope/content digest references. Existing
  v1 reads remain supported. IDs, rational PTS, history and schema are preserved.
- Serialization/hash construction and identical-retry validation occur before
  the writer transaction; a locked raw-snapshot recheck detects races.
- Offline SQLite compactor creates a new candidate from a read-only source,
  streams legacy blobs, validates conversion, compares all other table values,
  verifies integrity/foreign keys, and VACUUMs only the candidate. Whole-group
  known-field validation supplements consistency and digest checks.
- Publication accepts the existing integer-duration quantization boundary only
  when both exact terminal coordinates round half-up to that same millisecond.
  It does not accept a missing frame or change the stored source time.
- A full-suite failure also identified inherited shared-file-position polling
  during Windows FFmpeg capture. Use file-size metadata without moving the file
  pointer; retain output limits, child cleanup and strict timestamp checks.

## Maintenance Record

The parent observed the original service idle, no direct child process and no
FFmpeg/ffprobe process, then stopped verified listener PID 73912 using stop.ps1
at 20:06:00 +08:00. Its original creation time was 17:28:40.586479 +08:00.
The canonical original database job lock was acquired by the maintenance helper
in terminal session 46252 at 20:06:03; Python holder PID 7100, parent 40160.
The helper does not start JobManager or claim application work.

SQLite backups completed before conversion:

- `data/backups/precompact-20261024/application.sqlite3`, 10167582720 bytes;
  SHA-256 `de54e473037cab58c2fa51299259a7ebe33fee5508bf06f69bef92fb7c1c6403`.
- `data/backups/precompact-20261024/vectors.sqlite3`, 221184 bytes; SHA-256
  `9f2e56f4f1e6dba58aef882603b4e13d4f280fe2e9846a8c6335bc22f9c1b03f`.

Candidate: `data/compact-metadata-20261024.sqlite3`. Compactor output is recorded
in `reports/compact-metadata-live-20261024.json`; separate updated-validator and
application-read checks must also pass before activation, because the long-lived
conversion process loaded code before the final header-validation review fix.

One previously failed benchmark left a same-boot scheduler reservation. Its
incident-specific termination evidence, exact identities and allowed cleanup
delta are recorded in `compact-timestamps-incident-recovery-20261024.md`. General
startup recovery remains unchanged. Recovery is limited to the offline candidate
and requires continued canonical-lock custody; a failed postcheck disqualifies
the candidate. The original failed application job and all history are retained.

Retained backups deliberately continue consuming disk space. A smaller active
database is not a claim that all backup space was reclaimed.

## Conversion And Activation

All 7 mapping groups / 8249 rows converted. The non-provenance table inventory,
schema, SQLite integrity and foreign-key checks passed. Metadata bytes fell from
10167582720 to 21680128 (99.79% smaller); timestamp JSON bytes fell from
10142882946 to 7728576 (99.924% smaller). Offline copy/conversion/VACUUM took
1338.516 seconds, including reading/comparing all repeated legacy content.
This one-time maintenance duration is not video processing latency.

The patched semantic validator subsequently skipped/validated all 7 v2 groups,
and application reads loaded all 8249 rows successfully. Candidate SHA-256
before recovery: `4e314e000cfab4927d0eb8e4d9aa3c42abbddc44f18018a4fb8d142fe9df61bd`.
It remained byte-for-byte unchanged by that validation. See
`compact-metadata-application-validation-20261024.json`.

The incident-specific cleanup then succeeded with zero open leases, unchanged
application job history, unchanged unrelated scheduler rows, and preserved target
history. Receipt binds report SHA-256
`188029d3c10f6bb9fe5e3d15498fd3d8f4eaf8e16d9701f7ed2c8a49a1bec325` and
the pinned original telemetry. See `compact-timestamps-incident-execution-20261024.json`.

At 20:41:44 +08:00, while the same canonical lock remained held, the original was
renamed to `application.sqlite3.precompact-20261024` in its existing directory;
its zero-length WAL and SHM were retained under corresponding backup names.
The candidate was copied to the original active path, with matching SHA-256
`759c3e371dd580a4cfa9945350f17f192bf60f493f17acd9d3b46a95f0a5c3b8`, integrity/FKs
passing and zero open leases. Settings and object locations were unchanged.
The canonical lock was released afterward, and the server restarted successfully
as PID 71944 on port 8765. See `compact-timestamps-activation-20261024.txt`.

New ingestion can grow the active database normally. The 21.68 MB figure is the
verified immediately post-compaction size, before the fresh video reruns.

## Validation Status

- Full regression after compactor semantics and FFmpeg capture fixes: **2518
  passed, 35 skipped**, 2 dependency deprecation warnings, 405.14 seconds.
  Skips cover unconfigured PostgreSQL/Milvus/S3 and Windows symlink privilege.
- Independent compactor/codec review: 104 tests passed; media capture focused
  suite: 281 passed. Review findings are closed for those scopes.
- Original 33 vectors remain byte-for-byte identical in their table rows. After
  the first two live reruns the local vector store has 75 vectors; all 4 ready
  video partitions pass scoped self-vector search and integrity checks, with
  zero active jobs and zero open scheduler leases at the observation.
- After those two reruns, all 10617 mapping rows use v2; their JSON totals
  9941304 bytes and the active database is 27648000 bytes. New ingestion is
  using the repaired representation rather than recreating the original bloat.
- A live health check reports sqlite-vec, metadata, objects, VLM, embeddings and
  ASR available. Agent inference was not invoked in this storage-only check, so
  it remains explicitly unchecked rather than claimed healthy.

## First Live Reruns

| Stage (seconds) | Long, before | Long, compact | Short, before | Short, compact |
| --- | ---: | ---: | ---: | ---: |
| Preparation | 4.594 | 4.437 | 0.985 | 1.141 |
| Preprocessing | 128.125 | 8.672 | 10.094 | 2.297 |
| Captions | not reached | 26.891 | 39.047 | 27.250 |
| Transcription | not reached | 8.359 | 2.734 | 3.000 |
| Indexing | not reached | 2.203 | 1.375 | 1.735 |
| Server total | 132.979 | 52.196 | 56.419 | 36.836 |
| Result | DB lock failure | Publication failure | Publication failure | Ready |

Model times vary between requests. Nested DB/model subprocess timers overlap
these stages and must not be added to total elapsed. The long compact run no
longer failed at the database and completed every processing stage, but could
not publish: container duration is 62740 ms while primary-video mapping ends at
62700 ms. Read-only readiness inspection found only mapping_coverage_partial.
This is an independently exposed audio-tail/video-duration mismatch, not a
reason to relax coverage. A separate bounded correction and long rerun remain
pending. The failed run is retained, not represented as successful loading.

The short compact run reached ready with 21 evidence items and correct HTTP 206
media ranges. Video ID `acf345dfc3c84f99b00168260327e926`, job
`ac1f1982760045f5833d12590de89db8`. Its telemetry is in
`compact-timestamps-short-smoke-20261024.json`. First long rerun: video
`f87dbc0bf9ee4b979125dbcfd89bf964`, job `664b388e9f1e422eb5bfb6b1d3fb54e8`;
timings and failed outcome are in `compact-timestamps-live-benchmark-20261024.jsonl`.

## Successful Final Long Run

The separate duration correction now chooses primary video duration ticks/timebase
or positive video duration for new timelines while retaining whole-media resource
limits. Strict mapping coverage and historical revisions are unchanged. Missing
stream duration preserves the existing fallback. See the video-duration evidence
report for 26 new cases, 304 focused passing tests, and exact real-source PTS.
The 2518-test full run above preceded this bounded correction; the affected
media/preprocessing/ingestion/temporal areas were rerun afterward.

Server restarted at 20:53:49 +08:00, process 46004. Fresh long-video upload
`59acca52a17444d3bb5a3d71417f9aa5`, job `78ab74f1468a4c7f990651a574d3cad4`,
completed and reached **ready**, with 21 evidence items and valid HTTP 206 ranges.

| Final long-video measurement | Seconds |
| --- | ---: |
| Upload | 0.297 |
| Preparation | 5.187 |
| Preprocessing | 8.453 |
| Caption stage | 27.453 |
| Transcription | 9.625 |
| Indexing | 1.891 |
| Scheduler waiting / publication | 2.798 |
| Server analysis elapsed | 55.810 |
| Client upload through observed terminal | 56.657 |

Five concurrent VLM requests total 46.953 request-seconds; wall-clock caption
stage is 27.453 seconds. Two embedding calls total 0.579 seconds inside indexing.
Do not add nested request durations to stage totals. Original 128.125-second
preprocessing ended in a lock failure; final 8.453-second preprocessing completed.
The earlier failed total is not a baseline successful loading time.

Final vector verification found 96 persisted vectors, all 33 original vector
rows byte-identical, successful scoped self-vector searches for all 5 ready
videos, SQLite integrity OK, zero active jobs and zero unreleased leases. Failed
run staging vectors and their history remain retained; total vector count is not
the count of published evidence. See `compact-timestamps-final-vector-validation-20261024.json`.

Service remains available at `http://127.0.0.1:8765/`. All required maintenance,
benchmark and test sessions have finished; only the intended server stays running.
No source video or historical failed job was deleted or forced into ready status.
Backups remain available and were not automatically deleted.

Final read-only database check after all three new upload runs: 31944704 bytes,
12499 mapping rows, 11700765 JSON bytes, zero legacy mapping rows,
`integrity_check=ok`, and zero foreign-key issues. This includes the intentionally
retained failed first long rerun as well as the successful short/final long runs.

## Final Compatibility Check

Independent duration review found one new compatibility issue: the all-stream
resource check rejected a legitimate zero-length subtitle track. Seven additional
regressions include a generated video with a zero-duration mov_text cue. Before
fix: 3 failed, 30 passed. The duration parser now permits zero only when explicitly
requested for non-primary stream resource accounting; primary video duration
remains strictly positive and tick-only long audio still trips the resource limit.
The final media/duration/capture/quantization run passed **115 tests**, including
the real subtitle fixture; XML: `compact-timestamps-final-media-regression-20261024.xml`.

The application restarted with this final correction at 20:59:33 +08:00. Current
server PID is **51196**, port 8765, startup complete, zero active jobs. The final
long benchmark was before this auxiliary-only correction; no repeat model calls
were needed for the unchanged video/audio path. The targeted tests cover it.

Example of a retained observation artifact: an actual `objects/ingestion/*.json`
frame entry has `timestamp_ms: 0`, caption describing a plain blue background,
and empty `actions` / `objects` lists. This is traceable model-observation data,
not a numeric embedding. Metadata links it to evidence/source time, while the
corresponding numerical vectors live in the separate vector database.
Independent final duration review closed the auxiliary-stream finding after
33 dedicated tests passed, including the generated subtitle MP4; no remaining
concrete finding in that bounded review. All review workers have finished.
