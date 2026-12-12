# Video timeline duration correction - 2026-10-24

## Diagnosis

Read-only ffprobe inspection of `C:/Users/hl/Documents/WXWork/1688854850727613/Cache/Video/2026-07/video.mp4` confirmed:

| Component | Time base | Duration ticks | Duration |
| --- | --- | --- | --- |
| Primary H.264 video | 1/15360 | 963072 | 62.700000 s |
| AAC audio | 1/44100 | 2766834 | 62.740000 s |
| Container | n/a | n/a | 62.740000 s |

Both streams begin at zero. The video has 1881 frames; its final frame begins at `188000/3 ms`, and its proved terminal boundary is exactly `62700 ms`. The extra 40 ms belongs to audio/container duration, not missing video evidence.

`MediaProcessor._probe` previously selected the longest stream/container duration. `probe_media` selected format duration; `RevisionService.create_or_get_source_revision` converted that duration to integer milliseconds for the revision. `source_mapping` independently consumes `v:0` packets and preserves their rational source PTS. `MediaRevisionRecord` stores the probe duration rather than deriving a new endpoint. Consequently, both application and revision metadata required 62740 ms of video coverage, and exact publication correctly reported `mapping_coverage_partial`.

## Bounded correction

- A shared `stream_duration_seconds` parser selects positive video `duration_ts * time_base`, then positive video duration text when ticks are absent. Missing/null/`N/A` stream metadata preserves the existing fallback; malformed, nonpositive, and nonfinite stream metadata fails closed. No missing duration is replaced with zero.
- Both application and revision probes use this video duration for new timeline metadata. Source start PTS is not added to the duration. Packet PTS, mapping validation, and coverage thresholds are unchanged.
- Application resource limits remain independent: the maximum advertised stream/container duration is still checked against `max_duration_seconds`, including audio durations reported only as ticks. A short video cannot bypass a large audio/container tail.
- `MediaProbe`, `MediaStream`, and fingerprint serialization retain their existing structure. Matching or absent stream durations preserve existing fingerprints; a corrected duration for new sources intentionally changes the fingerprint input.
- Existing source revisions still return without re-probing or rewriting. Failed historical records remain immutable.

## Verification

- Initial regressions: **17 failed, 6 passed**, including a generated MP4 with a longer audio tail. After the selector change, the initial focused run was **99 passed**.
- Additional resource-bound regression exposed tick-only audio duration being ignored: **1 failed, 25 passed**. Including that duration in the resource check produced **26 passed**.
- Tests cover duration precedence, missing metadata fallback, invalid metadata rejection, precision/nonzero origin, fingerprint compatibility, immutable existing revisions, generated real-media publication, and rejection of a genuine 40 ms video gap.

Final focused command:

```powershell
.venv/Scripts/python.exe -m pytest tests/media tests/app/test_media.py tests/app/test_media_process_output.py tests/preprocessing tests/app/test_ingestion.py tests/app/test_query_temporal_frames.py tests/app/test_temporal_localization_accuracy.py -q --tb=short
```

Result: **304 passed in 80.23 s**. Scoped production `git diff --check` passed. No full-suite rerun.

An independent check read the actual WXWork source, created a fresh revision in SQLite `:memory:`, built and persisted its packet-derived mapping there, and called the unchanged `publish_if_ready`:

```json
{
  "app_duration_ms": 62700,
  "revision_duration_ms": 62700,
  "source_timebase": "1/15360",
  "source_origin_ms": "0",
  "packet_count": 1881,
  "mapping_rows": 1882,
  "last_frame_ms": "188000/3",
  "exact_endpoint_ms": "62700",
  "boundary_pts": 963072,
  "coverage_complete": true,
  "published_in_memory": true,
  "failure_reasons": [],
  "live_database_accessed": false
}
```

This proves exact revision publication for the real source, not a live VLM/ASR/indexing run. Parent owns final end-to-end verification using a fresh upload and a process that has loaded the corrected code. Retrying the old source identity retains its original 62740 ms revision.

## Changed paths and exclusions

- `src/xihevideo_causal_qa/app/media.py`
- `src/xihevideo_causal_qa/media/ffprobe_timestamps.py`
- `tests/media/test_video_timeline_duration.py` (new)
- `reports/compact-timestamps-video-duration-20261024.md` (new)

Preserved all prior edits, including fstat polling. No core mapping, timeline, fingerprint serializer, revision-service, API, storage codec, or historical-data changes. No live database/server access, model calls, restart, or commit.
