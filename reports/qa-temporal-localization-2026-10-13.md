# First-occurrence localization repair, 2026-10-13

## Reproduction and cause

- Source: `live-audio-video.mp4`, video ID `3f8c54e8ff574a5c8beb5e3a75838a6d`, SHA-256 `6aaf6fdf5ee199d6991107f5410362e0ea104817eefd198e3f9a1945fedb6160`, 6000 ms at 10 fps.
- The original source frame at 2900 ms shows a green square; the 3000 ms frame first shows the red square. The sampled ingestion evidence contained only 0, 2000 and 4000 ms visual frames. An earlier saved answer incorrectly presented the 4000-4100 ms observation as approximately 4-5 seconds and did not inspect the gap before 4000 ms.
- The old workflow stopped after a verified 4000 ms candidate and invoked query-time source refinement only when verification failed. For a first-occurrence question, positive evidence at 4000 ms does not prove there was no earlier occurrence.
- A real model call returned three captions for two submitted frames, with timestamps `[0, 3000, 3000]`. Strict caption validation rejected it. The bounded fallback now retries malformed multi-frame caption batches one frame at a time and retains both the failed batch response and validated retry responses in query evidence. Invalid individual responses still fail closed.

## Repair

- Short temporal questions scan a bounded original-source window before localization. The 6-second source produces 60 decoded, PTS-audited frames and two exact-content representatives at 0 and 3000 ms. Decoding is capped at 240 frames and model images at 32; omitted frames or incomplete timing prevent a first-occurrence proof.
- First-occurrence candidates are checked in source-time order. Verification inspects the target image and all preceding distinct source images. Only an explicit model confirmation that earlier targets are absent, backed by complete source-frame coverage and the adjacent preceding PTS, permits first-visible wording. Otherwise the answer states only the earliest verified observation and marks the boundary unverified.
- A verified image is cited at its actual 100 ms observation interval rather than widened to a whole second. Query-scoped evidence and its PTS audit are included in the immutable replay manifest; historical answers remain unchanged.
- The status panel now distinguishes configured, checking, and independently checked provider availability. Configured does not mean a model was loaded or an inference succeeded; Milvus being unchecked in the original screenshot did not explain the 4-second localization error.

## Same-source comparison

The isolated XiHeRAG run used the same video checksum. It indexed frames at 500, 1500, 2500, 3500, 4500 and 5500 ms, skipping the 3000 ms boundary. Its forced second-level retrieval proposed 3500 ms as an unverified anchor, but VLM validation returned HTTP 503 (and image reranking HTTP 400). Its final response was `根据当前视频内容无法确认。` with no citation. This run does not establish an accurate XiHeRAG answer or prove its first-occurrence algorithm is better. See `data/xiherag-same-video-20261013/comparison-report.md` for the isolated trace.

## Live verification

The repaired app was restarted at `http://127.0.0.1:8765/` and queried against the original ready video:

| Question | Query ID | Result | Citation | Elapsed | Refinement | VLM |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `什么时候出现了第一个红色方块` | `b0365b5c3c9d440c86c3c910aeb7c8ad` | First visible at 3.0 s, preceding 2.9 s absent | 3000-3100 ms | 29.4 s | 5.5 s | 24.4 s |
| `现在红色方块第一次是什么时候出现的？` | `12f755cf403a4f4390274140d2f7e319` | Same answer | 3000-3100 ms | 153.6 s | 91.7 s | 60.6 s |

The second run shows significant latency variance. The refinement total includes media checksum/probe/decode and evidence work, while `model.vlm` is counted separately and overlaps the refinement/workflow timers; these durations must not be added together. The existing telemetry does not distinguish which non-model refinement substep caused the 91.7-second run, so attributing it solely to disk or FFmpeg would be speculative.

The browser smoke test passed on desktop and mobile, with no console errors. Its 3-second citation was clicked in a real browser: the video player reached `currentTime=3`, `readyState=4`. Live provider check eventually reported VLM and agent inference available, Milvus available, and embedding/ASR inference not checked. The screenshot's initial `configured`/`未检查` labels represent a cached state, not missing source media.

## Tests and limits

- Full Python suite before the final malformed-batch fallback: 2056 passed, 35 skipped (optional Postgres/Milvus/S3 and platform-dependent cases).
- Focused temporal/query suite after the fallback: 47 passed; invalid single-frame retry test passed independently. Frontend Node suite: 41 passed. Live browser smoke and mocked health-panel smoke passed.
- First-occurrence certification is bounded to a source window of at most 12 seconds, at most 240 decoded frames and 32 distinct images. Longer or visually dense videos must keep coverage gaps and must not claim a proven first boundary without additional source coverage.
- The reported boundary is frame-limited: absent at 2.9 seconds and visible at 3.0 seconds. The precise transition instant between those frames is not known.
