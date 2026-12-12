# Video timeline duration review - 2026-10-24

## Verdict

**Approved within the bounded duration scope: P2 closed.** The parent fixed the zero-duration auxiliary-stream rejection, and independent closure tests pass. The intended audio-tail correction, strict primary-video duration and PTS coverage, whole-media resource limits, and immutable existing-revision reuse remain intact. No remaining concrete regression was found in the reviewed fix. The original finding and pre-fix evidence are preserved below as history.

## Closure Verification - 2026-10-24

- The shared helper now has keyword-only allow_zero=False. Its default still rejects zero/nonpositive video duration; auxiliary mode permits zero but rejects negative durations/ticks, nonfinite values, invalid integers and invalid time bases. See [ffprobe_timestamps.py:330](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/media/ffprobe_timestamps.py:330).
- Only the application resource loop opts in, with allow_zero=stream is not video. The selected video and the core timeline probe retain the strict default. Positive auxiliary durations still contribute to the maximum resource duration, including tick-only audio. See [app/media.py:132](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/app/media.py:132) and [ffprobe_timestamps.py:427](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/media/ffprobe_timestamps.py:427).
- The seven added cases cover zero/N/A combinations, negative and NaN auxiliary metadata, and the real generated zero-duration subtitle MP4. All passed, including the original reproduction now accepting a 1000 ms video. See [test_video_timeline_duration.py:110](/E:/code/my/_code/xihevideo_causal_qa/tests/media/test_video_timeline_duration.py:110).
- Existing cases in the same file still reject invalid primary-video duration and long audio/container tails, enforce exact coverage against a genuine 40 ms gap, and retain old revisions without re-probing.

Independent closure command:

    $env:PYTHONDONTWRITEBYTECODE='1'
    & ./.venv/Scripts/python.exe -B -m pytest tests/media/test_video_timeline_duration.py -q --tb=short -p no:cacheprovider

**33 passed in 0.76 seconds, no skips.** No other tests were run for this closure. The parent reports the preceding red run as 3 failed, 30 passed; that red run was not independently rerun. The parent's separate 115-test run was still underway when closure was requested, so no result is claimed for it here.

Closure-reviewed SHA-256 hashes:

| File | SHA-256 |
| --- | --- |
| src/xihevideo_causal_qa/app/media.py | CC9EA304C171ACE77A61B8EA8F6DAE68A68A8633854B89F4E29714C64CFCFAB1 |
| src/xihevideo_causal_qa/media/ffprobe_timestamps.py | E9F03875AEDDBF7674ABE11821DCFF1CB0CD318A6A54032E64FD81073EE36667 |
| tests/media/test_video_timeline_duration.py | 03A30A9A732C72B47ED7497A65D07323240E2A1AB8ED90C04260FB003D16964A |

This closure edits only the review report. No source/test modifications, production database access, live service calls, restart, or full-suite run were performed. Approval is limited to the requested helper/resource-selection fix, not all container or multi-stream behavior.

## Scope

Read-only review of stream_duration_seconds and duration selection in MediaProcessor._probe and _parse_probe, plus their dedicated regression tests and immediate coverage/revision consumers. Existing unrelated dirty changes, including subprocess output polling and frame sampling defaults, were excluded. No source or test edits, live database access, service restart, migration, or activation was performed. Only this report was added.

## Original Finding - Closed, Preserved As History

### P2 (closed): Positive video-duration validation rejected legitimate zero-length auxiliary streams

The following reproduction, analysis and requested action describe the pre-fix code. The closure section above supersedes its open status.

Location: [app/media.py:131](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/app/media.py:131), lines 131-132; called helper [ffprobe_timestamps.py:334](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/media/ffprobe_timestamps.py:334), lines 334-338.

The resource-limit loop calls stream_duration_seconds(stream) on every stream with duration_ts, not just the selected timeline video. That helper requires a strictly positive duration. A valid auxiliary stream can have zero duration without making the primary video or whole media invalid. The new call therefore raises before the maximum resource duration or the valid primary video is considered.

**Independent reproduction:** generated a disposable MP4 with one second of 10 fps video and a zero-duration mov_text subtitle cue using local ffmpeg. ffmpeg exited successfully. ffprobe reported:

| Stream | Duration | Duration ticks | Time base | Frames |
| --- | --- | --- | --- | --- |
| MPEG-4 video | 1.000000 s | 10240 | 1/10240 | 10 |
| mov_text subtitle | 0.000000 s | 0 | 1/1000000 | 2 |
| Container | 1.000000 s | n/a | n/a | n/a |

MediaProcessor(Settings()).probe(source) raised MediaError("invalid_metadata"). The old resource calculation accepts these numeric durations, takes max(1, 0, 1) == 1, and contains no strictly positive validation of the auxiliary stream. Attribution is therefore to the newly added helper call, not an existing stream-selection issue. The temporary source was automatically removed; no production media was used.

The reproduction supplied this SRT through stdin to ffmpeg, alongside a one-second testsrc2 video, with explicit video/subtitle mapping, MPEG-4 video and mov_text subtitle encoding:

    1
    00:00:00,000 --> 00:00:00,000
    zero duration

**Action:** keep strict positive validation for the selected video timeline, but use resource-duration parsing that accepts finite zero-length non-primary streams while still rejecting malformed/negative values and counting positive tick-only audio or other auxiliary durations. Do not simply drop auxiliary duration_ts from the limit check. Add a focused regression for a positive video plus a zero-length subtitle stream, alongside the existing tick-only long-audio rejection test.

## Verified Behavior

- **Audio-tail correction:** the shared helper uses positive duration_ts * time_base in preference to duration text; it does not add start_pts. Missing/null/N/A stream durations retain the existing caller-specific fallback. Invalid primary-video metadata fails closed. The core parser preserves input stream order and selects the parsed timeline-video position before reading its raw duration.
- **Strict coverage retained:** the new tests publish exact 62700 ms coverage but reject an endpoint 40 ms short with mapping_coverage_partial. Existing duration-quantization tests also pass. Mapping validation, source PTS and the publication coverage gate were not changed by this patch. See [test_video_timeline_duration.py:110](/E:/code/my/_code/xihevideo_causal_qa/tests/media/test_video_timeline_duration.py:110) and [revision_service.py:678](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/services/revision_service.py:678).
- **Whole-media resource limits retained:** the application still takes the maximum advertised stream/container duration independently of the chosen timeline duration, including positive tick-only audio durations. Tests reject 3600-second audio/container tails when video is one second and the limit is 60 seconds. No duration-limit bypass was established. See [app/media.py:126](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/app/media.py:126) and [test_video_timeline_duration.py:89](/E:/code/my/_code/xihevideo_causal_qa/tests/media/test_video_timeline_duration.py:89).
- **Old revisions remain immutable:** the source identity lookup returns before probing or insertion. The regression test creates the former 62740 ms revision, changes probe metadata, then verifies identical stored revision/duration and one probe total. Matching or unavailable stream duration retains the tested fingerprint. See [revision_service.py:245](/E:/code/my/_code/xihevideo_causal_qa/src/xihevideo_causal_qa/services/revision_service.py:245) and [test_video_timeline_duration.py:172](/E:/code/my/_code/xihevideo_causal_qa/tests/media/test_video_timeline_duration.py:172).
- **Generated-media integration:** the test with a one-second video and longer audio passed, including ten packet timestamps, an exact 1000 ms terminal boundary, and publication in an isolated in-memory repository.

## Initial Independent Verification (Pre-Fix)

    $env:PYTHONDONTWRITEBYTECODE='1'
    & ./.venv/Scripts/python.exe -B -m pytest tests/media/test_video_timeline_duration.py tests/media/test_ffprobe_timestamps.py tests/media/test_mapping_duration_quantization.py tests/app/test_media.py -q --tb=short -p no:cacheprovider

**102 passed in 4.46 seconds**, no skips. This run included locally generated media and disposable test/in-memory databases, not live services or production storage. The separate auxiliary-subtitle reproduction above exposes a case not covered by those passing tests. No full-suite rerun or additional broad test run was performed.

Reviewed file hashes were unchanged between initial inspection and final report preparation:

| File | SHA-256 |
| --- | --- |
| src/xihevideo_causal_qa/app/media.py | 8BC0CD0E5121C44BBE846B565F39DD72483E0F810823A14FCD0A08059CE9063F |
| src/xihevideo_causal_qa/media/ffprobe_timestamps.py | 2312E2138B9AB072C643A93A885183C6C46BD402E339206DA839B371A8E1E214 |
| tests/media/test_video_timeline_duration.py | 00F0006A32A5F7DA6259E2F1C0E2106A0F53936F128B4B5ED24AE313E9C3673F |

## Reported External Evidence And Limits

The parent reports that the corrected server on port 46004 completed the real long file as ready in **55.810 seconds**, with **21 evidence items**. Parent verification reports **96 total vectors**, all **33 originals preserved**, **5 ready searches passing**, and **0 jobs/leases**. These live results were not rerun or independently inspected by this reviewer. They support the intended source-specific correction but do not exercise the auxiliary-stream regression.

The worker report records **304 focused tests passing**; the parent reports **2518 passed, 35 skipped** for the full suite before this duration change. Neither is represented here as a reviewer-run post-change full suite.

Review stops at the requested duration helper and selection changes. It does not certify all media containers, arbitrary multi-stream arrangements, or broader pre-existing media parsing behavior. Existing dirty work was preserved. The isolated P2 compatibility finding is now closed with the independent evidence above; the bounded review has no remaining actionable finding. The reported live run predates this auxiliary-stream follow-up and was not repeated for closure.
