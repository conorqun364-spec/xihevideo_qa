# FFmpeg output capture fix evidence - 2026-10-24

## Cause and bounded reproduction

The intermittent `test_real_h264_source_keeps_three_second_transition_in_bounded_representatives` failure (`temporal frame has no proved source PTS duration`) came from corrupted FFmpeg `showinfo` capture. On Windows, parent `.tell()` polling on output handles inherited by a writing subprocess can disturb their shared file offsets. The vulnerable polling existed in HEAD before the compact timestamp and duration-rounding work.

- The fixture contains 60 frames at 10 FPS, time base `1/10240`, PTS `0..60416` in steps of `1024`, and positive packet durations of `1024`. Both its terminal endpoint and stored duration are `6000 ms`.
- Its mapping is packet-derived through `source_mapping()`, not hardcoded. Compact storage round-trips the exact mapping rows. This was not a codec or endpoint-rounding regression.
- A bounded 32-decode reproduction observed one run with 60 PNGs but only 59 parsed `showinfo` entries: frame 31's record was missing, with a duplicated prefix before frame 32.
- A controlled comparison at 1 ms polling observed corrupted logs in **4/16 `.tell()` runs versus 0/16 `os.fstat()` runs**. These finite runs support the identified mechanism; they are not a general reliability benchmark.

## Minimal change and regression evidence

Both runners now measure `os.fstat(handle.fileno()).st_size` without seeking during child output. Existing post-exit reads, limits, timeout/cancellation cleanup, and strict PTS validation remain intact.

Six new tests use real Python subprocesses: two reject parent seek/tell/read while the child is alive and verify captured output; four independently extend stdout/stderr beyond each runner's limit while leaving the shared offset at zero, then verify rejection and child cleanup.

```powershell
.venv/Scripts/python.exe -m pytest tests/app/test_media_process_output.py -q --tb=short
```

- Before the production fix: **6 failed in 15.37 s**. Both ownership tests caught active-child `.tell()`; all four size tests reached timeout instead of the output-limit error.
- After the fix: **6 passed in 1.38 s**.

```powershell
.venv/Scripts/python.exe -m pytest tests/app/test_media_process_output.py tests/app/test_media.py tests/media tests/preprocessing tests/app/test_ingestion.py tests/app/test_query_temporal_frames.py tests/app/test_temporal_localization_accuracy.py tests/app/test_analysis_diagnostics.py -q --tb=short
```

Focused integration result: **281 passed in 96.95 s**, with one dependency deprecation warning from Starlette's HTTPX test client. Scoped production `git diff --check` passed. No further broad tests were run; the final full regression is parent-owned.

## Scope

Changed by this fix:

- `src/xihevideo_causal_qa/app/preprocessing_adapter.py`: `os` import, size-only polling, explanatory comment.
- `src/xihevideo_causal_qa/app/media.py`: the same minimal polling change.
- `tests/app/test_media_process_output.py`: six new regressions.
- `reports/compact-timestamps-media-capture-20261024.md`: this evidence record.

All preexisting edits were preserved. No runner refactor, query application or fixture change, PTS relaxation, storage codec change, live database access, model execution, service restart, or commit was performed for this fix.
