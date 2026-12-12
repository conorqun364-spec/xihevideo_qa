# Full video sampling repair

**Goal:** Restore visual evidence throughout the user's 69.933-second video and prevent CurveStream from deleting earlier accepted frames.

**Approved approach:** Use the existing `fps_change` strategy at 3 FPS for the running application and reanalyse the existing video. Repair CurveStream separately so its bounded history is not its final output, and spread any final budget across time. Adaptive selection remains sparse; full source sampling is provided by `fps_change`.

**Constraints:** Preserve current working changes, original uploads, query history, PTS, immutable evidence identities and honest partial semantic coverage. Do not change question-answering contracts or claim every source frame was interpreted. Use real local FFmpeg and the configured model services for final validation.

- [x] Reproduce the defect in `tests/frames/test_curvestream_strategy.py`: more accepted frames than queue capacity must retain the beginning; budgeted irregular timestamps must include beginning/middle/end; minimum spacing applies across the entire result; legacy strategy fingerprints must differ.
- [x] In `providers/curvestream_sampler.py`, retain accepted decisions after history eviction. Apply spacing globally, then a deterministic temporal budget with endpoints for limits >= 2 and earliest frame for limit 1. Bump the profile and strategy versions to invalidate old checkpoints and selection identities.
- [x] Add a real-media integration test in `tests/app/test_ingestion.py` for reanalysis of an existing adaptive index using `fps_change`; validate source identity, earliest/latest visual evidence, persisted rows and active vector generation. Run focused frame/preprocessing/ingestion checks.
- [x] Fix the reproduced reanalysis policy foreign-key failure: register the new immutable processing policy when `RevisionService` reuses a source, using an owned repository transaction. Verify source identity is unchanged and conflicting snapshot IDs roll back cleanly.
- [x] Fix publication after historical QA: validate runtime observations against their canonical immutable ArtifactRef and full source scope; retain scope, deletion and metadata checks and explicit source roots for other artifact kinds. Preserve old observation IDs and deterministic replay. Exercise valid evidence/facade references and tampered/malformed metadata.
- [x] Change `data/start-compact-validation.ps1` to select `fps_change`; document the full-span and adaptive modes in README. Preserve live records with a read-only snapshot before reanalysis, and restart only this application's idle listener.
- [x] Reanalyse video `6386efa033a84b01827898a635aa7097`. Verify expected 210 source samples from 0 to 69667 ms, no 36-second opening gap, PTS-bound thumbnails, published vector index and preserved historical questions. Ask `执绋礼出现在什么时候？` again and verify actual answer/citations without asserting an exact onset from sparse frames.
- [x] Review the scoped diff, run relevant regression tests, and save concrete verification results in `reports/full-video-sampling-repair-20261025.md`.

Commands: `.venv/Scripts/python.exe -m pytest tests/frames tests/preprocessing tests/app/test_ingestion.py -q --tb=short`; additional affected ingestion/publication tests as indicated by failures. Local API: `http://127.0.0.1:8765`.
