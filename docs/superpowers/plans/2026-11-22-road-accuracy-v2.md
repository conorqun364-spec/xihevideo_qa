# Road accuracy v2 implementation plan

**Goal:** Improve pedestrian detection with bounded inference cost and comparable evidence.

**Architecture:** Add a dataset preparation module preserving the original holdouts and a controlled fine-tuning preset in the standalone trainer. Run baseline, candidate and final holdout comparisons on the existing GPU server, then archive verified results locally.

**Tech Stack:** Python 3.11, Pillow, pytest, Ultralytics 8.4.0, Torch 2.5.1.

## Constraints

- Classes: person=0, vehicle=1; preserve all relevant labels.
- Reuse the original validation/test splits without ID or decoded-pixel leakage.
- Keep original weights and all unrelated working changes.
- No additional paid resources, new external datasets or online model replacement.

## Tasks

- [x] Add failing dataset tests: original holdouts unchanged, new person images included, held-out duplicate pixels excluded, non-person sample cap deterministic, invalid labels fail atomically, source annotation identity checked.
- [x] Implement `prepare_person_focus(base, images, annotations, output, vehicle_images=6000, seed=42)` in `src/xihevideo_causal_qa/road_training/person_focus.py`; publish a normal dataset accepted by existing `validate_dataset` and a provenance report. Expose `prepare-person-focus` in `cli.py`.
- [x] Add failing standalone tests for the `person-focus` preset and incorrect preset rejection. Add `--preset person-focus`; explicitly set AdamW, lr0=0.00015, lrf=0.1, cos_lr=True, warmup_epochs=1, warmup_bias_lr=0, mosaic=0.25, close_mosaic=min(4,epochs), scale=0.2, translate=0.05. Default remains unchanged.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/road_training -q`; verify actual GPU smoke training before the bounded formal run.
- [x] Prepare remote focused dataset, retain original splits, fine-tune from v1 at 640 for 12 epochs, patience=4, AMP disabled. Migrated to server port 12252, resumed epoch 2 with measured batch=32/workers=4 and effective batch 64; retained the original checkpoint before resuming.
- [x] Compare validation results with identical 0.25 evaluation settings; record that the precision gate failed. Select person=0.35/vehicle=0.25 on validation only under the existing precision-loss limit; freeze the profile before final test. Preserve both raw and calibrated comparisons. Final gains are small, so retain v1 as the current version and v2 as a candidate.
- [x] Download new weights, resumable checkpoint, reports, source and metadata; verify archive and 91 source-file hashes plus actual local CPU inference. Record measured results and limitations in reports/road-accuracy-v2-results-20261122.md.

Review: source dataset selection may change class prior; vehicle retention must be measured. Pixel exclusion cannot rule out same-scene near duplicates. Full-image data stays on the existing server; local download contains model and reproducibility records.
