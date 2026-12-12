# Road accuracy v3 implementation plan

**Goal:** Improve small-person recall without repeating v2's false-positive increase, and deliver measured, reproducible model artifacts.

**Architecture:** New data preparation helpers create a filtered supplemental dataset and combine train-only hard backgrounds with the existing focused dataset. Experiment scripts mine errors, train, retain per-class checkpoints, freeze validation-selected thresholds, evaluate and back up results.

**Tech Stack:** Python 3.11, Pillow, pytest, Ultralytics 8.4.0, Torch 2.5.1, RTX4090 24GB.

## Global constraints

Use person=0/vehicle=1. Preserve original MIO holdouts. No uncertain relabeling. No test-driven training or threshold selection. Keep the original versions and unrelated uncommitted files. Code is added in this existing authorized codex branch; experiment outputs use new directories. No commits, deployment, server shutdown or additional paid resources are required. Follow the source filtering and training limits in the design.

## Task 1 — auditable data preparation

Files: `src/xihevideo_causal_qa/road_training/refinement_data.py`, `tests/road_training/test_refinement_data.py`.

- [x] Add failing tests, then implement `prepare_visdrone(raw_root: Path, output: Path) -> Path`. Input folders are VisDrone2019-DET-train/val/test-dev with images and annotations. Return an existing-validator-compatible dataset with prefixes, safe clipped boxes, ignore-image exclusion, source provenance, source groups and hashes. Reject invalid categories/columns/non-finite boxes, input-tree output locations and overwrites. Write an exclusion audit.
- [x] Add failing tests, then implement `prepare_refinement(base: Path, focus: Path, mining: Path, output: Path, *, extra_backgrounds: int = 8000, external: Path | None = None, external_train_limit: int = 1500, excluded_ids: tuple[str, ...] = (), seed: int = 42) -> Path`. Mining is JSONL with unique original TRAIN IDs and numeric finite `score` in [0,1]. Reject held-out/unknown IDs; rank non-person backgrounds not already in focus by descending score then seeded hash. Ignore known rider categories bicycle/motorcycle/non-motorized_vehicle for added replay. Copy all labels; no pseudo-label generation. Supplemental training selection requires a person and <=100 targets. Use only its TRAIN split. Reject cross-source holdout pixel collisions rather than leaking them. Preserve MIO val/test records byte-for-byte in semantic content and order.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/road_training/test_refinement_data.py -q`, then the road-training suite; independent review before remote use.

## Task 2 — source audit and error mining

- [x] Download official-Ultralytics-distributed VisDrone archives with host TLS checks, retained URL/hash metadata and safe extraction; check available space and annotation exclusions.
- [x] Mine v2 predictions only on eligible original MIO train backgrounds. Log progress to the existing visible activity log. Save scores/predictions and inspect representative high-confidence ambiguous examples.
- [x] Prepare datasets using Task 1 helpers. Record exact counts and held-out hash equality. Retain filtered supplemental validation/test for separate evaluation.

## Task 3 — bounded training and selection

- [x] Run mixed-batch memory/speed probes and GPU smoke training; verify optimizer settings, finite losses and actual class mapping.
- [x] Train up to 12 epochs with the selected safe batch. Save every epoch, standard best, and pedestrian-oriented candidate; log per-class validation metrics.
- [x] Evaluate candidate(s) and references with matching settings on validation. Freeze operating thresholds under the v1 FP budget and selection criteria in the design before running final tests.
- [x] Run MIO regression and new filtered supplemental held-out comparison. Report AP, precision/recall, small-object errors, FP count and inference timing; preserve unsuccessful trials.

## Task 4 — delivery

- [x] Archive weights, configs, selection, source/data provenance and evaluation outputs. Download, verify archive and file hashes, load and infer locally.
- [x] Write a report with actual gains/tradeoffs and limits, update this ledger and the visible terminal, and link local artifacts.

## Verified progress — 2026-11-22

- Task 1 implementation and independent review completed. Final road-training suite: **105 passed**, zero failures/errors. Interrupted-evaluation recovery and invalid-geometry regressions were verified before use.
- All three VisDrone archives downloaded, with source URLs and SHA-256 retained. Filtering produced 3,451/197/994 train/val/test-dev images. Final mixed training data contains 19,047 images, 26,547 person objects and 92,228 vehicle objects.
- Training-only mining completed: all 646 suspicious IDs are absent from final training data, including 148 removed focused negatives. Added 8,000 original training backgrounds and 1,500 external training images; MIO holdout records, lists and full file/pixel/label checks passed.
- Evaluation retains validation-only frozen selection, verifies cached evaluation identities and preserves incomplete files before retrying.
- Completed 12 epochs with batch32 on RTX4090. CSV cumulative training time: 1,739.65 seconds. Selection froze last.pt at person threshold 0.405013144 and vehicle threshold 0.25 before final tests. Validation recall improved by 2.56 percentage points vs v1, below the required 3 points; the candidate is not approved for automatic deployment.
- Final MIO regression vs delivered v2: person TP 166→168, FN 70→68, FP 76→65, AP50 71.92%→73.29%. Filtered VisDrone person AP50 improved 2.03%→13.42%, but recall remains only 4.48% at the frozen operating threshold.
- The external evaluation encountered 22 finite inverted low-confidence boxes. Native inference reproduced them. The repaired adapter retains raw geometry and counts them as zero-IoU unmatched predictions; no test-based model/threshold reselection occurred. Selection SHA256 stayed 75476c7d03a8341f10e0983a2ac50d73a43f5a3211352619ea189a526711100a.
- Downloaded the 210,174,081-byte archive; SHA256 d6ad4579854fe86db498b9908da01222a12cfc76a91ec4d850779b04a74f0aa6. All 142 source-file hashes passed. Local CPU loaded selected/best/last, ran the delivered predictor on fixed samples, and verified the epoch11 optimizer/EMA resume checkpoint.
- Results and limits are recorded in reports/road-accuracy-v3-results-20261122.md. Existing v1/v2 hashes are unchanged. Training/evaluation processes have finished; the server remains running and the application model has not been switched.
