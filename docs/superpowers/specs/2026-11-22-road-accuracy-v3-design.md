# Road detector v3: hard backgrounds and small people

The user authorized improving the weaknesses identified in v2: small pedestrian misses and increased false positives, while balancing inference speed. The existing server on port 12252 and visible PowerShell log viewer remain authorized. Routine implementation and experiment choices continue without another approval gate.

## Evidence and chosen approach

At 640 input, 61 of v2's 70 missed test pedestrians have box area below 32 squared pixels. At confidence 0.25, v2 gains 14 true positives but 46 false positives versus v1. Increasing input resolution alone previously gave only 0.31 percentage points of validation person AP50 for nearly twice the image processing time.

Prioritize training-data changes: mine difficult person-negative backgrounds from the original TRAIN split, review suspicious high-score examples without rewriting labels, and supplement training with separately sourced small pedestrians and fully annotated vehicles. VisDrone is the candidate supplemental source, subject to availability and annotation audit. Keep the two classes person=0/vehicle=1 and 640 inference initially. Higher-resolution fine-tuning is a bounded fallback after inspecting validation; larger architecture and multi-pass tiled inference would increase inference cost and are not the default.

## Data constraints

- Never add original MIO validation/test images, crops, pseudo-labels or selected examples to training. Preserve original held-out IDs/labels/pixel hashes.
- Do not relabel uncertain false positives as background. Review training examples and exclude ambiguous ones from added hard replay.
- VisDrone: person categories 1/2; vehicle 4/5/6/9. Exclude entire images with ignored regions (category 0), score=0 annotations, or category 11, so ignored annotations cannot silently become negatives. Retain source metadata and exclusion counts. Other known classes 3/7/8/10 are outside target classes.
- Use source-prefixed IDs and pixel hashes. Preserve official supplemental train/val/test-dev separation. Report filtered subset results separately; no claim to official full-dataset benchmark scores.
- Add at most 8,000 extra MIO training backgrounds, ranked by mined person confidence with deterministic ties; preserve v2 focused positives and all labels. Add at most 1,500 supplemental training images containing people and no more than 100 mapped targets per image, to bound memory and data imbalance.
- Existing test data has already been inspected; call it a regression set. Supplemental test-dev is held for evaluation after model/threshold selection.

## Training and model selection

Train from the saved v2 checkpoint using conservative AdamW, warmup_bias_lr=0, FP32, fixed seeds, and no increase in production inference resolution by default. Bound the first formal run to 12 epochs. Benchmark 16/32 batch on the mixed data, retain effective batch 64 where supported, and choose a safe configuration for RTX4090 24GB. Keep visible logs.

Track per-class validation metrics, retaining a pedestrian-oriented checkpoint in addition to the standard aggregate best. Final model/threshold choices use validation only. Select the highest person recall under v1 validation FP budget and no more than one percentage point precision loss; require person AP50 improvement, vehicle AP50 loss <=1 point and AP50-95 loss <=2 points. Target >=3 points person recall improvement. Report unmet targets honestly; do not replace the application automatically.

## Verification and delivery

### Evidence-driven cleaning adjustment (2026-11-22)

Mining found 646 original training background images with person predictions >=0.05. The top32 review shows many visibly present people/riders without target labels; the original source CSV for 00031180, 00013698 and 00012702 also lacks pedestrian annotations, so conversion did not drop those labels. 148 suspect images are already present among focus negatives. Exclude all 646 suspect IDs conservatively from both added replay and existing focus negatives; retain all labeled person positives. This is not a claim that all 646 are confirmed mislabeled, and no pseudo labels are created. Additional replay therefore uses only remaining low-score original train backgrounds. All original holdouts remain unchanged and carry their annotation limitations.

Test coordinate conversion, exclusion rules, split preservation, overlap rejection and deterministic selection. Verify actual GPU smoke training and predictions before the full run. Evaluate original MIO and supplemental filtered held-outs separately, with settings and timing scope explicit. Archive candidate weights, optimizer checkpoint, data manifests, scripts, selection record, predictions, metrics and logs; verify SHA256 and local CPU inference. Preserve v1/v2 and unrelated work.
