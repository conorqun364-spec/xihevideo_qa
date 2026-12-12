# Road accuracy v3 independent code review

Date: 2026-11-22. Scope: Task 1 in `docs/superpowers/plans/2026-11-22-road-accuracy-v3.md`, the corresponding design, the data implementation report, and the complete new `refinement_data.py`, `test_refinement_data.py`, `selection.py`, and `test_selection.py`. The shared validator, publication helper, evaluator, and evaluation runtime were inspected as dependencies. No source or test files were changed, no commit was created, and no remote training was started by this review.

## Conclusion

**Specification review: pass for the reviewed helpers, including the authorized conservative exclusion correction. Quality review: no remaining P1/P2 findings in the reviewed helpers, the three experiment scripts, or the narrow runtime inverted-box correction verified below.** The code is suitable for the real-data preparation and experiment checks in the plan. This conclusion does not certify real VisDrone archive compatibility, the exact real-data removal count, GPU/runtime behavior, model improvement, or final checkpoint selection. Those require their own recorded artifacts.

The review initially found an integration mismatch with the newly observed missing MIO pedestrian annotations: `excluded_ids` affected only added replay, while an already-focused suspicious background remained in training. The implementer corrected this during review. The final reviewed version removes excluded focus training backgrounds, refuses unknown/held-out exclusions, protects existing focused person annotations, and reports the removed IDs/count in both audit files. No remaining important defect was found in that correction.

## Data preparation findings

- `prepare_visdrone` implements the specified category mapping and whole-image exclusion for category 0, category 11, or score 0. It checks every annotation row even after an exclusion reason appears, rejects non-finite coordinate arithmetic, clips mapped boxes, and excludes a complete image when a mapped target has no visible area. It retains all mapped labels and records source annotations, file hashes, decoded pixel hashes, exclusion reasons, and official split identity.
- Supplemental IDs have a source prefix. The exact supported DET filename pattern produces a clip key without a split suffix; all other names use image identity. The existing validator rejects retained cross-split clip/pixel collisions. This is a conservative filename/pixel check, not evidence of cross-camera independence. Actual archive filename and split checks remain part of the real preparation run.
- `prepare_refinement` validates all supplied datasets, checks original/focus held-out records and order, and rejects changes to shared original records. Mining accepts unique original train IDs with finite numeric scores in [0,1]; invalid or held-out IDs cannot reach ranking. Replay selection excludes people, reviewed exclusions, rider categories, and already-focused members, and ranks score ties deterministically. It copies existing labels and does not create pseudo-labels.
- External additions use the external train split only, require a person target, and permit at most 100 mapped targets per image. Image limits are bounded at 8,000 extra backgrounds and 1,500 external training images. Cross-source pixel collisions are rejected whenever either source record is held out, including external holdouts against MIO train. The final staged validator provides another overlap check.
- The final exclusion correction checks both `source_classes['pedestrian']` and actual YOLO class-0 labels before removing a focused record. The exclusion set is applied before replay admission and when constructing focused training entries. Consequently an excluded background cannot be removed and then reintroduced by its mining score. Other focus records and held-out records retain their content and order. The original input datasets are read-only in this workflow.
- Output paths overlapping inputs in either direction are rejected, including resolved ancestor locations. Existing or symlink destinations are rejected. Both helpers stage and validate their complete dataset before the shared atomic no-replace publication helper. The Linux helper fails closed if `renameat2` support is unavailable. This review did not independently execute its Linux branch.

## Threshold-selection findings

`person_operating_points` matches `evaluation.score_detections` for the person operating metrics: descending confidence, image-ID tie order, stable within-image detection order, confidence-inclusive thresholds, greedy one-to-one matching, first unmatched target on equal IoU, and the same 1e-12 IoU tolerance at 0.5. Equal-score detections are accumulated together, so the helper cannot gain recall by selecting only part of a confidence tie. Zero-area predictions remain false positives.

`select_person_threshold` rejects a non-validation split and selects maximum recall only among rows with FP no greater than the baseline and precision no more than one percentage point below it. When no point satisfies those gates it returns `None`; it does not relax the budget. Precision and threshold break equal-recall ties deterministically.

The helper deliberately implements an operating-point gate. The experiment caller must still use the same validation population and prediction protocol for the v1 baseline/candidate, freeze the selected threshold before test evaluation, and separately enforce the design's person AP50 and vehicle AP50/AP50-95 gates. The design's 3-point recall target is not implemented as a hard rejection inside this threshold helper. That is consistent with its limited role; a passing threshold alone is not a complete model-selection pass.

## Independent verification

The already-reported focused/full test runs were not repeated without a new reason. Their reported counts are implementation evidence, not independent runs by this reviewer: initial data tests 26, full road suite 90, post-correction data tests 30, and the parent's reported selection/evaluation checks 13. The added correction tests were inspected for retained input files, removed output files, prevention of re-addition, and protected unknown/holdout/person IDs.

Two additional, deterministic probes targeted the review's remaining questions:

1. A seeded randomized comparison generated 200 valid detection cases containing equal confidence scores, duplicate/overlapping targets, duplicate detections, zero-area boxes, both classes, and confidence values 0 and 1. **All 960 generated operating points exactly matched the existing evaluator's TP, FP, FN, precision, and recall. All 200 selected points remained within the baseline FP and precision budgets when re-evaluated.**
2. A temporary on-disk fixture built 240 original/focused records and designated 148 focused train images as person-unannotated backgrounds. All 148 received high mining scores and appeared in `excluded_ids`. **The final output contained 92 records; all 148 exclusions were absent and none was re-added. Both audit files reported exactly 148 removals. Validation/test image-list bytes were identical, and hashes of every file in both input datasets were unchanged.** This demonstrates the requested bulk-removal behavior, not the identity or annotation quality of the real 148 images.

The probes ran in temporary directories or memory and left no source/test changes. One initial probe invocation failed at Python parsing because of command string escaping; the corrected invocation completed with all assertions above.

## Real-data evidence still required

- Verify the actual VisDrone conversion's counts, exclusions, filename grouping, class presence, and successful final validator result; synthetic fixtures do not prove a particular downloaded archive is compatible.
- Verify the real exclusion list against the final MIO/focus manifests and the resulting `removed_focus_background_ids`/count. The parent reported 646 suspicious original-train images including 148 focused backgrounds; this reviewer has not inspected those real records or the final real-data audit.
- Retain exact held-out file/record equality and report filtered supplemental results separately. Preserve the distinction between annotation-relative FP budgets and the newly observed possibility of unannotated people in MIO; excluding suspicious training images does not repair evaluation annotations.

## Reviewed source fingerprints

| File | SHA-256 |
| --- | --- |
| `src/xihevideo_causal_qa/road_training/refinement_data.py` | `099dee2867fa487afa05266f3bc20523f1c77cf74222cf7a5b75bdb6d083f901` |
| `tests/road_training/test_refinement_data.py` | `19e4f63bfd079640c77b45f18fe2254eaa1f39a0cd1bcbfc320a262e5fb56b69` |
| `src/xihevideo_causal_qa/road_training/selection.py` | `bc0141bb7134b51e1dd162b3e0bd0603640f61cdca5c4be59129c9632c1ce753` |
| `tests/road_training/test_selection.py` | `b6312d0d9d79f42f1782507357955b44ad2c9139c096a8f58f5e075c15c4d0b2` |

## Addendum: remote experiment scripts

The three new scripts in `data/road-detector-verification/remote-session/` were subsequently reviewed as complete additions. Scope was substantive training/evaluation correctness, callback compatibility, split isolation, freezing, budget enforcement, and recovery/output behavior. No remote commands, model training, GPU runs, or script edits were performed. Local AST parsing and two small CPU/temporary-file reproductions were used.

**Initial addendum conclusion: two P2 issues required correction before final evaluation/profile delivery. Both are now resolved; see the final resolution section below.** The descriptions and reproductions that follow preserve the original findings. The earlier helper-level pass remains valid.

### P2 — Exported prediction floor can drop the selected threshold's detections

Location: `evaluate-accuracy-v3.py:82` (`predict_confidence=min(threshold,.25)`). Selection and calibration use inclusive confidence comparisons (`score >= threshold`). The installed Ultralytics 8.4.0 predictor filters with a strict comparison (`score > conf_thres`), including the YOLO end-to-end path in `utils/nms.py:67`. Because selected thresholds come directly from detection scores, this is a real boundary, not merely a decimal-rounding concern. When the chosen person threshold is at or below 0.25, the generated inference profile removes the entire score-equal group before the later per-class inclusive filter can see it. The delivered profile can therefore lose true positives and fail to reproduce its validation precision/recall gates.

Independent reproduction used one correct person prediction at score 0.125. The reviewed selection helper chose confidence 0.125 with recall 1.0 and zero FP. Passing the same tensor to the real installed `non_max_suppression(..., conf_thres=0.125, end2end=True)` retained zero predictions. No model was loaded or trained. Use the evaluation prediction floor (0.001) for the profile, followed by the frozen inclusive per-class thresholds, and verify the retained IDs/metrics against calibration.

### P2 — Frozen evaluations cannot resume after an interruption

Locations: `evaluate-accuracy-v3.py:57`, `79`, and `92-94`. The script writes `selection.json` before publishing `selected.pt` and before the six held-out evaluations, while every invocation unconditionally asserts that `selection.json` is absent. An interruption, copy failure, OOM, or failed dataset validation after freezing therefore leaves an experiment that this entry point cannot finish: rerunning immediately raises before any evaluation. A failure earlier in candidate validation is similarly blocked by pre-existing `val-*` output directories because `runtime.evaluate` refuses existing outputs.

Independent reproduction compiled only the script's actual `main` function from its AST and supplied temporary `run.json`/`selection.json` files. With a completed run and an existing validation freeze, it raised `AssertionError` before any evaluation. Preserve a valid existing freeze after checking checkpoint SHA, threshold, dataset identity and protocol; resume only missing held-out results; reuse only completed compatible candidate/results; preserve incomplete attempts in distinct directories. A retry must not delete/reselect the freeze after any held-out evaluation has begun.

### Confirmed behavior and limits

- `prepare-accuracy-v3.py` delegates to the reviewed helpers, excludes the mined suspect IDs, compares original and resulting holdout records, and constructs its smoke training sample only from the final training records. Its smoke YAML intentionally retains the original validation split. Test paths in the YAML do not by themselves train on test data; the inspected training path uses validation.
- Formal training explicitly sets 12 epochs, 640 pixels, AdamW, `amp=False`, `single_cls=False`, `warmup_bias_lr=0`, seed 42 and nominal batch 64. The one-epoch smoke and 24-batch probes are bounded separately. Candidate weights start from the saved v2 checkpoint. Loading a checkpoint through the inspected Ultralytics 8.4.0 `_reset_ckpt_args` does not silently inherit its old `resume` setting.
- Callback API/timing was checked against the installed 8.4.0 package source. `on_train_batch_end` observes the current scalar training loss. `on_model_save` runs after that epoch's validation and checkpoint write, so reading `validator.metrics.box.class_result` and copying `trainer.last` selects the validated EMA checkpoint. `save_period=1` retains every `epoch*.pt` with optimizer/EMA state; final stripping affects `last.pt`/`best.pt`, not those periodic files or `person-best.pt`. No callback ordering defect was found. The real smoke still needs to establish runtime/memory behavior.
- Candidate checkpoint/threshold selection occurs on MIO validation only. The script writes the freeze and verifies the selected checkpoint's copied SHA before starting MIO regression or filtered VisDrone test-dev. It rechecks FP budget, precision, person AP50/recall and vehicle AP50/AP50-95 gates. A failed candidate may still be retained/evaluated for reporting, with `validation_gate_passed=False`; it is not automatically deployed.
- The locally archived v1 `baseline-val-640` report is completed, `split=val`, protocol `road-ap101-v1`, 640/batch 8, prediction confidence 0.001, operating confidence 0.25, IoU 0.7 and max_det 300, matching the script's evaluation calls. It contains the expected 47-FP person budget. The script trusts this fixed artifact without an identity/protocol assertion; the actual remote copy was not read by this review.
- Preparation and training are otherwise one-shot entry points: existing external/refined/probe/smoke/train directories cause rejection rather than overwrites. Periodic checkpoints preserve recoverable training state, but this script exposes no resume mode. Recovery must use an explicitly reviewed continuation and retain the original total-epoch limit/person-best history. This limitation was not counted as an additional blocker for the first planned run.
- `small_errors` uses the same IoU match rule and confidence-inclusive filtering as the evaluator, and scales areas to the declared 640 longest-side input. Calibration changes operating counts, not AP. No new split leakage or FP-budget arithmetic defect was found.

Reviewed script fingerprints (all three parsed successfully without executing their entry points):

| Script | SHA-256 |
| --- | --- |
| `prepare-accuracy-v3.py` | `ac4f1bd617a0c0a0b10b89e494494b017bea9263b32d0b3faa89991c62f85763` |
| `train-accuracy-v3.py` | `98b94300e03dee7b0f5604b7e7c7ed0f554aeb7584e9687691f1045d8d50eddd` |
| `evaluate-accuracy-v3.py` | `e9e98716a3ca4a23ca6e545d9a5b7c7704ecde0f3e823c10f1f4e2bc26a7b604` |

## Final resolution of experiment-script findings

Both P2 findings are closed for the final reviewed script. No remaining substantive training/evaluation defect was found within this review's scope. Preparation and training retain their original reviewed hashes. The reviewer changed only this report; no source/test edits, commits, remote operations, model inference, training, or GPU workloads were performed.

- **Prediction-floor boundary resolved.** `inference_profile` now exports `predict_confidence=0.001`, matching the evaluation collection floor, while preserving the frozen person threshold and vehicle threshold 0.25 for the subsequent inclusive class filter. A fresh AST-isolated local check using selected threshold 0.125 confirmed the exported floor and class thresholds. The parent confirmed that delivery applies inclusive per-class filtering. Actual delivered model inference remains part of runtime validation.
- **Frozen-selection recovery resolved.** An existing `selection.json` is reused after checking validation-only selection metadata and the source checkpoint SHA. Candidate and held-out calls use `evaluate_cached`; completed outputs are reused only when manifest SHA, weights SHA, split, protocol, full settings, and predictions SHA match. Earlier independent temporary-file execution of the actual `main` with a frozen selection reached all six held-out evaluations on `split='test'`, left the selection bytes unchanged, and copied the correct selected weight SHA; reselection functions were replaced with failing stubs and were never invoked.
- **Interrupted report writes recovered without discarding evidence.** The final correction catches only `JSONDecodeError` and `UnicodeDecodeError` while reading an existing evaluation report. Fresh local CPU/stub checks covered empty bytes, truncated JSON (`{`), and invalid encoding (`0xff`). Each case archived its incomplete directory, preserved the original report and partial predictions byte-for-byte, and invoked the stub evaluator exactly once with the requested test split. These probes compiled only the relevant functions from the current script and used temporary files; no model/runtime evaluator was called.
- **Completed identity mismatch still fails closed.** A fresh compatible completed-cache fixture was reused without calling the evaluator. Changing the weights then raised the expected `ValueError`, retained the completed directory and report bytes, and created no incomplete archive. Malformed-write recovery therefore does not silently downgrade a completed identity mismatch.

The new `test_v3_experiment.py` was inspected and all four final files parsed successfully. The parent reports the malformed-report cases were first red, then green, and the complete road suite passed **100 tests**; that full-suite result is parent-provided evidence and was not repeated by this reviewer. The independent targeted checks above completed with exit code 0. The final evaluation-script SHA below exactly matches the parent's reported uploaded SHA; the remote bytes themselves were not read during this review.

Final reviewed fingerprints:

| File | SHA-256 |
| --- | --- |
| `data/road-detector-verification/remote-session/prepare-accuracy-v3.py` | `ac4f1bd617a0c0a0b10b89e494494b017bea9263b32d0b3faa89991c62f85763` |
| `data/road-detector-verification/remote-session/train-accuracy-v3.py` | `98b94300e03dee7b0f5604b7e7c7ed0f554aeb7584e9687691f1045d8d50eddd` |
| `data/road-detector-verification/remote-session/evaluate-accuracy-v3.py` | `b2cfbf60af73a75ad40f50826bd83b03196f4950ccf6ec6116feec1bca7d12c4` |
| `tests/road_training/test_v3_experiment.py` | `5f5b4bea242d70aec9e68e7be1b0ffb23e863b1933c743541558834a0d6e305a` |

The real-data audit, actual archive compatibility, GPU smoke/memory behavior, and measured checkpoint/threshold gates remain experiment evidence requirements, rather than claims established by this code review.

## Addendum: finite inverted runtime predictions

The parent requested a narrow follow-up after the external v3 evaluation encountered 22 finite, low-confidence model outputs with inverted corners. This review covered `_prediction_record`, its integration in `runtime.evaluate`, the five added runtime test cases, and the existing scorer/selection behavior. **The correction passes review; no P1/P2 finding remains in this scope.** Only this report was modified by the reviewer. No model, GPU, or remote operation was used.

### Correctness and comparison fairness

- The helper rejects a non-finite coordinate/score, a score outside [0,1], or a box of the wrong length before producing a record. For finite inverted corners, it preserves the mapped class, original confidence, and original normalized corners in `raw_bbox`, adds `invalid_geometry='inverted_corners'`, and emits `[x1,y1,x1,y1]` as the scoring box. It does not sort the corners into a potentially matching rectangle or remove the detection.
- The zero-area scoring box has zero IoU and cannot consume a ground-truth match at any of the scorer's thresholds. Detection ordering, score ties, class assignment, and confidence thresholds are retained. Valid boxes and previously accepted zero-area boxes remain unchanged. The runtime applies this policy to every mapped model output and reports the number of affected predictions.
- Every retained malformed detection remains an unmatched item in AP's confidence-ordered input. It contributes an operating-point FP exactly when its confidence meets that operating threshold. A very low-score unmatched item can leave interpolated AP unchanged when it follows all relevant true positives; retaining it does not promise a numerical AP penalty in every case. The implementation preserves the existing metric definition rather than inflating its score through dropped predictions or repaired geometry.
- The scorer still rejects raw inverted input and retains protocol `road-ap101-v1`; neither its matching logic nor threshold selection was weakened. The previously reviewed `selection.py` and `evaluate-accuracy-v3.py` hashes are unchanged. This is a deterministic runtime representation for previously unscoreable model output, applied without consulting labels or selecting a new checkpoint/threshold. Reusing earlier completed evaluations is fair if they contain no inverted outputs; the parent reports that all eight earlier prediction files were scanned and contain none. Affected incomplete evaluation directories are preserved by the already-reviewed archive-and-retry path.

### Independent local verification

The five newly added runtime test cases were executed directly: **5 passed in 1.54 seconds**. They exercise the real evaluation-writing path with a fake model, cover x-only, y-only, and both-axis inversion, and check that invalid numeric input still fails. No actual model runtime was loaded.

An additional CPU-only probe checked **180 scoring combinations**: both classes, all three inversion patterns, five scores including 0.001 and 1.0, and six operating thresholds. Each inverted box would have exactly matched the fixture's truth if its corners had been sorted. With the correction it never matched; prediction counts, TP/FP/FN, and AP exactly agreed with manually expected values. A higher-score malformed prediction before one valid match yielded AP 0.5, while a lower-score malformed prediction preserved the expected AP 1.0 and entered FP counts only below its score. All generated person operating points matched the scorer. Original confidence/corners survived JSON round trips without mutating the supplied box.

The probe also verified **21 rejection cases** spanning NaN/infinite coordinates, NaN/infinite/out-of-range scores, and incorrect box lengths, plus unchanged output for valid and existing zero-area records. Both the targeted test command and probe exited with code 0. The parent reports the complete suite passed **105 tests**; this reviewer did not repeat that full suite.

### Parent-provided experiment evidence and limits

The parent reports that a native single-image YOLO reproduction produced pixel coordinates `x1=732.4217 > x2=716.6077` at confidence `0.00366295`, identifying the inversion before normalization/serialization. Its scan of nine prediction files found zero inverted boxes in the eight earlier files and 22 in external v3, with maximum confidence `0.0072870594`. The original failed predictions and source were preserved. These real prediction/reproduction artifacts were not independently read by this reviewer; this review establishes the local correction's behavior and records that provenance distinction.

The parent additionally reports that all 22 actual malformed outputs were passed individually through the corrected remote helper and real scorer: TP=0 and FP=22 at confidence 0.001, with every `raw_bbox` preserved. It states the frozen selection SHA remains `75476c7d03a8341f10e0983a2ac50d73a43f5a3211352619ea189a526711100a`. These are parent-provided remote results, not independent remote runs by this reviewer. This review did not modify or reopen selection, and the held-out repair must retain that freeze. The actual resumed held-out metrics remain experiment evidence.

Reviewed fingerprints for this correction:

| File | SHA-256 |
| --- | --- |
| `src/xihevideo_causal_qa/road_training/runtime.py` | `04e74c18de756d2df0caa3576870989e39bae2a447557630562c7fc39466f758` |
| `tests/road_training/test_runtime.py` | `96ded620045e59b35a73016ca052430faeb1a02e070ec5a38de30b1236d9d652` |
| `src/xihevideo_causal_qa/road_training/evaluation.py` | `e5d30bff4ab9a7d2a1f98c13f80ab63f28792b33a0e7d827629667d221cd197f` |
| `src/xihevideo_causal_qa/road_training/selection.py` | `bc0141bb7134b51e1dd162b3e0bd0603640f61cdca5c4be59129c9632c1ce753` |
| `data/road-detector-verification/remote-session/evaluate-accuracy-v3.py` | `b2cfbf60af73a75ad40f50826bd83b03196f4950ccf6ec6116feec1bca7d12c4` |
