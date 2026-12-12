# Standalone road-training review — 2026-11-21

Read-only code review of `training/road-detector/train.py`, `train.cmd`, `setup-env.ps1`, `requirements-cpu.txt`, and `tests/road_training/test_standalone_train.py`. No application restart, source edits, dependency installation, or training was performed by this reviewer. Temporary synthetic data/checkpoints were created under the system temporary directory and removed. This report is the only repository file written by the reviewer.

## Finding

### P2: explicitly disable inherited single-class mode

- Location: `training/road-detector/train.py:163-166` (parameters passed to `detector.train` at line 198).
- Trigger: `--model` points to an existing detection checkpoint whose `train_args.single_cls` is `True`. This is an accepted local `.pt` input.
- Evidence: Ultralytics 8.4.0 `Model._reset_ckpt_args` retains `single_cls`; its native `Model.train` combines retained overrides with call arguments. The new wrapper does not override this setting. A real, temporary YOLO26n checkpoint with `train_args={"single_cls": true}` loaded with `detector.overrides.single_cls == True`. Calling `run_training` with that detector and intercepting the real trainer constructor produced `single_cls=True`, `epochs=1`, `imgsz=64`, `batch=2`, `device=cpu`, `save=True`, `val=True`, `amp=False`, `workers=0`. No training was needed for this reproduction.
- Impact: the installed `BaseTrainer.get_dataset` rewrites the supplied two-class dataset to `names={0: "item"}` and `nc=1` when that inherited setting is true. Training proceeds on merged targets; only the wrapper's post-training names check detects the mismatch, so an entire run can be spent producing the wrong model.
- Fix: include `single_cls=False` in the explicit training parameters, and add a regression demonstrating that a checkpoint's inherited `single_cls=True` cannot override the required person/vehicle class space.

No other reproducible substantive defect was found in the requested scope. Relative paths are resolved before handing absolute image lists to Ultralytics; `train.cmd` locates its adjacent interpreter/script independently of the current working directory. CPU selection and unavailable CUDA rejection occur before creation of a run directory. Expected training parameters have the highest precedence in the real library. Checkpoint completion requires a real `best.pt` inside the requested new output directory.

## Independent verification

- Existing project venv: `python -m pytest -q -p no:cacheprovider tests/road_training/test_standalone_train.py` — **13 passed in 3.81s**.
- Newly installed training venv: the same test selection — **13 passed in 3.79s**.
- `training/road-detector/train.cmd --check-env` — exit 0, status `ready`, Python 3.11.14, Torch 2.5.1+cpu, torchvision 0.20.1+cpu, Ultralytics 8.4.0, NumPy 1.26.4, Pillow 11.3.0, ONNX 1.17.0, ONNX Runtime 1.20.1; CUDA unavailable and CUDA runtime null; tensor/NMS check passed.
- `uv pip check --python training/road-detector/.venv/Scripts/python.exe` — exit 0, **46 packages checked; all installed packages compatible**.
- Reviewed `train.py` SHA-256 before any fix: `5A6A34D8F3930E0AE1BAE02255F00665488D8B3703CD3CA01601289B6354B6F4`.

Assessment: fix the inherited `single_cls` issue before completion. The parent task's planned one-epoch CPU training/inference/ONNX verification remains separate from this review and should supply the final integration evidence.

## Parent resolution and verification — 2026-11-21

The reported P2 is fixed by passing `single_cls=False` explicitly. A new regression first failed with the reported names mismatch, then passed after the fix; the training suite is now 52 passed in the independent environment. The parent also saved a real YOLO26n checkpoint with inherited `single_cls=True`, confirmed the library loaded that setting, and ran the standalone entry for one synthetic CPU epoch. Effective `single_cls=False`, best.pt names `{0: person, 1: vehicle}`, best checkpoint hash, and finite results.csv values were all verified. Evidence: `data/road-detector-verification/training-env-20261121-final/verification.json`. This section records the parent's post-review verification, not a second reviewer pass.
