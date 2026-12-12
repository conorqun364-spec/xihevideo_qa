# Road detector implementation plan

**Goal:** Deliver the approved code-first vehicle/person training workflow.

**Architecture:** Isolated `road_training` package with source catalog, strict dataset conversion/validation, shared evaluation, runtime orchestration and CLI. Keep web application runtime and existing working changes intact.

**Tech Stack:** Python 3.11+, Pillow, optional pinned Ultralytics 8.4.0, pytest.

## Global constraints

- Two classes: person=0, vehicle=1; explicit exclusion of bicycles/motorcycles.
- No bulk download or training execution in this task.
- No overwrite of datasets/runs/reports; no modifications to existing API behavior.
- Training environment is separate from application environment.
- Official MIO inclusive coordinates; strict validation and grouped deterministic splitting.

## Tasks

- [x] Write failing dataset tests in `tests/road_training/test_dataset.py`: coordinate conversion, mappings, source-negative handling, missing/invalid inputs, grouped splits, exact duplicate protection, dataset tampering and deterministic output.
- [x] Implement `road_training/sources.py`, `dataset.py`, `validation.py`, `common.py`; run `.venv/Scripts/python.exe -m pytest tests/road_training/test_dataset.py -q`.
- [x] Write failing evaluation tests in `tests/road_training/test_evaluation.py`: perfect match, duplicate detections, missed target, class separation, score ordering, baseline remapping.
- [x] Implement `road_training/evaluation.py`; verify the same test command for that file.
- [x] Write failing CLI/runtime tests in `tests/road_training/test_runtime.py`: dry-run without model imports, config validation, no overwrites, train failure manifest, successful runtime artifacts, mismatched model classes, compare protocol guard and export metadata.
- [x] Implement `road_training/runtime.py`, `cli.py`, `__main__.py`, `scripts/road-detector.py`, training TOML and isolated requirements.
- [x] Add Chinese runbook with official dataset URLs, exact extraction/prepare/train/eval/export commands, group limitations, commercial-use restriction and future model-tool integration boundary.
- [x] Run focused tests, existing model-tool regression, CLI smoke, real CPU inference if dependencies are available, and `git diff --check`; write verification report with observed limits.

User already requested execution of the presented scope; proceed in this session without another design approval or git commit. All new work is additive apart from a README pointer.
