# Standalone road training and local environment

User authorized a separate training file and configured environment. Interpret the typo as training in context. Existing data preparation/evaluation stay available. The new `training/road-detector/train.py` is a portable training-only entry with no project imports, explicit person/vehicle labels, optional standard YOLO YAML input, safe CPU/auto selection and no-overwrite run metadata. Independent Python 3.11 environment lives next to it.

- [x] Add failing tests for running a copied file outside the repo, dry-run without model imports, dataset/options checks, CPU selection, GPU rejection, checkpoints and failure records.
- [x] Implement standalone training and environment diagnostic entry; add one-command Windows launcher and pinned CPU environment inputs.
- [x] Install CPU Torch/torchvision and YOLO26/ONNX dependencies into the independent venv. Resolve all `uv pip check` failures.
- [x] Run targeted tests and real CPU inference/export checks in the new venv; run one tiny synthetic training validation if feasible, with test weights clearly labelled.
- [x] Record exact versions, actual checks and CPU-only hardware limitation; update instructions and expose the train file.

Completion evidence: 52 training tests pass in the independent environment; all 46 installed packages are compatible; real CPU prediction/ONNX export/ONNX Runtime and one-epoch synthetic training pass. Review finding about inherited single_cls was reproduced, fixed with an explicit False, and checked through a real legacy checkpoint training run. See reports/road-training-environment-20261121.md.

No paid server, full dataset download, production training or application restart is required. Keep pre-existing working changes. No commit requested.
