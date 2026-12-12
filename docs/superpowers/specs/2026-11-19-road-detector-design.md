# Road detector training design

Approved scope: user requested implementation of the previously proposed public-data / YOLO fine-tuning workflow, code first. No dataset bulk download, paid server allocation, training job, or application provider switch in this task.

Provide an independent Python module under `road_training` and `scripts/road-detector.py`. Data preparation uses only the standard library and existing Pillow. Model operations import the optional Ultralytics runtime lazily in a separate training environment.

MIO-TCD Localization is the first implemented source. Read the official six-column headerless CSV (`image_id,class,x1,y1,x2,y2`). Its official evaluator uses inclusive pixel endpoints. Map pedestrian to person (0), car/bus/truck/van/pickup and motorized_vehicle to vehicle (1); exclude bicycle, motorcycle and non-motorized_vehicle. Never interpret images absent from ground truth as negatives. Unknown classes, missing images, reversed/out-of-image boxes fail with line/image context rather than dropping positive labels. Retain annotated images containing only excluded classes as valid target-negative examples.

Generate portable YOLO labels, dataset YAML, per-image manifest, source/class statistics and file digests in a new output directory. Stable seeded subsets and splits; group CSV is preferred. Identical decoded pixels and supplied video/camera groups cannot cross splits. Without source groups require explicit image-level splitting and record the limitation; near duplicates remain a known limitation. Refuse overwrites. Validate all emitted artifacts again before model operations.

Train YOLO26s by default, optional YOLO26n, from pretrained .pt weights. Config is TOML. Expose dry-run, train, evaluate, compare and ONNX export. Evaluation remaps COCO person/car/bus/truck for the original baseline and accepts exact person/vehicle classes for fine-tuned weights. Use one documented AP101 implementation for both; report precision/recall at a fixed confidence, per-class AP50/AP50:95, inference timing, dataset and weight hashes. Do not equate these results with the original MIO challenge metric or deployment throughput. Compare only matching data/split/protocol/settings.

Export only validated two-class checkpoints and produce a manifest with class names, weight/export hashes and runtime version. Do not register untrained weights or silently replace the existing VLM-backed API. Data-source links and licensing/access notes belong in the Chinese runbook.

Verification: synthetic annotated images exercise real conversion/splitting/validation, exact-pixel duplicates, leakage detection, corrupt/missing inputs, inclusive boxes and repeatability. Hand-computed detections exercise matching/AP and false positives. Test runtime boundaries without training; additionally verify import/CLI and a real optional runtime CPU inference when practical. Report scope honestly: code checks do not establish model accuracy.
