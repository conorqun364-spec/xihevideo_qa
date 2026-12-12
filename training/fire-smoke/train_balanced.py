"""Fine-tune a checked checkpoint with an audited sampling schedule."""
import argparse
from pathlib import Path

from cohort_trainer import CohortTrainer, CohortValidator
from dataset import validate
from fire_utils import load_model, local_model, read_json, sha256, unique_output, write_json
from rebalance import verify_sampling, verify_parent_coverage
from train import dataset_id, run_lock, training_parameters, train_locked


def check_inputs(data, parent_run, weights):
    sampling = verify_sampling(data)
    parent = read_json(parent_run / "run.json")
    if parent["status"] != "completed" or sha256(weights) not in parent["checkpoints"].values():
        raise ValueError("Initial weights differ from completed parent run")
    required = [*parent["prior_datasets"], parent["dataset"]]
    verify_parent_coverage(data, required)
    # The merged dataset contains all parent images and original split metadata.
    # Its validation therefore checks both data bytes and cross-source leakage.
    print("Checking all unique images, labels and cross-split duplicates...", flush=True)
    summary = validate(data)
    return sampling, summary, parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.0001)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-focus", action="store_true", help="Mask smoke-only annotations and select using small-smoke metrics")
    args = parser.parse_args()
    data, parent_run = args.data.resolve(strict=True), args.parent_run.resolve(strict=True)
    weights = local_model(args.weights)
    output = args.output.resolve()
    from smoke_focus_trainer import SmokeFocusTrainer
    trainer_class = SmokeFocusTrainer if args.smoke_focus else CohortTrainer
    if args.resume:
        with run_lock(output):
            report = read_json(output / "run.json")
            trainer_class = SmokeFocusTrainer if report.get('smoke_focus') else CohortTrainer
            if report["status"] == "completed" or Path(report["output"]) != output:
                raise ValueError("Resume requires the original incomplete run")
            verify_sampling(data, report["sampling_sha256"])
            if sha256(weights) != report["initial_weights_sha256"]:
                raise ValueError("Resume initial weight provenance changed")
            _, summary, _ = check_inputs(data, parent_run, weights)
            if dataset_id(summary) != report["dataset"]["id"] or str(data) != report["dataset"]["path"]:
                raise ValueError("Resume data changed")
            train_locked(output, report, trainer_class=trainer_class)
        finalize_groups(output, report)
        return
    output = unique_output(output)
    sampling, summary, parent = check_inputs(data, parent_run, weights)
    from dataset import json_lines
    if any(row.get('annotation_scope') == 'smoke_only' for row in json_lines(data / 'manifest.jsonl')) and not args.smoke_focus:
        raise ValueError('Smoke-only annotations require --smoke-focus')
    if not 0 < args.lr0 <= .001:
        raise ValueError('Fine-tuning learning rate must be positive and at most 0.001')
    params = training_parameters("domain", args.epochs, args.imgsz, args.batch, args.workers, 42)
    params['lr0'] = args.lr0
    params.update(patience=12, mosaic=0.0, scale=.1, translate=.02,
                  data=str(data / "sampling/dataset.yaml"), project=str(output.parent),
                  name=output.name, device="0", exist_ok=True)
    report = dict(status="dry_run" if args.dry_run else "starting", names=["fire", "smoke"],
                  output=str(output), dataset=dict(path=str(data), id=dataset_id(summary)),
                  prior_datasets=[*parent["prior_datasets"], parent["dataset"]],
                  stage="domain", initial_weights=str(weights), initial_weights_sha256=sha256(weights),
                  parameters=params, sampling_sha256=sha256(data / "sampling.json"),
                  training_entrypoint="train_balanced.py",
                  smoke_focus=args.smoke_focus,
                  sampling_summary={key:sampling[key] for key in
                                    ("unique_train","sampled_train_entries","sampled_by_source",
                                     "validation_images","hard_training_backgrounds")},
                  hard_training_smoke_images=sampling.get('hard_training_smoke_images', 0),
                  fitness_rule="Mean AP50 of both classes in both original validation cohorts",
                  provenance_warnings=parent.get("provenance_warnings", []))
    if args.smoke_focus:
        from smoke_focus_trainer import SmokeFocusValidator
        report['fitness_rule'] = SmokeFocusValidator.fitness_rule
    if args.dry_run:
        print(report, flush=True)
        return
    output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        train_locked(output, report, weights, trainer_class=trainer_class)
    finalize_groups(output, report)


def finalize_groups(output, report):
    from smoke_focus_trainer import SmokeFocusValidator
    validator_class = SmokeFocusValidator if report.get('smoke_focus') else CohortValidator
    latest = output / "cohort-latest.json"
    entry = read_json(latest) if latest.exists() else {}
    if entry.get("kind") != "best_checkpoint_validation":
        params = report["parameters"]
        model = load_model(output / "weights/best.pt")
        model.val(validator=validator_class, data=params["data"], split="val", imgsz=params['imgsz'],
                  batch=params["batch"], device="0", rect=False, workers=0, plots=False,
                  project=str(output.parent), name=output.name, exist_ok=True)
        entry = read_json(latest)
    write_json(output / "cohort-best.json", entry)


if __name__ == "__main__":
    main()
