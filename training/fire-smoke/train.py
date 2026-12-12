"""Train YOLO26 fire/smoke candidates on a prepared local dataset, or resume a run."""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from dataset import SplitAudit, validate
from fire_utils import (NAMES, ULTRALYTICS_VERSION, checked_names, device_arg, environment, json_text, load_model,
                        local_model, per_class_metrics, read_json, sha256, unique_output, write_json)


def training_parameters(stage, epochs, imgsz, batch, workers, seed):
    defaults = {"smoke-test": 2, "baseline": 80, "domain": 25}
    epochs = defaults[stage] if epochs is None else epochs
    if epochs < 1 or imgsz < 32 or imgsz % 32 or batch < 1 or workers < 0 or seed < 0:
        raise ValueError("epochs/batch must be positive, imgsz a positive multiple of 32, workers/seed nonnegative")
    return dict(epochs=epochs, imgsz=imgsz, batch=batch, workers=workers, seed=seed,
                optimizer="AdamW", lr0=.0001 if stage == "domain" else .001, lrf=.01,
                patience=8 if stage == "domain" else 15, warmup_epochs=min(3, epochs),
                warmup_bias_lr=0., amp=False, deterministic=True, cache=False, save=True, val=True,
                mosaic=.25, close_mosaic=min(10, epochs - 1), mixup=0., flipud=0., fliplr=.5,
                hsv_h=.01, hsv_s=.25, hsv_v=.25, scale=.2, translate=.05, plots=False,
                single_cls=False)


def dataset_id(summary):
    return {k: summary[k] for k in ("manifest_sha256", "sources_sha256")}


def check_data(data, parents):
    audit = SplitAudit()
    for entry in parents:
        if dataset_id(validate(Path(entry["path"]), audit)) != entry["id"]:
            raise ValueError(f"Prior dataset changed: {entry['path']}")
    return dataset_id(validate(data, audit))


@contextmanager
def run_lock(output):
    # OS releases this lock even when the training process is forcibly stopped.
    with (output / ".training.lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Run is in use: {output}") from exc
        yield


def latest_resume(output, report):
    candidates = {}
    selected = selected_model = None
    newest_epoch = -1
    for name in ("resume.pt", "last.pt"):
        path = output / "weights" / name
        try:
            model = load_model(path)
            ckpt = model.ckpt
            args = ckpt["train_args"]
            epoch = ckpt["epoch"]
            optimizer = ckpt.get("optimizer")
            if (Path(args["save_dir"]).resolve() != output
                    or Path(args["data"]).resolve() != Path(report["parameters"]["data"])
                    or args["epochs"] != report["parameters"]["epochs"]
                    or not isinstance(optimizer, dict) or not optimizer.get("param_groups")
                    or not isinstance(optimizer.get("state"), dict)
                    or ckpt.get("ema") is None or not isinstance(ckpt.get("updates"), int)
                    or type(epoch) is not int or not 0 <= epoch < args["epochs"]
                    or ckpt["version"] != ULTRALYTICS_VERSION):
                raise ValueError("incomplete state or checkpoint version, run, dataset or epochs differ")
        except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                RuntimeError, AssertionError, pickle.UnpicklingError) as exc:
            candidates[name] = dict(error=f"{type(exc).__name__}: {exc}")
            continue
        candidates[name] = dict(epoch=epoch)
        if epoch > newest_epoch:
            newest_epoch = epoch
            selected, selected_model = path, model
    if selected is None:
        raise ValueError(f"No valid resume checkpoint: {candidates}")
    return selected, selected_model, candidates


def copy_checkpoint(source, destination):
    pending = destination.with_suffix(".pending.pt")
    try:
        shutil.copyfile(source, pending)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def close_prefetch_workers(trainer):
    """Ultralytics 8.4.0 retains both InfiniteDataLoader iterators after final eval.

    Torch 2.5 must stop the pinning thread before the processes serving its tensors.
    Do that while the trainer is still alive, before the loader destructor or
    Python's interpreter shutdown can terminate those processes first.
    """
    validator = getattr(trainer, "validator", None)
    loaders = (getattr(trainer, "train_loader", None), getattr(trainer, "test_loader", None),
               getattr(validator, "dataloader", None))
    closed = set()
    for loader in loaders:
        iterator = getattr(loader, "iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if shutdown is not None and id(iterator) not in closed:
            shutdown()
            closed.add(id(iterator))


def train_locked(output, report, checkpoint=None, trainer_class=None):
    resume = checkpoint is None
    report.update(status="running", environment=environment())
    write_json(output / "run.json", report)
    try:
        if resume:
            checkpoint, detector, candidates = latest_resume(output, report)
            ckpt = detector.ckpt
            args = ckpt["train_args"]
            report["resume_checkpoint"] = dict(selected=checkpoint.name, epoch=ckpt["epoch"], candidates=candidates)
            write_json(output / "run.json", report)
            if checkpoint.name == "last.pt":
                copy_checkpoint(checkpoint, checkpoint.with_name("resume.pt"))
                # The upstream writer publishes last first, then best if this epoch tied its best fitness.
                fitness = ckpt.get("train_metrics", {}).get("fitness")
                if fitness is not None and fitness == ckpt.get("best_fitness"):
                    copy_checkpoint(checkpoint, checkpoint.with_name("best.pt"))
            elif candidates["last.pt"].get("epoch") != ckpt["epoch"]:
                copy_checkpoint(checkpoint, checkpoint.with_name("last.pt"))
            saved_state = output / "epoch-state.json"
            state = read_json(saved_state) if saved_state.exists() else {}
            stop_recorded = state.get("epoch") == ckpt["epoch"] and state.get("training_stopped") is True
            if ckpt["epoch"] + 1 == args["epochs"] or stop_recorded:
                # Interruption between the final save and the final validation/report.
                from evaluate import score
                weights = output / "weights"
                best = load_model(weights / "best.pt")
                result = score(best, Path(report["dataset"]["path"]), "val", output / "recovered-val",
                               args["imgsz"], args["batch"], report["parameters"]["device"])
                report.update(status="completed", recovered_final_validation=True,
                              per_class_best_validation=result["per_class"],
                              checkpoints={name: sha256(weights / name)
                                           for name in ("best.pt", "last.pt", "resume.pt")})
                return report
        else:
            detector = load_model(checkpoint, fire_classes=report["stage"] == "domain")
            if report["stage"] != "domain":
                expected_coco = {0: "person", 1: "bicycle", 2: "car"}
                if len(detector.names) != 80 or any(detector.names.get(k) != v for k, v in expected_coco.items()):
                    raise ValueError("Baseline and smoke-test stages expect a generic COCO detection checkpoint")
        from ultralytics.utils import LOGGER
        log = logging.FileHandler(output / "training.log", encoding="utf-8")
        LOGGER.addHandler(log)

        def save_epoch(trainer):
            last = Path(trainer.last)
            copy_checkpoint(last, last.with_name("resume.pt"))
            write_json(output / "epoch-state.json", dict(epoch=trainer.epoch, training_stopped=bool(trainer.stop)))
            elapsed = max(0., time.time() - trainer.epoch_time_start)
            per_class = per_class_metrics(trainer.validator.metrics)
            LOGGER.info("Epoch %s/%s: %.1fs, ETA %.1f min, fire/smoke %s",
                        trainer.epoch + 1, trainer.epochs, elapsed,
                        elapsed * max(0, trainer.epochs - trainer.epoch - 1) / 60, per_class)

        detector.add_callback("on_model_save", save_epoch)
        try:
            detector.train(trainer=trainer_class, **({"resume": True} if resume else report["parameters"]))
        finally:
            try:
                close_prefetch_workers(detector.trainer)
            finally:
                LOGGER.removeHandler(log)
                log.close()
        checked_names(detector.names)
        weights = output / "weights"
        report.update(status="completed", per_class_best_validation=per_class_metrics(detector.metrics),
                      checkpoints={name: sha256(weights / name) for name in ("best.pt", "last.pt", "resume.pt")})
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "run.json", report)
    return report


def start(args):
    data, weights = args.data.resolve(strict=True), local_model(args.weights)
    output = unique_output(args.output)
    params = training_parameters(args.stage, args.epochs, args.imgsz, args.batch, args.workers, args.seed)
    params.update(data=str(data / "dataset.yaml"), project=str(output.parent), name=output.name,
                  device=args.device, exist_ok=True)
    initial_sha = sha256(weights)
    parents = []
    warnings = []
    if args.stage == "domain" and args.parent_run is not None:
        parent = read_json(args.parent_run / "run.json")
        if parent["status"] != "completed" or initial_sha not in parent["checkpoints"].values():
            raise ValueError("Initial weights do not match the completed parent run")
        parents = [*parent["prior_datasets"], parent["dataset"]]
        warnings.extend(parent.get("provenance_warnings", []))
    elif args.stage == "domain":
        warnings.append("External fine-tune checkpoint: original training data and split independence unverified.")
    elif args.parent_run is not None:
        raise ValueError("--parent-run is only used for the domain stage")
    dataset = dict(path=str(data), id=check_data(data, parents))
    report = dict(status="dry_run" if args.dry_run else "starting", names=NAMES, output=str(output),
                  dataset=dataset, prior_datasets=parents, stage=args.stage, initial_weights=str(weights),
                  initial_weights_sha256=initial_sha, parameters=params, provenance_warnings=warnings)
    if args.dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        return train_locked(output, report, weights)


def resume(args):
    output = args.run.resolve(strict=True)
    with run_lock(output):
        report = read_json(output / "run.json")
        if report.get("training_entrypoint") == "train_balanced.py":
            raise ValueError("Use train_balanced.py --resume to preserve sampling and cohort validation")
        if report["status"] == "completed" or Path(report["output"]) != output:
            raise ValueError("Resume needs the original incomplete run directory")
        data = report["dataset"]
        if check_data(Path(data["path"]), report["prior_datasets"]) != data["id"]:
            raise ValueError("Resume dataset does not match the original run")
        report.pop("error", None)
        return train_locked(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start")
    for arg in ("data", "weights", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--stage", choices=("baseline", "smoke-test", "domain"), default="baseline")
    p.add_argument("--parent-run", type=Path)
    p.add_argument("--device", type=device_arg, default="0")
    for arg, default in [("epochs", None), ("imgsz", 640), ("batch", 16), ("workers", 4), ("seed", 42)]:
        p.add_argument("--" + arg, type=int, default=default)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("resume")
    p.add_argument("--run", type=Path, required=True)
    sub.add_parser("environment")
    args = parser.parse_args()
    try:
        if args.command == "environment":
            result = environment()
        elif args.command == "resume":
            result = resume(args)
        else:
            result = start(args)
        print(json_text(result), end="")
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"train.py: {exc}\n")


if __name__ == "__main__":
    main()
