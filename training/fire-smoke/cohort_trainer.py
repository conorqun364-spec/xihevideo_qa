"""Validation with equal weight for surveillance and general fire/smoke cohorts."""
from copy import copy
from pathlib import Path
import json

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import DetMetrics

from dataset import json_lines
from fire_utils import per_class_metrics, write_json
from rebalance import cohort_fitness


class CohortValidator(DetectionValidator):
    fitness_rule = 'Mean AP50 of both classes in both cohorts'

    def validation_fitness(self, groups):
        return cohort_fitness(groups)

    def init_metrics(self, model):
        super().init_metrics(model)
        manifest = Path(self.data["cohort_manifest"])
        self.cohorts = {Path(row["image"]).stem: row["source"] for row in json_lines(manifest)
                        if row["split"] == "val"}
        self.image_cohorts = []

    def update_metrics(self, predictions, batch):
        before = len(self.metrics.stats["target_cls"])
        super().update_metrics(predictions, batch)
        if len(self.metrics.stats["target_cls"]) - before != len(batch["im_file"]):
            raise RuntimeError("Unexpected Ultralytics per-image statistics layout")
        self.image_cohorts.extend(self.cohorts[Path(name).stem] for name in batch["im_file"])

    def get_stats(self):
        if len(self.image_cohorts) != len(self.metrics.stats["target_cls"]):
            raise RuntimeError("Validation image/statistics alignment changed")
        groups = {}
        for source in sorted(set(self.image_cohorts)):
            indices = [i for i, group in enumerate(self.image_cohorts) if group == source]
            metrics = DetMetrics(names=self.names)
            metrics.stats = {key: [values[i] for i in indices]
                             for key, values in self.metrics.stats.items()}
            metrics.process()
            groups[source] = per_class_metrics(metrics)
        results = super().get_stats()
        results["fitness"] = self.validation_fitness(groups)
        self.cohort_results = groups
        entry = dict(kind="epoch_validation" if self.training else "best_checkpoint_validation",
                     fitness=results["fitness"], fitness_rule=self.fitness_rule,
                     cohorts=groups)
        write_json(Path(self.save_dir) / "cohort-latest.json", entry)
        with (Path(self.save_dir) / "cohort-history.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(entry) + "\n")
        for source, classes in groups.items():
            for name, values in classes.items():
                if not values['instances']:
                    continue
                precision, recall = values['precision'], values['recall']
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                LOGGER.info("Cohort %s %s: P %.2f%% R %.2f%% F1 %.2f%% AP50 %.2f%%",
                            source, name, values["precision"] * 100,
                            values["recall"] * 100, f1 * 100, values["ap50"] * 100)
        LOGGER.info("Balanced validation fitness %.6f", results["fitness"])
        return results


class CohortTrainer(DetectionTrainer):
    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return CohortValidator(self.test_loader, save_dir=self.save_dir,
                               args=copy(self.args), _callbacks=self.callbacks)
