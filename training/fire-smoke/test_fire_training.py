"""Regression tests for the standalone tools; no GPU, network or model required."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dataset import SplitAudit, convert_labels, prepare, review_labels, validate
from export_onnx import compare_boxes
from fire_utils import per_class_metrics
from train import close_prefetch_workers, latest_resume, training_parameters


class DatasetRules(unittest.TestCase):
    def test_dfire_mapping_and_bounds(self):
        mapping = {"0": "smoke", "1": "fire"}
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / "labels.txt"
            label.write_text("0 .5 .5 .2 .3\n1 .2 .2 .1 .1\n", encoding="utf-8")
            self.assertEqual([box.split()[0] for box in convert_labels(label, mapping)], ["1", "0"])
            for bad in ["2 .5 .5 .2 .2", "0 nan .5 .2 .2", "1 .01 .5 .3 .1"]:
                label.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    convert_labels(label, mapping)

    def test_missing_label_is_not_a_reviewed_negative(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                convert_labels(Path(folder) / "missing.txt", {"0": "fire", "1": "smoke"})
        with self.assertRaises(ValueError):
            review_labels("complete", [])
        with self.assertRaises(ValueError):
            review_labels("verified_negative", ["1 .5 .5 .1 .1"])
        review_labels("verified_negative", [])

    def test_shared_camera_video_event_and_repost_are_independent_leak_checks(self):
        for field in ("camera_id", "source_video_id", "event_id", "group_id", "source_sha256", "pixel_sha256"):
            audit = SplitAudit()
            audit.check_groups({"split": "train", field: "same"})
            with self.assertRaisesRegex(ValueError, field):
                audit.check_groups({"split": "val", field: "same"})

    def test_near_duplicates_across_splits(self):
        audit = SplitAudit()
        thumb = bytes([50, 100, 150] * 64)
        audit.check_visual("train", "a", 1.5, 0x1234567890ABCDEF, thumb)
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            audit.check_visual("test", "b", 1.5, 0x1234567890ABCDEC, thumb)

    def test_train_val_only_with_parent_data_leakage_and_tampering(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = root / "sources.json"
            sources.write_text(json.dumps({"demo": dict(access="local", version="v1", license="test",
                                                        class_map={"0": "smoke", "1": "fire"})}), encoding="utf-8")
            inventory = root / "input.jsonl"
            rows = []
            for i, (split, review) in enumerate([("train", "complete"), ("train", "verified_negative"),
                                                 ("val", "complete")]):
                image = f"{i}.png"
                Image.frombytes("RGB", (32, 32), random.Random(i).randbytes(32 * 32 * 3)).save(root / image)
                labels = "0 .5 .5 .3 .3\n1 .4 .4 .2 .2\n" if review == "complete" else ""
                (root / f"{i}.txt").write_text(labels, encoding="utf-8")
                rows.append(dict(source="demo", image=image, label=f"{i}.txt", camera_id=split, group_id=split,
                                 group_basis="camera", reviewer="reviewed", annotation_version="1",
                                 split=split, review=review))
            inventory.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            data = root / "data"
            prepare(inventory, sources, data, dry_run=True)
            self.assertFalse(data.exists())
            summary = prepare(inventory, sources, data)
            self.assertEqual(summary, validate(data))
            self.assertEqual(summary["splits"]["val"]["verified_negatives"], 0)
            self.assertNotIn("test", summary["splits"])
            with self.assertRaises(FileExistsError):
                prepare(inventory, sources, data)
            audit = SplitAudit()
            audit.check_groups(dict(camera_id="val", split="train"))
            with self.assertRaisesRegex(ValueError, "camera_id"):
                validate(data, audit)
            label = next((data / "labels" / "val").glob("*.txt"))
            label.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                validate(data)


class TrainingContracts(unittest.TestCase):
    def test_finish_closes_shared_validation_iterator_once_and_accepts_cpu_loader(self):
        train_iterator, validation_iterator = Mock(), Mock()
        val_loader = SimpleNamespace(iterator=validation_iterator)
        trainer = SimpleNamespace(train_loader=SimpleNamespace(iterator=train_iterator),
                                  test_loader=val_loader, validator=SimpleNamespace(dataloader=val_loader))
        close_prefetch_workers(trainer)
        train_iterator._shutdown_workers.assert_called_once_with()
        validation_iterator._shutdown_workers.assert_called_once_with()
        close_prefetch_workers(SimpleNamespace(train_loader=SimpleNamespace(iterator=iter(()))))

    def test_resume_uses_newest_valid_epoch_and_checks_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            params = dict(data=str(root / "dataset.yaml"), save_dir=str(root), epochs=10)
            common = dict(train_args=params, optimizer={"state": {}, "param_groups": [{"params": [0]}]},
                          ema="ema", updates=4, version="8.4.0")
            good = dict(common, epoch=0)
            newer = dict(common, epoch=1)
            wrong_run = dict(newer, train_args={**params, "save_dir": str(root.parent)})
            stripped = dict(common, epoch=-1, optimizer=None)
            for first, last, expected in [(FileNotFoundError(), good, "last.pt"), (EOFError(), newer, "last.pt"),
                                          (good, newer, "last.pt"), (newer, good, "resume.pt"),
                                          (newer, newer, "resume.pt"), (good, wrong_run, "resume.pt"),
                                          (good, stripped, "resume.pt")]:
                with self.subTest(expected=expected, first=first, last=last):
                    inputs = {"resume.pt": first, "last.pt": last}

                    def read(path):
                        value = inputs[path.name]
                        if isinstance(value, Exception):
                            raise value
                        return SimpleNamespace(ckpt=value)

                    with patch("train.load_model", side_effect=read):
                        chosen, _, _ = latest_resume(root, {"parameters": params})
                        self.assertEqual(chosen.name, expected)
            with patch("train.load_model", side_effect=[EOFError(), SimpleNamespace(ckpt=wrong_run)]):
                with self.assertRaisesRegex(ValueError, "No valid resume checkpoint"):
                    latest_resume(root, {"parameters": params})

    def test_small_and_domain_runs(self):
        for stage, epochs, lr in [("smoke-test", 2, .001), ("baseline", 80, .001), ("domain", 25, .0001)]:
            args = training_parameters(stage, None, 640, 16, 4, 42)
            self.assertEqual((args["epochs"], args["lr0"]), (epochs, lr))
            self.assertFalse(args["amp"])

    def test_metrics_report_uses_ultralytics_class_index(self):
        metrics = SimpleNamespace(ap_class_index=[1], nt_per_class=[0, 7],
                                  class_result=lambda idx: [.5, .6, .7, .4])
        result = per_class_metrics(metrics)
        self.assertIsNone(result["fire"]["ap50"])
        self.assertEqual(result["smoke"]["instances"], 7)
        self.assertEqual(result["smoke"]["ap50"], .7)

    def test_onnx_box_parity_checks_class_confidence_and_original_coordinates(self):
        boxes = [[10, 20, 100, 200, .8, 0], [30, 40, 150, 200, .5, 1]]
        self.assertEqual(compare_boxes(boxes, list(reversed(boxes)), 1., .001), (0., 0.))
        for changed in [[10, 20, 100, 200, .8, 1], [10, 20, 103, 200, .8, 0], [10, 20, 100, 200, .7, 0]]:
            with self.assertRaises(ValueError):
                compare_boxes(boxes, [changed, boxes[1]], 1., .001)


if __name__ == "__main__":
    unittest.main()
