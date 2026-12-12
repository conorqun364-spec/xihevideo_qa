import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import video_calibration as vc


LEFT = [0.1, 0.1, 0.3, 0.4]
RIGHT = [0.7, 0.1, 0.9, 0.4]


class TemporalCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {
            "weights_sha256": "a" * 64,
            "detector_profile_sha256": "b" * 64,
            "collection_confidence": 0.05,
            "max_observation_gap_seconds": 0.5,
            "sequences": [],
        }
        self.protocol = dict(vc.DEFAULT_PROTOCOL)
        self.config = vc.Rule(0.2, 0.6, 0.2)

    def add_source(self, rows, events=(), split="val", end=110):
        index = len(self.manifest["sequences"]) + 1
        name = f"video{index}"
        source_hash = f"{index:064x}"
        path = self.root / (name + ".jsonl")
        sequence = {
            "source_video_id": name, "source_sha256": source_hash,
            "camera_id": f"camera{index}", "split": split, "frames": path.name,
            "start_pts": 100, "end_pts": end, "time_base": [1, 10],
            "events": list(events),
        }
        self.manifest["sequences"].append(sequence)
        with path.open("w", encoding="utf-8") as stream:
            for pts, boxes in rows:
                frame = {
                    "frame_id": f"frame-{pts}", "source_video_id": name,
                    "source_sha256": source_hash, "weights_sha256": "a" * 64,
                    "detector_profile_sha256": "b" * 64,
                    "collection_confidence": 0.05, "pts": pts, "time_base": [1, 10],
                    "status": "ok" if boxes is not None else "error",
                    "detections": [
                        {"class": label, "score": score, "xyxy": box}
                        for label, score, box in (boxes or [])
                    ],
                }
                stream.write(json.dumps(frame) + "\n")
        return sequence

    def load(self, sequence):
        return vc.load_sequence(sequence, self.manifest, self.root)

    def test_candidate_preserved_and_independent_spatial_groups(self):
        rows = [(100, [("fire", 0.3, LEFT), ("smoke", 0.8, RIGHT)]),
                (101, [("fire", 0.8, LEFT), ("fire", 0.85, RIGHT)]),
                (103, [("fire", 0.7, LEFT), ("fire", 0.8, RIGHT)])]
        seq = self.load(self.add_source(rows))
        fire = vc.aggregate(seq, "fire", self.config, self.protocol)
        self.assertEqual([(e.first.pts, e.confirmed.pts) for e in fire], [(100, 103), (101, 103)])
        smoke = vc.aggregate(seq, "smoke", self.config, self.protocol)
        self.assertEqual(len(smoke), 1)
        self.assertIsNone(smoke[0].confirmed)
        self.assertIsNone(vc.event_record(fire[0])["first_visible_interval"])

    def test_explicit_error_and_missing_interval_split_evidence_and_exposure(self):
        rows = [(100, [("fire", 0.8, LEFT)]), (101, None),
                (102, [("fire", 0.8, LEFT)]), (104, []), (110, [("fire", 0.8, LEFT)])]
        seq = self.load(self.add_source(rows))
        predictions = vc.aggregate(seq, "fire", self.config, self.protocol)
        self.assertTrue(all(item.confirmed is None for item in predictions))
        self.assertEqual(seq.coverage["observed_span_seconds"], 0.2)
        self.assertEqual([(gap["start_pts"], gap["end_pts"]) for gap in seq.coverage["gaps"]],
                         [(100, 102), (104, 110)])

    def test_competing_predictions_cannot_claim_the_same_event(self):
        truth = {"event_id": "f1", "class": "fire", "start_pts": 101,
                 "end_pts": 110, "xyxy": LEFT}
        rows = [(pts, [("fire", 0.9, LEFT), ("fire", 0.8, LEFT)])
                for pts in [101, 103]]
        seq = self.load(self.add_source(rows, [truth]))
        predictions = vc.aggregate(seq, "fire", self.config, self.protocol)
        stats, detail = vc.score(seq, "fire", predictions, self.protocol)
        self.assertEqual((stats.tp, stats.fp, stats.fn), (1, 1, 0))
        self.assertEqual(stats.delays, [0.2])
        self.assertEqual(len(detail["unmatched_predictions"]), 1)

    def test_augmenting_path_recovers_two_valid_matches(self):
        self.assertEqual(vc.match_edges([[0, 1], [0]]), {0: 1, 1: 0})

    def test_background_rate_uses_only_observed_negative_time(self):
        rows = [(100, [("fire", 0.8, LEFT)]), (102, [("fire", 0.9, LEFT)]),
                (110, [])]
        seq = self.load(self.add_source(rows))
        predictions = vc.aggregate(seq, "fire", self.config, self.protocol)
        stats, _ = vc.score(seq, "fire", predictions, self.protocol)
        self.assertEqual(stats.metrics()["background_false_alarms_per_hour"], 18000)

    def test_reject_shared_camera_even_with_different_sources(self):
        validation = self.add_source([])
        test = self.add_source([], split="test")
        test["camera_id"] = validation["camera_id"]
        with self.assertRaisesRegex(ValueError, "camera_id"):
            vc.check_disjoint([validation], [test])

    def test_reject_out_of_order_original_pts(self):
        seq = self.add_source([(105, []), (104, [])])
        with self.assertRaisesRegex(ValueError, "PTS"):
            self.load(seq)

    def test_export_segment_change_resets_contiguous_valid_frames(self):
        boxes = [("fire", 0.9, LEFT)]
        seq = self.add_source([(100, boxes), (102, boxes), (104, boxes)], end=104)
        path = self.root / seq["frames"]
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row, segment in zip(rows, (0, 1, 1), strict=True):
            row.update(segment=segment, camera_id=seq["camera_id"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        loaded = self.load(seq)
        events = vc.aggregate(loaded, "fire", self.config, self.protocol)
        self.assertEqual([e.confirmed.pts if e.confirmed else None for e in events], [None, 104])
        self.assertEqual(loaded.coverage["gaps"], [{"start_pts": 100, "end_pts": 102, "reason": "segment_break"}])

    def test_prepared_image_manifest_detects_train_video_overlap(self):
        seq = self.add_source([])
        path = self.root / "manifest.jsonl"
        path.write_text(json.dumps({"split": "train", "group_id": "g", "camera_id": seq["camera_id"]}),
                        encoding="utf-8")
        excluded = vc.image_sources([path])["identities"]["train"]
        with self.assertRaisesRegex(ValueError, "camera_id"):
            vc.check_excluded(excluded, [seq], "image train/video val")

    def test_cohort_fingerprint_ignores_detections_and_tracks_coverage(self):
        seq = self.add_source([(100, []), (102, [])])
        path = self.root / seq["frames"]
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        fingerprint = vc.canonical_hash(vc.cohort_source(self.load(seq)))
        rows[0]["detections"] = [{"class": "fire", "score": 0.3, "xyxy": LEFT}]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.assertEqual(fingerprint, vc.canonical_hash(vc.cohort_source(self.load(seq))))
        rows[1]["status"] = "error"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.assertNotEqual(fingerprint, vc.canonical_hash(vc.cohort_source(self.load(seq))))

    def test_frozen_profile_binds_detector_and_preserves_unobserved_test_truth(self):
        truths = [{"event_id": label, "class": label, "start_pts": 100,
                   "end_pts": 110, "xyxy": box}
                  for label, box in (("fire", LEFT), ("smoke", RIGHT))]
        boxes = [("fire", 0.9, LEFT), ("smoke", 0.8, RIGHT)]
        self.add_source([(100, boxes), (103, boxes)], truths)
        self.add_source([(100, []), (103, [])])
        hidden = self.add_source([], truths, split="test")
        path = self.root / "sequences.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        held_out_frames = self.root / hidden["frames"]
        held_out_frames.unlink()
        profile = vc.calibrate(SimpleNamespace(sequences=path, grid=None, seed=7, training_manifest=[]))
        self.assertEqual(profile["classes"]["smoke"]["validation_metrics"]["recall"], 1)
        held_out_frames.touch()
        profile_path = self.root / "profile.json"
        vc.write_json(profile_path, profile)
        args = SimpleNamespace(sequences=path, profile=profile_path)
        report = vc.evaluate(args)
        self.assertEqual(report["metrics"]["fire"]["fn"], 1)
        self.assertIsNone(report["metrics"]["fire"]["background_false_alarms_per_hour"])
        self.assertEqual(report["sequences"][0]["coverage"]["gap_seconds"], 1.0)
        self.manifest["detector_profile_sha256"] = "c" * 64
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            vc.evaluate(args)


if __name__ == "__main__":
    unittest.main()
