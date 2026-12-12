"""Regression fixtures for human tracks. Running these requires no video or model."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from traffic import development_ids, verify_held_out
from traffic_data import track_profile
from traffic_rules import Sample, detect, parameters
from traffic_metrics import match_events


ROI = [[0, 0], [1, 0], [1, 1], [0, 1]]
CAMERA = {
    "zones": [{"id": "lane", "polygon": ROI, "parking_s": 2, "allowed_direction": [1, 0]}],
    "lines": [{"id": "gate", "points": [[0.5, 0.3], [0.5, 0.7]]}],
}


def events(points, end=None, **changes):
    samples = [Sample(t, x, y) for t, x, y in points]
    coverage = [(0, samples[-1].pts if end is None else end)]
    return detect({"7": samples}, CAMERA, parameters(changes), Fraction(1, 10), coverage)


class RuleTests(unittest.TestCase):
    def test_gap_ends_parking_and_keeps_original_times(self):
        rows = events([(t, 0.1, 0.5) for t in [0, 5, 10, 15, 20, 50, 55]])
        parking, = [r for r in rows if r["event_type"] == "parking"]
        self.assertEqual((parking["event_start_pts"], parking["eligible_pts"], parking["event_end_pts"]), (0, 20, 20))
        self.assertTrue(parking["right_censored"])
        self.assertTrue(parking["left_censored"])

    def test_actual_polyline_and_hysteresis(self):
        points = [(0, .4, .5), (1, .51, .5), (2, .499, .5), (3, .51, .5),
                  (4, .7, .5), (5, .3, .5), (6, .3, .1), (7, .7, .1)]
        crossings = [r for r in events(points) if r["event_type"] == "line_crossing"]
        self.assertEqual([r["direction"] for r in crossings], ["positive_to_negative", "negative_to_positive"])

    def test_reverse_motion_requires_duration_and_displacement(self):
        points = [(i * 5, .9 - i * .05, .5) for i in range(7)]
        reverse, = [r for r in events(points) if r["event_type"] == "wrong_way"]
        self.assertEqual(reverse["eligible_pts"], 20)
        self.assertFalse(any(r["event_type"] == "wrong_way" for r in events([(t, 1-x, y) for t,x,y in points])))

    def test_ambiguous_crossings_use_maximum_one_to_one_assignment(self):
        def row(time):
            return dict(event_type="line_crossing", roi_or_line_id="gate", direction="positive_to_negative",
                        object_id="A", eligible_pts=time, event_start_pts=time, event_end_pts=time)
        pairs, extra, missed = match_events([row(6), row(0)], [row(4), row(12)], Fraction(1, 10))
        self.assertEqual(len(pairs), 2)
        self.assertFalse(extra or missed)

    def test_unmapped_vehicle_does_not_match_coincident_truth(self):
        truth = dict(event_type="parking", roi_or_line_id="lane", object_id="A",
                     eligible_pts=10, event_start_pts=0, event_end_pts=30)
        _, extra, missed = match_events([dict(truth, object_id=None)], [truth], Fraction(1, 10))
        self.assertEqual((len(extra), len(missed)), (1, 1))

    def test_separate_manifest_rejects_held_out_camera_leakage(self):
        dev = dict(camera_id="A", group_id="dev-group", source_sha256="a"*64, split="val")
        independent = dict(camera_id="B", group_id="new-group", source_sha256="b"*64, split="test")
        prior = development_ids([dev])
        verify_held_out([independent], prior)
        for field in ("camera_id", "group_id", "source_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_held_out([independent | {field: dev[field]}], prior)

    def test_profile_verified_even_when_export_has_no_vehicles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            header = dict(camera_id="A", source_video_id="v", source_sha256="a"*64, time_base="1/100")
            s = dict(header, root=root, tick=Fraction(1, 100))
            recipe = {"weights_sha256": "b"*64, "fps": 10}
            digest = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
            meta = dict(header, task="traffic", status="completed", profile=recipe,
                        weights_sha256=recipe["weights_sha256"], detector_profile_sha256=digest)
            source = {"run": "run.json", "tracks": "tracks.jsonl"}
            (root/"tracks.jsonl").write_text("", encoding="utf-8")
            (root/"run.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(track_profile(s, source), digest)
            meta["profile"]["fps"] = 5
            (root/"run.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                track_profile(s, source)


if __name__ == "__main__":
    unittest.main()
