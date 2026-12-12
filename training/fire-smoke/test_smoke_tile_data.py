"""Keep tile supervision aligned with train-only, partially labelled originals."""
import unittest

from smoke_tile_data import select_training_tiles, derive_tile_record, refine_sampling


class SmokeTileDataTests(unittest.TestCase):
    def setUp(self):
        self.parent = dict(split="train", source="pyro-sdis-v2", width=1600,
                           height=1000, image_sha256="a" * 64,
                           annotation_scope="smoke_only", group_id="camera-1",
                           review="complete", annotation_version="v2",
                           label_sha256="b" * 64, image="images/train/a.jpg",
                           label="labels/train/a.txt")

    def test_held_out_parent_cannot_make_training_tiles(self):
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                select_training_tiles(self.parent | {"split": split}, [[1, .5, .5, .01, .01]])

    def test_positive_tiles_keep_target_and_context(self):
        selected = select_training_tiles(self.parent, [[1, .8, .5, .01, .01]])
        self.assertTrue(selected)
        self.assertLessEqual(len(selected), 2)
        for window, labels in selected:
            self.assertEqual(len(labels), 1)
            self.assertGreater(labels[0][3], .01)
            self.assertLessEqual(window[0], 1272)
            self.assertGreaterEqual(window[2], 1288)

    def test_negative_tiles_cover_actual_false_positive(self):
        parent = self.parent | {"review": "verified_negative"}
        detections = [[1440, 740, 1510, 810, .97, 1]]
        selected = select_training_tiles(parent, [], detections=detections)
        self.assertTrue(selected)
        window, labels = selected[0]
        self.assertLessEqual(window[0], 1475)
        self.assertGreaterEqual(window[2], 1475)
        self.assertLessEqual(window[1], 775)
        self.assertGreaterEqual(window[3], 775)
        self.assertEqual(labels, [])

    def test_unverified_empty_labels_cannot_become_background(self):
        with self.assertRaises(ValueError):
            select_training_tiles(self.parent, [])

    def test_partial_scope_and_parent_identity_survive_crop(self):
        record = derive_tile_record(self.parent, (0, 0, 768, 768),
                                    image_sha="c" * 64, pixel_sha="d" * 64,
                                    label_sha="e" * 64, labels=[[1, .5, .5, .1, .1]])
        self.assertEqual(record["annotation_scope"], "smoke_only")
        self.assertEqual(record["group_id"], self.parent["group_id"])
        self.assertEqual(record["derived_from_sha256"], self.parent["image_sha256"])
        self.assertEqual(record["source_label_sha256"], self.parent["label_sha256"])
        self.assertEqual(record["split"], "train")
        self.assertEqual((record["width"], record["height"]), (768, 768))

    def test_hard_background_sampling_preserves_original_positive_counts(self):
        positive = self.parent
        negative = self.parent | dict(image='negative.jpg', image_sha256='negative', review='verified_negative')
        tile = negative | dict(image='tile.jpg', image_sha256='tile', derived_kind='smoke_context_crop', hard_negative=True)
        held = self.parent | dict(image='held.jpg', split='test')
        schedule = {positive['image']: 3, 'negative.jpg': 3, 'tile.jpg': 2}
        result = refine_sampling([positive, negative, tile, held], schedule, {'negative'})
        self.assertEqual(result, {positive['image']: 3, 'negative.jpg': 6, 'tile.jpg': 4})
        self.assertEqual(schedule['negative.jpg'], 3)


if __name__ == "__main__":
    unittest.main()
