"""Protect validation partitions and oversampling intent."""
import json
import tempfile
import unittest
from pathlib import Path

from rebalance import build_schedule, verify_schedule, cohort_fitness, verify_parent_coverage
from fire_utils import sha256


class ScheduleContracts(unittest.TestCase):
    def test_derived_crops_supplement_originals_with_two_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'crop.txt').write_text('1 .5 .5 .02 .02\n')
            row = dict(image='images/train/crop.png', image_sha256='crop', split='train',
                       source='crop-dfire-aof', width=640, height=640, label='crop.txt',
                       review='complete', derived_kind='smoke_context_crop')
            self.assertEqual(build_schedule(root, [row], set())[row['image']], 2)

    def test_parent_coverage_preserves_annotations_and_split_through_multiple_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            parent=root/'parent'; current=root/'current'
            parent.mkdir(); current.mkdir()
            row=dict(image_sha256='a', label_sha256='b', split='val', source='demo')
            (parent/'manifest.jsonl').write_text(json.dumps(row)+'\n')
            (parent/'sources.json').write_text(json.dumps({'demo':{'version':'v1'}}))
            (current/'sources.json').write_text((parent/'sources.json').read_text())
            (current/'manifest.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(dict(row,image_sha256='c',split='train'))+'\n')
            parents=[dict(path=str(parent),id={name+'_sha256':sha256(parent/(name+suffix)) for name,suffix in [('manifest','.jsonl'),('sources','.json')]})]
            verify_parent_coverage(current,parents)
            for change in ({'split':'train'},{'label_sha256':'changed'}):
                (current/'manifest.jsonl').write_text(json.dumps(row|change)+'\n')
                with self.assertRaises(ValueError):verify_parent_coverage(current,parents)

    def test_missed_smoke_sampling_only_accepts_labelled_training_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[]
            for name,split,label in [('smoke','train','1 .5 .5 .1 .1\n'),('fire','train','0 .5 .5 .1 .1\n'),('held','val','1 .5 .5 .1 .1\n')]:
                (root/(name+'.txt')).write_text(label)
                rows.append(dict(image='images/'+split+'/'+name+'.jpg',image_sha256=name,split=split,source='FASDD-CV-V9',width=640,height=640,label=name+'.txt',review='complete'))
            schedule=build_schedule(root,rows,set(),{'smoke'})
            self.assertEqual(schedule['images/train/smoke.jpg'],4)
            for target in ('held','fire','unknown'):
                with self.assertRaises(ValueError):build_schedule(root,rows,set(),{target})

    def test_fitness_gives_each_source_and_class_equal_weight(self):
        groups = {
            'dfire-aof': {'fire': {'ap50': .2}, 'smoke': {'ap50': .4}},
            'FASDD-CV-V9': {'fire': {'ap50': .8}, 'smoke': {'ap50': 1.0}},
        }
        self.assertAlmostEqual(cohort_fitness(groups), .6)
        with self.assertRaises(ValueError):
            cohort_fitness({'dfire-aof': groups['dfire-aof']})

    def test_sampling_repeats_training_and_never_validation(self):
        rows = [
            dict(image="images/train/a.jpg", image_sha256="a", split="train", source="dfire-aof", width=640, height=640, label="a.txt", review="complete"),
            dict(image="images/train/b.jpg", image_sha256="b", split="train", source="FASDD-CV-V9", width=640, height=640, label="b.txt", review="verified_negative"),
            dict(image="images/val/c.jpg", image_sha256="c", split="val", source="dfire-aof", width=640, height=640, label="c.txt", review="complete"),
        ]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/"a.txt").write_text("1 .5 .5 .02 .02\n")
            (root/"b.txt").write_text("")
            (root/"c.txt").write_text("1 .5 .5 .02 .02\n")
            schedule = build_schedule(root, rows, {"b"})
            self.assertEqual(schedule, {"images/train/a.jpg": 12, "images/train/b.jpg": 4})
            verify_schedule(rows, schedule)
            with self.assertRaises(ValueError):
                verify_schedule(rows, schedule | {"images/val/c.jpg": 1})
            with self.assertRaises(ValueError):
                verify_schedule(rows, {"images/train/a.jpg": 12})

    def test_mined_validation_or_positive_images_are_rejected(self):
        rows = [
            dict(image="images/train/a.jpg", image_sha256="a", split="train", source="dfire-aof", width=640, height=640, label="a.txt", review="complete"),
            dict(image="images/val/v.jpg", image_sha256="v", split="val", source="dfire-aof", width=640, height=640, label="v.txt", review="verified_negative"),
        ]
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/"a.txt").write_text("0 .5 .5 .2 .2\n")
            (root/"v.txt").write_text("")
            for ids in ({"v"},{"a"},{"unknown"}):
                with self.assertRaises(ValueError):
                    build_schedule(root, rows, ids)

    def test_empty_sample_counts_and_excessive_repeats_are_rejected(self):
        rows=[dict(image="images/train/a.jpg", split="train")]
        for count in (0, True, 13, 1.5):
            with self.assertRaises(ValueError):
                verify_schedule(rows, {"images/train/a.jpg": count})


if __name__ == "__main__":
    unittest.main()
