"""Contract tests for smoke-only labels and camera-disjoint source splits."""
import unittest
from pyro_data import smoke_labels, camera_group, assign_groups, partition_row


class PyroContracts(unittest.TestCase):
    def test_smoke_zero_maps_to_normalized_smoke_one(self):
        self.assertEqual(smoke_labels('0 .5 .5 .1 .2\n'), ['1 0.5 0.5 0.1 0.2'])
        self.assertEqual(smoke_labels(''), [])
        for value in (None, '1 .5 .5 .1 .2', '0 nan .5 .1 .2', '0 .01 .5 .2 .2'):
            with self.assertRaises(ValueError):
                smoke_labels(value)

    def test_group_same_site_across_camera_orientations(self):
        self.assertEqual(camera_group('sdis07','12-0'), camera_group('sdis07','12-5'))
        self.assertNotEqual(camera_group('sdis07','12-0'),camera_group('sdis12','12-0'))
        self.assertEqual(camera_group('adf','avinyonet-999'),'pyro-sdis-v2:adf:avinyonet')

    def test_publisher_val_rows_never_enter_training_and_sites_are_disjoint(self):
        rows=[dict(partner='p',camera=f'{i}-0',publisher_split='train') for i in range(80)]
        rows.append(dict(partner='p',camera='3-1',publisher_split='val'))
        splits=assign_groups(rows)
        train_site=next(k for k,v in splits.items() if v=='train')
        row=next(r for r in rows if camera_group(r['partner'],r['camera'])==train_site)
        self.assertIsNone(partition_row({**row,'publisher_split':'val'},splits))
        self.assertEqual(partition_row({**row,'publisher_split':'train'},splits),'train')
        self.assertEqual(splits,assign_groups(list(reversed(rows))))
        self.assertEqual(set(splits.values()),{'train','val','test'})
        self.assertEqual(len(splits),80)


if __name__=='__main__':unittest.main()
