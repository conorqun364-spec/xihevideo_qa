"""Crop labels must keep visible targets and never create false background labels."""
import unittest
from smoke_crops import crop_labels


class CropTests(unittest.TestCase):
    def test_remap_all_visible_classes_and_drop_outside_boxes(self):
        labels=[[1,.5,.5,.1,.1],[0,.2,.2,.1,.1],[1,.95,.95,.05,.05]]
        result=crop_labels(labels,1000,1000,(100,100,700,700))
        self.assertEqual(len(result),2)
        self.assertEqual([int(row[0]) for row in result],[1,0])
        self.assertAlmostEqual(result[0][1],2/3)
        self.assertAlmostEqual(result[0][3],1/6)

    def test_reject_crop_with_ambiguous_cut_target(self):
        labels=[[1,.5,.5,.2,.2],[0,.2,.2,.05,.05]]
        self.assertIsNone(crop_labels(labels,1000,1000,(100,100,450,700)))
        # A crop containing the other half is allowed only when most of the object remains.
        result=crop_labels([[1,.5,.5,.2,.2]],1000,1000,(420,200,900,800))
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0][3],180/480)

    def test_background_stays_empty_and_thin_visible_boxes_reject_crop(self):
        self.assertEqual(crop_labels([],1000,1000,(0,0,640,640)),[])
        self.assertIsNone(crop_labels([[1,.3,.3,.001,.02]],1000,1000,(0,0,640,640)))


if __name__=="__main__":
    unittest.main()
