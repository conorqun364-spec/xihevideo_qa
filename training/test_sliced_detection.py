"""Regression coverage for fixed-grid smoke slicing."""
import unittest
from types import SimpleNamespace
import numpy as np

from sliced_detection import tile_windows, merge_detections, predict_sliced
from export_video_observations import slicing_profile


class SlicingTests(unittest.TestCase):
    def test_export_profile_tracks_slicing_and_rejects_traffic(self):
        args=SimpleNamespace(task='fire-smoke',tile_size=0)
        self.assertIsNone(slicing_profile(args))
        args.tile_size=640;args.tile_overlap=.2;args.tile_batch=4;args.tile_merge_iou=.5
        profile=slicing_profile(args)
        self.assertEqual(profile['size'],640)
        self.assertEqual(profile['classes'],['smoke'])
        args.task='traffic'
        with self.assertRaises(ValueError):slicing_profile(args)

    def test_grid_covers_last_pixel_without_duplicate_full_frame(self):
        windows = tile_windows(1280, 720, 640, .2)
        coverage = np.zeros((720, 1280), dtype=bool)
        for x1,y1,x2,y2 in windows:
            self.assertLessEqual(x2-x1, 640)
            self.assertLessEqual(y2-y1, 640)
            coverage[y1:y2,x1:x2] = True
        self.assertTrue(coverage.all())
        self.assertEqual(len(windows), len(set(windows)))
        self.assertEqual(tile_windows(200, 150, 640, .2), [])
        for invalid in (-.1, 1, float("nan")):
            with self.assertRaises(ValueError):tile_windows(1280,720,640,invalid)

    def test_merge_suppresses_duplicates_by_class_and_preserves_empty_shape(self):
        rows=np.array([[100,100,150,150,.8,1],[102,101,152,151,.7,1],
                       [100,100,150,150,.6,0],[400,400,450,450,.5,1]],dtype=float)
        result=merge_detections(rows,.5,300)
        self.assertEqual(len(result),3)
        self.assertEqual(set(result[:,4]),{.8,.6,.5})
        self.assertEqual(merge_detections(np.empty((0,6)),.5,300).shape,(0,6))
        rows[0,0]=float("nan")
        with self.assertRaises(ValueError):merge_detections(rows,.5,300)

    def test_predictions_return_to_original_coordinates_and_keep_whole_fire(self):
        class Boxes:
            def __init__(self, rows):self.data=np.asarray(rows,dtype=float).reshape(-1,6)
            def cpu(self):return self
            def numpy(self):return self
        calls=[]
        class Model:
            def predict(self, images, **kwargs):
                calls.append((len(images),kwargs))
                results=[]
                for im in images:
                    offset=int(im[0,0,0])
                    # BGR marker shows each tile's original x offset, scaled by ten.
                    original_x=offset*10
                    rows=[[10,10,20,20,.8,0]] if im.shape[1]==1000 else []
                    if original_x <= 500 and original_x+im.shape[1] > 520:
                        rows.append([500-original_x,20,520-original_x,40,.9,1])
                    results.append(SimpleNamespace(boxes=Boxes(rows)))
                return results
        image=np.zeros((100,1000,3),dtype=np.uint8)
        image[:,:,0]=np.arange(1000)//10
        result,info=predict_sliced(Model(),image,imgsz=640,tile_size=600,overlap=.2,tile_batch=2)
        self.assertEqual(len(result),2)
        self.assertEqual(result[result[:,5]==1][0,:4].tolist(),[500,20,520,40])
        self.assertEqual(info["tile_count"],2)
        self.assertTrue(all(call[1]["rect"] is False for call in calls))
        self.assertEqual(info["invalid_geometry_count"],0)


if __name__=="__main__":
    unittest.main()
