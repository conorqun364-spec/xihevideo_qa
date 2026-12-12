import unittest
import numpy as np
from smoke_focus import smoke_counts, focus_fitness


class FocusContracts(unittest.TestCase):
    def test_duplicates_and_medium_hits_do_not_inflate_small_recall(self):
        truth=np.array([[0,0,10,10,1],[100,100,200,200,1],[300,300,320,320,0]])
        pred=np.array([[0,0,10,10,.8,1],[0,0,10,10,.7,1],[100,100,200,200,.9,1],[300,300,320,320,.9,0]])
        c=smoke_counts(truth,pred)
        self.assertEqual((c['small_total'],c['small_tp'],c['tp'],c['fp']),(1,1,2,1))

    def test_empty_background_is_counted_and_low_scores_filtered(self):
        c=smoke_counts(np.empty((0,5)),np.array([[0,0,10,10,.1,1],[0,0,20,20,.4,1]]))
        self.assertEqual(c['fp'],1);self.assertEqual(c['background_fp_images'],1)

    def test_overall_ap_cannot_hide_loss_of_small_recall(self):
        groups={s:{n:{'ap50':.6} for n in ('fire','smoke')} for s in ('dfire-aof','FASDD-CV-V9')}
        groups['pyro-sdis-v2']={'fire':{'ap50':None},'smoke':{'ap50':.6}}
        a={'tp':10,'fp':2,'small_tp':5,'small_total':10}
        self.assertGreater(focus_fitness(groups,a),focus_fitness(groups,{**a,'small_tp':2}))
        self.assertGreater(focus_fitness(groups,a),focus_fitness(groups,{**a,'fp':20}))


if __name__=='__main__':unittest.main()
