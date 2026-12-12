"""Unannotated fire must receive no negative classification gradient on smoke-only data."""
import unittest
import torch
from smoke_scope import ScopedBCE, ScopedLoss, restore_schedule


class ScopeContracts(unittest.TestCase):
    def test_resume_preserves_yolo26_branch_weight_schedule(self):
        from types import SimpleNamespace
        from ultralytics.utils.loss import E2ELoss
        def fresh():
            value=E2ELoss.__new__(E2ELoss)
            value.one2one=SimpleNamespace(hyp=SimpleNamespace(epochs=30))
            value.updates=0;value.total=1.;value.o2m=.8;value.o2o=.2;value.o2m_copy=.8;value.final_o2m=.1
            return value
        uninterrupted=fresh()
        for _ in range(10):uninterrupted.update()
        resumed=fresh();restore_schedule(resumed,10)
        self.assertEqual(resumed.updates,uninterrupted.updates)
        self.assertAlmostEqual(resumed.o2m,uninterrupted.o2m)
        self.assertAlmostEqual(resumed.o2o,uninterrupted.o2o)

    def test_fire_gradients_zero_only_for_smoke_only_images(self):
        logits=torch.zeros((2,4,2),requires_grad=True)
        targets=torch.zeros_like(logits)
        targets[0,0,1]=1
        bce=ScopedBCE(); bce.smoke_only=[True,False]
        losses=bce(logits,targets)
        losses.sum().backward()
        self.assertTrue(torch.equal(logits.grad[0,:,0],torch.zeros(4)))
        self.assertTrue((logits.grad[0,:,1]!=0).all())
        self.assertTrue((logits.grad[1,:,0]!=0).all())

    def test_shape_mismatch_fails_instead_of_wrongly_masking(self):
        bce=ScopedBCE();bce.smoke_only=[True]
        with self.assertRaises(ValueError):bce(torch.zeros(2,4,2),torch.zeros(2,4,2))

    def test_wrapper_masks_both_branches_and_resets_between_batches(self):
        class Branch:
            def __init__(self):self.bce=torch.nn.BCEWithLogitsLoss(reduction='none')
        class Loss:
            def __init__(self):self.one2many=Branch();self.one2one=Branch()
            def __call__(self,preds,batch):
                return self.one2many.bce(preds,torch.zeros_like(preds))+self.one2one.bce(preds,torch.zeros_like(preds))
        loss=ScopedLoss(Loss(),{'smoke':True,'full':False})
        preds=torch.zeros(2,4,2)
        masked=loss(preds,{'im_file':['/images/smoke.jpg','/images/full.jpg']})
        self.assertEqual(masked[0,:,0].sum().item(),0)
        unmasked=loss(preds,{'im_file':['/images/full.jpg','/images/full.jpg']})
        self.assertGreater(unmasked[0,:,0].sum().item(),0)
        with self.assertRaises(ValueError):loss(preds,{'im_file':['/images/unknown.jpg']*2})


if __name__=='__main__':unittest.main()
