"""Exclude unannotated fire from classification supervision on smoke-only sources."""
from pathlib import Path
import torch


def restore_schedule(criterion,start_epoch):
    if start_epoch<0:raise ValueError('Resume epoch cannot be negative')
    if hasattr(criterion,'update'):
        for _ in range(start_epoch):criterion.update()


class ScopedBCE(torch.nn.BCEWithLogitsLoss):
    def __init__(self):
        super().__init__(reduction='none')
        self.smoke_only=None

    def forward(self,pred,target):
        if pred.ndim!=3 or pred.shape[-1]!=2 or self.smoke_only is None or len(self.smoke_only)!=pred.shape[0]:
            raise ValueError('Expected batch-aligned two-class annotation scope')
        mask=torch.ones((pred.shape[0],1,2),device=pred.device,dtype=pred.dtype)
        mask[:,0,0]=1-torch.as_tensor(self.smoke_only,device=pred.device,dtype=pred.dtype)
        return super().forward(pred,target)*mask


class ScopedLoss:
    def __init__(self,criterion,scope_by_image):
        self.criterion=criterion
        self.scope_by_image=scope_by_image
        self.branches=[criterion.one2many,criterion.one2one] if hasattr(criterion,'one2many') else [criterion]
        for branch in self.branches:
            if type(branch.bce) is not torch.nn.BCEWithLogitsLoss or branch.bce.reduction!='none':
                raise ValueError('Unexpected pinned Ultralytics classification loss')
            branch.bce=ScopedBCE()

    def __call__(self,preds,batch):
        names=[Path(name).stem for name in batch['im_file']]
        if any(name not in self.scope_by_image for name in names):
            raise ValueError('Unknown image annotation scope')
        scope=[self.scope_by_image[name] for name in names]
        for branch in self.branches:branch.bce.smoke_only=scope
        return self.criterion(preds,batch)

    def update(self):
        # YOLO26 adjusts branch weighting after each epoch.
        if hasattr(self.criterion,'update'):self.criterion.update()
