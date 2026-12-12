"""Mixed complete/smoke-only training with explicit validation selection metrics."""
from collections import Counter
from copy import copy
from pathlib import Path
import json
import numpy as np
from ultralytics.utils import LOGGER
from cohort_trainer import CohortTrainer, CohortValidator
from dataset import json_lines
from fire_utils import write_json
from smoke_scope import ScopedLoss, restore_schedule
from smoke_focus import smoke_counts, focus_fitness


class SmokeFocusValidator(CohortValidator):
    fitness_rule = '0.4 legacy class/source mean AP50 + 0.3 Pyro smoke AP50 + 0.3 sqrt(smoke precision * small smoke recall), conf=.25 IoU=.5'

    def init_metrics(self,model):
        super().init_metrics(model)
        self.focus_counts=Counter()
        self.focus_by_source={}

    def update_metrics(self,predictions,batch):
        predictions=[{key:value[pred['cls']==1] for key,value in pred.items()}
                     if self.cohorts[Path(batch['im_file'][i]).stem]=='pyro-sdis-v2' else pred
                     for i,pred in enumerate(predictions)]
        super().update_metrics(predictions,batch)
        for i,pred in enumerate(predictions):
            prepared=self._prepare_batch(i,batch)
            truth=np.concatenate([prepared['bboxes'].cpu().numpy(),prepared['cls'].cpu().numpy().reshape(-1,1)],axis=1)
            boxes=np.concatenate([pred['bboxes'].cpu().numpy(),pred['conf'].cpu().numpy().reshape(-1,1),pred['cls'].cpu().numpy().reshape(-1,1)],axis=1)
            counts=smoke_counts(truth,boxes,640/max(prepared['imgsz']))
            source=self.cohorts[Path(prepared['im_file']).stem]
            self.focus_counts.update(counts)
            self.focus_by_source.setdefault(source,Counter()).update(counts)

    def validation_fitness(self,groups):
        return focus_fitness(groups,self.focus_counts)

    def get_stats(self):
        results=super().get_stats()
        counts=dict(self.focus_counts)
        counts.update(precision=self.focus_counts['tp']/max(1,self.focus_counts['tp']+self.focus_counts['fp']),
                      small_recall=self.focus_counts['small_tp']/max(1,self.focus_counts['small_total']))
        entry=dict(fitness=results['fitness'],counts=counts,by_source=self.focus_by_source,
                   confidence=.25,matching_iou=.5,small_area_at640=1024,fitness_rule=self.fitness_rule)
        write_json(Path(self.save_dir)/'focus-latest.json',entry)
        with (Path(self.save_dir)/'focus-history.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        LOGGER.info('Small smoke: %s/%s R %.2f%%; smoke P %.2f%% FP %s; selection %.6f',
                    counts['small_tp'],counts['small_total'],counts['small_recall']*100,
                    counts['precision']*100,counts['fp'],results['fitness'])
        return results


class SmokeFocusTrainer(CohortTrainer):
    def _setup_train(self,*args,**kwargs):
        if any(getattr(self.args,key,0) for key in ('mosaic','mixup','cutmix','copy_paste')):
            raise ValueError('Mixed-image augmentation is incompatible with per-image annotation scope')
        super()._setup_train(*args,**kwargs)
        scope={Path(r['image']).stem:r.get('annotation_scope','fire_smoke')=='smoke_only'
               for r in json_lines(Path(self.data['cohort_manifest']))}
        criterion=self.model.init_criterion()
        restore_schedule(criterion,self.start_epoch)
        self.model.criterion=ScopedLoss(criterion,scope)
        LOGGER.info('Annotation scope: smoke-only images mask unannotated fire; full images supervise both classes')

    def get_validator(self):
        self.loss_names='box_loss','cls_loss','dfl_loss'
        return SmokeFocusValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)
