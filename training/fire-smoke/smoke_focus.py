"""Source-balanced selection with a fixed-threshold small-smoke component."""
import math
import numpy as np
from rebalance import cohort_fitness


def smoke_counts(truth,pred,scale_to640=1.,confidence=.25):
    truth=np.asarray(truth,dtype=float).reshape(-1,5)
    pred=np.asarray(pred,dtype=float).reshape(-1,6)
    truth=truth[truth[:,4]==1]
    pred=pred[(pred[:,5]==1)&(pred[:,4]>=confidence)]
    small=((truth[:,2:4]-truth[:,:2]).prod(1)*scale_to640**2)<32**2
    # Maximum-cardinality one-to-one matching at IoU .5, deterministic IoU tie ordering.
    adjacency=[]
    for box in truth:
        intersection=np.maximum(0,np.minimum(box[2:4],pred[:,2:4])-np.maximum(box[:2],pred[:,:2])).prod(1)
        union=(box[2:4]-box[:2]).prod()+(pred[:,2:4]-pred[:,:2]).prod(1)-intersection
        iou=intersection/np.maximum(union,1e-12)
        adjacency.append([int(i) for i in np.argsort(-iou,kind='stable') if iou[i]>=.5])
    owners={}
    def augment(index,seen):
        for candidate in adjacency[index]:
            if candidate in seen:continue
            seen.add(candidate)
            if candidate not in owners or augment(owners[candidate],seen):
                owners[candidate]=index;return True
        return False
    for index in range(len(truth)):augment(index,set())
    matched=set(owners.values())
    return dict(tp=len(matched),fp=len(pred)-len(matched),total=len(truth),
                small_tp=sum(bool(small[i]) for i in matched),small_total=int(small.sum()),
                background_images=int(not len(truth)),background_fp_images=int(not len(truth) and bool(len(pred))))


def focus_fitness(groups,counts):
    legacy=cohort_fitness({key:groups[key] for key in ('dfire-aof','FASDD-CV-V9')})
    pyro=groups['pyro-sdis-v2']['smoke']['ap50']
    if pyro is None or not math.isfinite(pyro):raise ValueError('New smoke cohort has no valid AP50')
    if counts['small_total']<=0:raise ValueError('Small smoke targets required')
    precision=counts['tp']/max(1,counts['tp']+counts['fp'])
    recall=counts['small_tp']/counts['small_total']
    return .4*legacy+.3*pyro+.3*math.sqrt(precision*recall)
