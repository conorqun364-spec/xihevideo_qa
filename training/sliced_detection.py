"""Whole-frame detection with optional overlapping smoke crops.

Coordinates are in original pixels. Slices always follow image dimensions;
ground-truth annotations never influence the inference windows.
"""
import math
import numpy as np


def tile_windows(width, height, size, overlap):
    if min(width,height,size) < 1 or not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Positive dimensions and overlap in [0, 1) are required")
    if width <= size and height <= size:
        return []
    def starts(length):
        last=max(0,length-size)
        step=max(1,round(size*(1-overlap)))
        return sorted(set([*range(0,last+1,step),last]))
    return [(x,y,min(width,x+size),min(height,y+size)) for y in starts(height) for x in starts(width)]


def merge_detections(rows, iou, max_det):
    rows=np.asarray(rows,dtype=float).reshape(-1,6)
    if not 0 < iou <= 1 or max_det < 1:
        raise ValueError("Invalid merge IoU or maximum detection count")
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite detector output")
    order=np.argsort(-rows[:,4],kind="stable")
    kept=[]
    while len(order) and len(kept)<max_det:
        index=order[0]
        kept.append(index)
        rest=order[1:]
        left=np.maximum(rows[index,:2],rows[rest,:2])
        right=np.minimum(rows[index,2:4],rows[rest,2:4])
        intersection=np.maximum(0,right-left).prod(1)
        area=(rows[index,2:4]-rows[index,:2]).prod()
        other=(rows[rest,2:4]-rows[rest,:2]).prod(1)
        overlap=intersection/np.maximum(area+other-intersection,1e-12)
        order=rest[~((overlap>iou)&(rows[rest,5]==rows[index,5]))]
    return rows[kept].reshape(-1,6)


def predict_sliced(model, image, *, imgsz=640, device="0", conf=.05, iou=.7,
                   max_det=300, tile_size=640, overlap=.2, tile_batch=4, merge_iou=.5):
    if image.ndim != 3 or image.shape[2] != 3 or tile_batch < 1 or tile_size < 0:
        raise ValueError("Expected a BGR image and valid slicing arguments")
    height,width=image.shape[:2]
    options=dict(imgsz=imgsz,device=device,conf=conf,iou=iou,max_det=max_det,
                 rect=False,half=False,verbose=False)
    windows=tile_windows(width,height,tile_size,overlap) if tile_size else []
    batches=[[(0,0,width,height)]]
    batches.extend(windows[i:i+tile_batch] for i in range(0,len(windows),tile_batch))
    detections=[]
    invalid=0
    for batch_index,batch in enumerate(batches):
        crops=[image[y1:y2,x1:x2].copy() for x1,y1,x2,y2 in batch]
        outputs=model.predict(crops,batch=len(crops),**options)
        for (x1,y1,x2,y2),output in zip(batch,outputs,strict=True):
            rows=np.asarray(output.boxes.cpu().numpy().data,dtype=float).reshape(-1,6).copy()
            if not np.isfinite(rows).all():
                raise ValueError("Non-finite detector output")
            if ((rows[:,4]<0)|(rows[:,4]>1)|~np.isin(rows[:,5],[0,1])).any():
                raise ValueError("Expected fire/smoke classes and confidence in [0, 1]")
            bounds=np.array([x2-x1,y2-y1,x2-x1,y2-y1])
            if (rows[:,:4]<0).any() or (rows[:,:4]>bounds).any():
                raise ValueError("Detector output lies outside its crop")
            valid=(rows[:,2:4]>rows[:,:2]).all(axis=1)
            invalid+=int((~valid).sum())
            rows=rows[valid]
            if batch_index:
                rows=rows[rows[:,5]==1]
            rows[:,:4]+=np.array([x1,y1,x1,y1])
            detections.append(rows)
    combined=np.concatenate(detections,axis=0)
    # Fire predictions come from the full frame only, preserving their original semantics.
    if windows:
        smoke=merge_detections(combined[combined[:,5]==1],merge_iou,max_det)
        combined=np.concatenate([combined[combined[:,5]==0],smoke])
        combined=combined[np.argsort(-combined[:,4],kind="stable")][:max_det]
    return combined,dict(tile_count=len(windows),model_images=1+len(windows),
                         invalid_geometry_count=invalid)
