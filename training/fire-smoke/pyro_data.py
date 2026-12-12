"""Strict Pyro-SDIS v2 annotation conversion and camera-site split policy."""
import hashlib
import math
import re
from collections import Counter


def smoke_labels(text):
    if not isinstance(text,str):
        raise ValueError('Missing annotations are not verified negatives')
    lines=[];seen=set()
    for line in text.splitlines():
        if not line.strip():continue
        fields=line.split()
        if len(fields)!=5 or fields[0]!='0':
            raise ValueError('Pinned Pyro-SDIS v2 must use class 0=smoke')
        x,y,w,h=map(float,fields[1:])
        if not all(math.isfinite(v) for v in (x,y,w,h)) or not (0<w<=1 and 0<h<=1):
            raise ValueError('Invalid normalized box')
        if min(x-w/2,y-h/2)<-1e-8 or max(x+w/2,y+h/2)>1+1e-8:
            raise ValueError('Box extends outside source image')
        box=(x,y,w,h)
        if box in seen:raise ValueError('Duplicate source box')
        seen.add(box)
        lines.append('1 '+' '.join(format(v,'.12g') for v in box))
    return lines


def camera_group(partner,camera):
    if not isinstance(partner,str) or not partner.strip() or not isinstance(camera,str) or not camera.strip():
        raise ValueError('Camera metadata is required')
    # Publisher camera names use a terminal numeric view/orientation ID.
    site=re.sub(r'-\d+$','',camera.strip().lower())
    return 'pyro-sdis-v2:'+partner.strip().lower()+':'+site


def assign_groups(rows):
    groups=Counter(camera_group(r['partner'],r['camera']) for r in rows)
    if any(r['publisher_split'] not in ('train','val') for r in rows):
        raise ValueError('Unexpected publisher partition')
    result={};counts=Counter();total=sum(groups.values())
    targets={'train':.7*total,'val':.15*total,'test':.15*total}
    ordered=sorted(groups,key=lambda k:(-groups[k],hashlib.sha256(('pyro-v2-site-split-v2:'+k).encode()).hexdigest()))
    for group in ordered:
        split=max(targets,key=lambda key:targets[key]-counts[key])
        result[group]=split;counts[split]+=groups[group]
    return result


def partition_row(row,groups):
    split=groups[camera_group(row['partner'],row['camera'])]
    # The publisher used image/sequence partitions that overlap physical sites.
    # Never repurpose a publisher validation image as training data.
    return None if split=='train' and row['publisher_split']=='val' else split
