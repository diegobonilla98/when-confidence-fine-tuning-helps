import csv
import json
import numpy as np
import torch
from faster_coco_eval import COCO,COCOeval_faster
from pathlib import Path

ids,dims,cats,dw,yw=torch.load("meta.pt",weights_only=True)
coco=COCO("/mnt/hdd/coco2017/annotations/instances_val2017.json")
out=[]
for net in ["detr","yolo"]:
    for method in ["raw","direct","simple","plus","TS"]:
        path=Path(f"{net}_{method}_test.pt")
        if method!="raw" and not path.exists():
            continue
        data=torch.load(net+"_raw.pt",weights_only=False)[2500:] if method=="raw" else torch.load(path,weights_only=False)
        pred=[dict(image_id=ids[i],category_id=cats[c],bbox=b.tolist(),score=float(s)) for i,_,k,p,_,boxes in data for c,s,b in zip(k,p,boxes)]
        evaluator=COCOeval_faster(coco,coco.loadRes(pred),"bbox")
        evaluator.params.imgIds=sorted(ids[2500:])
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        vals=100*evaluator.stats[[0,1,2,8]]
        print(net,method,vals,flush=True)
        out.append([net,method,*vals])
with open("official.csv","w") as f:
    wr=csv.writer(f)
    wr.writerow(["model","method","map","ap50","ap75","ar100"])
    wr.writerows(out)
