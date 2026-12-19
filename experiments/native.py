import csv
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms,box_convert
import detect as d
import extract as e

def fill(layers,w):
    for layer,v in zip(layers,w):
        layer.weight.copy_(v[:,:-1].reshape_as(layer.weight))
        layer.bias.copy_(v[:,-1])

def check():
    det,yol=e.setup()
    models=[det,yol]
    pack={}
    results=[]
    for name in ["detr","yolo"]:
        weights=torch.load(name+"_fit.pt",weights_only=False)["avg"]
        raw=d.dw[None] if name=="detr" else d.yw
        pack[name]={"raw":(raw,.001,[]),**weights}
    dl=[det.class_embed]
    yl=[s[-1] for s in yol.model[-1].cv3]
    counts=[sum(p.numel() for p in v.parameters()) for v in models]
    order=sorted(range(len(d.ids)),key=lambda i:d.dims[d.ids[i]][0]/d.dims[d.ids[i]][1])
    summary={}
    d.load()
    for pos in [0,2496,4932]:
        ind=order[pos:pos+12]
        rows=[e.read(d.ids[j]) for j in ind]
        x=[v.cuda() for v,_ in rows]
        y=torch.stack([b for _,b in rows]).cuda().float()/255
        for key in ["raw","direct","simple","plus"]:
            dw=pack["detr"][key][0].cuda()
            yw=pack["yolo"][key][0].cuda()
            fill(dl,dw)
            fill(yl,yw)
            assert counts==[sum(p.numel() for p in v.parameters()) for v in models]
            od=det(x)
            oy=yol(y)[0].transpose(1,2)
            if key=="raw":
                boxd=od["pred_boxes"]
                boxy=oy[:,:,:4]
            assert torch.equal(boxd,od["pred_boxes"]) and torch.equal(boxy,oy[:,:,:4])
            target=F.linear(d.dh[ind].cuda(),dw[0,:,:-1],dw[0,:,-1])
            q=torch.from_numpy(d.yh[ind]).cuda().split(d.levels,1)
            yp=torch.cat([F.linear(v,a[:,:-1],a[:,-1]).sigmoid() for v,a in zip(q,yw)],1)
            errs=[float((target-od["pred_logits"]).abs().max()),float((yp-oy[:,:,4:]).abs().max())]
            print(key,pos,counts,errs,flush=True)
            assert max(errs)<1e-4
            if pos==0 and key!="raw":
                for name,layers in zip(pack,[dl,yl]):
                    summary[name+"_"+key]={"cutoff":pack[name][key][1] if name=="yolo" else None,"coefficients":pack[name][key][2]}
                    state=[{k:v.cpu().clone() for k,v in l.state_dict().items()} for l in layers]
                    torch.save(state,name+"_"+key+"_heads.pt")
    with open("heads.json","w") as f:
        json.dump(summary,f,indent=2)
    features=[]
    hooks=[s.register_forward_pre_hook(lambda l,x:features.append(x[0])) for s in yl]
    methods=["raw","direct","simple","plus"]
    rows={key:[] for key in methods}
    candidates={key:0 for key in methods}
    fill(yl,pack["yolo"]["raw"][0])
    with ThreadPoolExecutor(4) as pool:
        for j in range(2500,5000,24):
            keys=d.ids[j:j+24]
            y=torch.stack([b for _,b in pool.map(e.read,keys)]).cuda().float()/255
            out=yol(y)[0].transpose(1,2)
            rawbox=box_convert(out[:,:,:4],"cxcywh","xyxy").cpu()
            boxes=e.convert(out[:,:,:4].cpu(),keys)
            for key in methods:
                w,cut,_=pack["yolo"][key]
                fill(yl,w)
                z=torch.cat([F.conv2d(v,l.weight,l.bias).flatten(2) for v,l in zip(features,yl)],2)
                score,c=z.sigmoid().max(1)
                if key=="raw":
                    assert (z.sigmoid().transpose(1,2)-out[:,:,4:]).abs().max()<1e-5
                for m,(s,a) in enumerate(zip(score.cpu(),c.cpu())):
                    ix=torch.where(s>cut)[0]
                    candidates[key]+=len(ix)
                    ix=ix[nms(rawbox[m,ix]+a[ix,None].float()*7680,s[ix],.7)[:100]]
                    b=boxes[m,ix].clone()
                    b[:,2:]-=b[:,:2]
                    cat=a[ix].numpy()
                    rows[key].append((j+m,ix.numpy(),cat,s[ix].numpy(),d.match(j+m,b.numpy(),cat),b.numpy()))
            fill(yl,pack["yolo"]["raw"][0])
            features.clear()
            if (j-2500)%480==0:
                print(j,flush=True)
    for hook in hooks:
        hook.remove()
    with open("preclip.csv","w") as f:
        writer=csv.writer(f)
        writer.writerow(["method","candidates","output","map","ap50","ap75","ap90","ar100"])
        for key in methods:
            row=[key,candidates[key],sum(len(r[1]) for r in rows[key]),*d.ap(rows[key])]
            print(row,flush=True)
            writer.writerow(row)

with torch.inference_mode():
    check()
