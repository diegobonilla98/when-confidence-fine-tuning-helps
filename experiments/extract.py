import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as T
from PIL import Image
from hubconf import detr_resnet50
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from torchvision.ops import box_convert

root=Path("/mnt/hdd/coco2017")
ann=json.load(open(root/"annotations/instances_val2017.json"))
ids=sorted(v["id"] for v in ann["images"])
random.Random(29117).shuffle(ids)
dims={v["id"]:(v["width"],v["height"]) for v in ann["images"]}
cats=sorted(v["id"] for v in ann["categories"])
size=12
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32=False
cv2.setNumThreads(1)

def read(k):
    path=root/f"val2017/{k:012d}.jpg"
    a=cv2.imread(str(path))
    im=Image.open(path).convert("RGB")
    assert im.size==dims[k]
    img=T.resize(im,640,max_size=960)
    x=T.normalize(T.to_tensor(img),[.485,.456,.406],[.229,.224,.225])
    b=LetterBox((640,640),auto=False)(image=a)
    y=torch.from_numpy(b[:,:,::-1].copy()).permute(2,0,1)
    return x,y

def setup():
    det=detr_resnet50()
    det.load_state_dict(torch.load("../detr.pth",map_location="cpu",weights_only=True)["model"])
    yol=YOLO("yolo11n.pt").model.eval().fuse(verbose=False)
    return det.eval().cuda(),yol.cuda()

def convert(boxes,keys):
    b=box_convert(boxes,"cxcywh","xyxy")
    for a,k in zip(b,keys):
        w,h=dims[k]
        ratio=640/max(w,h)
        pad=torch.tensor([round((640-round(w*ratio))/2-.1),round((640-round(h*ratio))/2-.1)]*2)
        a.sub_(pad).div_(ratio)
        a[:,::2].clamp_(0,w)
        a[:,1::2].clamp_(0,h)
    return b

def extract():
    det,yol=setup()
    d=[]
    q=[]
    det.class_embed.register_forward_pre_hook(lambda l,x:d.append(x[0][-1]))
    layers=[s[-1] for s in yol.model[-1].cv3]
    for layer in layers:
        layer.register_forward_pre_hook(lambda l,x:q.append(x[0].flatten(2).transpose(1,2)))
    dw=torch.cat([det.class_embed.weight,det.class_embed.bias[:,None]],1)
    yw=torch.stack([torch.cat([l.weight.flatten(1),l.bias[:,None]],1) for l in layers])
    torch.save((ids,dims,cats,dw.cpu(),yw.cpu()),"meta.pt")
    print("params",sum(p.numel() for p in det.parameters()),sum(p.numel() for p in yol.parameters()),flush=True)
    order=sorted(range(len(ids)),key=lambda i:dims[ids[i]][0]/dims[ids[i]][1])
    yh=np.lib.format.open_memmap("yolo.npy",mode="w+",shape=(len(ids),8400,80),dtype="float32")
    dh=torch.empty(len(ids),100,256)
    db=torch.empty(len(ids),100,4)
    yb=torch.empty(len(ids),8400,4)
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(ids),size):
            ind=order[i:i+size]
            keys=[ids[t] for t in ind]
            rows=list(pool.map(read,keys))
            x=[a.cuda() for a,b in rows]
            y=torch.stack([b for a,b in rows]).cuda().float()/255
            out=det(x)
            h=d.pop()
            dh[ind]=h.cpu()
            db[ind]=box_convert(out["pred_boxes"].cpu(),"cxcywh","xyxy")*torch.tensor([dims[k]*2 for k in keys])[:,None]
            p=yol(y)[0].transpose(1,2)
            yb[ind]=convert(p[:,:,:4].cpu(),keys)
            yh[ind]=torch.cat(q,1).cpu().numpy()
            if i%240==0:
                yp=torch.cat([F.linear(v,a[:,:-1],a[:,-1]).sigmoid() for v,a in zip(q,yw)],1)
                dp=F.linear(h,dw[:,:-1],dw[:,-1])
                err=(yp-p[:,:,4:]).abs().max()
                print(i,float(err),float((dp-out["pred_logits"]).abs().max()),flush=True)
                assert err<.0001
            q.clear()
    yh.flush()
    torch.save((dh,db,yb),"boxes.pt")

if __name__=="__main__":
    with torch.inference_mode():
        extract()


