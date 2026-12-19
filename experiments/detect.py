import json
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.mask import iou
from torchvision.ops import nms
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

torch.set_num_threads(3)
ids,dims,cats,dw,yw=torch.load("meta.pt",weights_only=True)
gt=json.load(open("/mnt/hdd/coco2017/annotations/instances_val2017.json"))
ann={i:[] for i in ids}
for a in gt["annotations"]:
    ann[a["image_id"]].append(a)
thresholds=np.linspace(.5,.95,10)
cat=np.array(cats)
denom=np.array([[sum((a["category_id"]==c and not a["iscrowd"]) for a in ann[i]) for c in cats] for i in ids])
levels=[6400,1600,400]
channel=torch.repeat_interleave(torch.arange(3),torch.tensor(levels))
device="cuda"

def match(i,bb,k):
    targets=ann[ids[i]]
    labels=np.zeros((len(k),10),np.int8)
    if not targets or not len(k):
        return labels
    crowd=np.array([t["iscrowd"] for t in targets],bool)
    ov=iou(bb.tolist(),[t["bbox"] for t in targets],crowd.astype(int).tolist())
    ov*=cat[k,None]==np.array([t["category_id"] for t in targets])
    used=np.zeros((10,len(targets)),bool)
    for j in np.flatnonzero(ov.max(1)>=.5):
        row=ov[j]
        ok=(row[None]>=thresholds[:,None])&(~used)&(~crowd)
        yes=ok.any(1)
        if yes.any():
            best=len(row)-1-(row*ok)[:,::-1].argmax(1)
            used[yes,best[yes]]=True
            labels[j,yes]=1
        if crowd.any():
            labels[j,(~yes)&(row[crowd].max()>=thresholds)]=-1
    return labels

def inference(net,weight,start,end,cut=.001):
    w=weight.cuda()
    data=[]
    for j in range(start,end,40):
        stop=min(j+40,end)
        if net=="detr":
            z=F.linear(dh[j:stop].cuda(),w[0,:,:-1],w[0,:,-1])
            score,k=z.softmax(-1)[:,:,cats].max(-1)
        else:
            h=torch.from_numpy(yh[j:stop]).cuda()
            z=torch.cat([F.linear(v,u[:,:-1],u[:,-1]) for v,u in zip(h.split(levels,1),w)],1)
            score,k=z.sigmoid().max(-1)
        score,k=score.cpu(),k.cpu()
        for i,s,key in zip(range(j,stop),score,k):
            if net=="detr":
                ix=s.argsort(descending=True,stable=True)
                b=db[i,ix].clone()
            else:
                ix=torch.where(s>cut)[0]
                b=yb[i,ix].clone()
                select=nms(b+key[ix,None].float()*4096,s[ix],.7)[:100]
                ix=ix[select]
                b=b[select]
            b[:,2:]-=b[:,:2]
            label=key[ix].numpy()
            boxes=b.numpy()
            target=match(i,boxes,label)
            data.append((i,ix.numpy(),label,s[ix].numpy(),target,boxes))
    return data

def flatten(data):
    i=np.repeat([r[0] for r in data],[len(r[1]) for r in data])
    return (i,*[np.concatenate([r[j] for r in data]) for j in range(1,6)])

def ap(data):
    i,ix,k,p,y,boxes=flatten(data)
    total=denom[[r[0] for r in data]].sum(0)
    precision=[]
    recall=[]
    for c in np.flatnonzero(total):
        rows=np.flatnonzero(k==c)
        sel=rows[np.lexsort((np.array(ids)[i[rows]],-p[rows]))]
        if len(sel)==0:
            precision.append(np.zeros(10))
            recall.append(np.zeros(10))
            continue
        v=y[sel]
        tp=np.cumsum(v==1,0)
        valid=np.cumsum(v>=0,0)
        r=tp/total[c]
        pr=tp/np.maximum(valid,1)
        pr=np.maximum.accumulate(pr[::-1],axis=0)[::-1]
        pr=np.vstack([pr,np.zeros(10)])
        at=np.stack([pr[np.searchsorted(r[:,j],np.linspace(0,1,101)),j] for j in range(10)])
        precision.append(at.mean(1))
        recall.append(r[-1])
    per=np.mean(precision,0)
    return 100*np.array([per.mean(),per[0],per[5],per[8],np.mean(recall)])

def readout(net,data):
    i,ix,k,p,y,boxes=flatten(data)
    if net=="detr":
        h=dh[i,ix]
        lev=torch.zeros(len(h),dtype=torch.long)
        key=torch.tensor(cat[k])
    else:
        h=torch.from_numpy(yh[i,ix])
        lev=channel[ix]
        key=torch.tensor(k)
    x=F.pad(h,(0,1),value=1).to(device)
    return x,lev.to(device),key.to(device),torch.tensor(y,device=device),torch.tensor(i,device=device)

def project(net,x,level,k,w):
    if net=="detr":
        return x@w[0].T
    return (x*w[level,k]).sum(1)

def prob(net,data,w):
    x,lev,k,_,_=data
    z=project(net,x,lev,k,w.cuda())
    return (z.sigmoid() if net=="yolo" else z.softmax(1).gather(1,k[:,None]).flatten()).cpu().numpy()

def fit(net,x,level,k,t,mats):
    z=torch.stack([project(net,x,level,k,m) for m in mats]).contiguous()
    idx=torch.arange(len(t),device=device)
    def fg(theta):
        out=(torch.tensor(theta,dtype=z.dtype,device=device)@z.flatten(1)).reshape(z.shape[1:])
        if net=="detr":
            a=out[idx,k]
            out[idx,k]=-torch.inf
            logodds=a-out.logsumexp(1)
            g=-out.softmax(1)
            g[idx,k]=1
            g*= (logodds.sigmoid()-t)[:,None]
        else:
            logodds=out
            g=out.sigmoid()-t
        loss=F.binary_cross_entropy_with_logits(logodds.double(),t.double()).item()
        grad=(z.flatten(1)@g.flatten()/len(t)).double().cpu().numpy()
        return loss,grad
    ans=minimize(fg,[1.]+[0.]*(len(mats)-1),jac=True,method="L-BFGS-B",bounds=[(.05,5.)]+[(None,None)]*(len(mats)-1),options={"gtol":1e-6,"ftol":1e-11,"maxiter":80})
    if max(abs(ans.jac))>1e-3:
        print("optimizer",ans.message,ans.jac)
    return sum(a*v for a,v in zip(mats,ans.x)),ans.x

def target(y,t):
    v=y if t=="avg" else y[:,[t]]
    valid=(v>=0).sum(1)
    return (v==1).sum(1)/valid.clamp(min=1),valid>0

def train(net,data,t):
    x,lev,k,y,i=data
    truth,valid=target(y,t)
    w=(dw[None] if net=="detr" else yw).cuda()
    shift=torch.zeros_like(w)
    shift[:,:,-1]=1
    if net=="detr":
        shift[:,:,:]=0
        shift[:,91,-1]=1
    def solve(mask,mats):
        return fit(net,x[mask],lev[mask],k[mask],truth[mask],mats)
    first=valid&(i<1200)
    seed,_=solve(first,[w])
    full=torch.zeros_like(w)
    bias=torch.zeros_like(w)
    gain=torch.zeros_like(w)
    for j,a in enumerate(w):
        use=first&(lev==j)
        h=x[use]
        key=k[use]
        z=h@seed[j].T
        p=z.softmax(1) if net=="detr" else z.sigmoid()
        idx=torch.arange(len(h),device=device)
        err=truth[use]-p[idx,key]
        if net=="detr":
            z[idx,key]=-torch.inf
            v=-z.softmax(1)
        else:
            v=torch.zeros_like(z)
        v[idx,key]=1
        g=v*err[:,None]
        m=h[:,:-1].mean(0)
        r=g.T@(h[:,:-1]-m)
        full[j,:,:-1]=r
        bias[j,:,-1]=g.sum(0)
        gain[j,:,:-1]=a[:,:-1]*(a[:,:-1]*r).sum(0)
        for mat in [full,gain]:
            mat[j,:,-1]=-mat[j,:,:-1]@m
    for mat in [full,bias,gain]:
        zz=project(net,x[first],lev[first],k[first],mat)
        mat/=zz.square().mean().sqrt().clamp(min=1e-8)
    result={}
    for name,mats,mask in [("TS",[w],valid),("simple",[w,shift],valid),("direct",[w,full,bias,gain],valid&(i>=1200)),("plus",[w,shift,full,bias,gain],valid&(i>=1200))]:
        a,params=solve(mask,mats)
        cutoff=float(expit(logit(.001)*params[0]+(params[1] if name in ["simple","plus"] else 0)))
        result[name]=(a.cpu(),cutoff,params.tolist())
    return result

def load():
    global dh,db,yb,yh
    dh,db,yb=torch.load("boxes.pt",weights_only=True)
    yh=np.load("yolo.npy",mmap_mode="c")

if __name__=="__main__":
    load()
    for net,w in [("detr",dw[None]),("yolo",yw)]:
        data=inference(net,w,0,5000)
        torch.save(data,net+"_raw.pt")
        print(net,"raw",ap(data[2500:]),flush=True)
        a=readout(net,data[:2000])
        pack={}
        for t in ["avg",0,5,8]:
            pack[t]=train(net,a,t)
            print(net,t,pack[t]["direct"][2],flush=True)
        torch.save(pack,net+"_fit.pt")
