import csv
import numpy as np
import torch
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logit,expit
import detect as d

def prepare(data):
    i,ix,k,p,y,b=d.flatten(data)
    valid=(y>=0).sum(1)
    t=(y==1).sum(1)/valid.clip(1)
    w,h=np.array([d.dims[d.ids[j]] for j in i]).T
    cx,cy,width,height=b.T
    z=logit(p.astype(float).clip(1e-8,1-1e-8))
    box=np.column_stack([(cx+width*.5)/w,(cy+height*.5)/h,np.log((width+.1)/w),np.log((height+.1)/h)])
    rank=np.concatenate([np.arange(len(r[1])) for r in data])
    ok=valid>0
    return i[ok],k[ok],z[ok],box[ok],t[ok],rank[ok]

def design(k,z,box,geo):
    one=sparse.csr_matrix((np.ones(len(z)),(np.arange(len(z)),k)),shape=(len(z),80))
    blocks=[np.column_stack([np.ones(len(z)),z]),one,one.multiply(((z+4)/3)[:,None])]
    if geo:
        blocks.extend([box,box**2,box*((z+4)/3)[:,None]])
    return sparse.hstack(blocks).tocsr()

def calc(x,t,penalty):
    def fg(v):
        p=x@v
        return np.logaddexp(0,p).sum()-t@p+.5*penalty@(v**2),x.T@(expit(p)-t)+penalty*v
    r=minimize(fg,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options=dict(maxiter=600,ftol=1e-11))
    print(r.success,r.nit,flush=True)
    return r.x

rows=[]
for net in ["detr","yolo"]:
    data=torch.load(net+"_raw.pt",weights_only=False)
    _,k,z,b,t,_=prepare(data[:2000])
    i,key,r,box,y,rank=prepare(data[2500:])
    m=b.mean(0)
    s=b.std(0)
    result={"raw":expit(r)}
    for geo in [False,True]:
        mat=design(k,z,(b-m)/s,geo)
        v=calc(mat,t,np.r_[0.,0.,np.full(mat.shape[1]-2,10.)])
        pred=expit(design(key,r,(box-m)/s,geo)@v)
        result["geometry" if geo else "classwise"]=pred
    for name,p in result.items():
        for scope,use in [("all",rank>=0),("top10",rank<10),("raw25",expit(r)>=.25)]:
            q=p[use].clip(1e-10,1-1e-10)
            target=y[use]
            rows.append([net,name,scope,len(q),np.mean(-target*np.log(q)-(1-target)*np.log1p(-q)),np.mean((q-target)**2),q.mean(),target.mean()])
with open("controls.csv","w") as f:
    writer=csv.writer(f)
    writer.writerow(["net","method","subset","n","loss","brier","mean","rate"])
    writer.writerows(rows)
