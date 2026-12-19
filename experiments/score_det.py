import csv
import json
from scipy.special import expit,logit
from scipy.optimize import minimize
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
import detect as d

scores=[]
aprows=[]
ci=[]
guard={}
def loss(p,y):
    p=np.clip(p,1e-10,1-1e-10)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def parse(y,t):
    v=y if t=="avg" else y[:,[t]]
    valid=(v>=0).sum(1)
    return (v==1).sum(1)/valid.clip(1),valid>0

def stats(net,method,scope,p,data,targets):
    i,ix,k,raw,y,boxes=d.flatten(data)
    for t in targets:
        a,valid=parse(y,t)
        ok=valid
        x=p[ok].astype(float)
        z=a[ok]
        bins=np.minimum((x*20).astype(int),19)
        ece=np.abs(np.bincount(bins,weights=x-z)).sum()/len(z)
        scores.append([net,method,scope,str(t),len(x),loss(x,z).mean(),((x-z)**2).mean(),x.mean(),z.mean(),ece])
    a,valid=parse(y,"avg")
    return loss(p.astype(float),a)*valid

def record(net,name,data,scope):
    result=d.ap(data)
    aprows.append([net,name,scope,sum(len(r[1]) for r in data),*result])
    print(net,name,scope,aprows[-1][3:],flush=True)
    return result[0]

def calibrators(train,test,t):
    _,_,k,p,y,_=d.flatten(train)
    i,_,j,q,_,_=d.flatten(test)
    a,valid=parse(y,t)
    a=a[valid]
    x=p[valid].astype(float)
    iso=IsotonicRegression(y_min=1e-6,y_max=1-1e-6,out_of_bounds="clip").fit(x,a)
    r=logit(x.clip(1e-10,1-1e-10))
    def fun(v):
        b=expit(v[0]*r+v[1])
        return loss(b,a).mean(),np.array([np.mean((b-a)*r),np.mean(b-a)])
    v=minimize(fun,[1.,0.],jac=True,bounds=[(.001,None),(None,None)]).x
    return {"isotonic":iso.predict(q),"platt":expit(v[0]*logit(q.astype(float).clip(1e-10,1-1e-10))+v[1])}

def run(net):
    data=torch.load(net+"_raw.pt",weights_only=False)
    pack=torch.load(net+"_fit.pt",weights_only=False)
    hold=data[2000:2500]
    test=data[2500:]
    z=d.readout(net,hold)
    choice={}
    gate=record(net,"raw",hold,"guard")
    y,valid=parse(d.flatten(hold)[4],"avg")
    choice["raw"]=loss(d.flatten(hold)[3][valid].astype(float),y[valid]).mean()
    for key,(w,cut,theta) in pack["avg"].items():
        sample=d.inference(net,w,2000,2500,cut)
        ap=record(net,key,sample,"guard")
        if ap>=gate-1e-10:
            choice[key]=loss(d.prob(net,z,w)[valid].astype(float),y[valid]).mean()
    guard[net]=min(choice,key=choice.get)
    print("choice",net,guard,choice,flush=True)
    mass={}
    i,_,_,raw,y,_=d.flatten(test)
    valid=parse(y,"avg")[1]
    obs=d.readout(net,test)
    record(net,"raw",test,"test")
    targets=["avg",*range(10)]
    mass["raw"]=stats(net,"raw","fixed",raw,test,targets)
    for t,models in pack.items():
        subset=targets if t=="avg" else [t]
        for key,p in calibrators(data[:2000],test,t).items():
            label=key if t=="avg" else key+"_"+str(t)
            diff=stats(net,label,"fixed",p,test,subset)
            if t=="avg":
                mass[key]=diff
        for key,(w,cut,theta) in models.items():
            label=key if t=="avg" else key+"_"+str(t)
            pred=d.prob(net,obs,w)
            diff=stats(net,label,"fixed",pred,test,subset)
            if t=="avg":
                mass[key]=diff
                a,mask=parse(y,"avg")
                for scope,keep in [("raw25",raw>=.25),("top10",np.concatenate([np.arange(len(r[1]))<10 for r in test]))]:
                    f=keep&mask
                    scores.append([net,key,scope,"avg",f.sum(),loss(pred[f].astype(float),a[f]).mean(),np.mean((pred[f]-a[f])**2),pred[f].mean(),a[f].mean(),""])
            if t=="avg" or key=="direct":
                output=d.inference(net,w,2500,5000,cut)
                record(net,label,output,"test")
                stats(net,label,"own",d.flatten(output)[3],output,subset)
                if t=="avg" and key in ["direct",guard[net],"simple"]:
                    torch.save(output,net+"_"+key+"_test.pt")
    rng=np.random.default_rng(550)
    boot=rng.multinomial(2500,np.full(2500,1/2500),size=2000).astype(float)
    den=boot@np.bincount(i-2500,weights=valid,minlength=2500)
    for key in ["direct","plus",guard[net],"simple"]:
        for base in ["raw","TS","simple","platt","isotonic"]:
            delta=mass[base]-mass[key]
            samples=boot@np.bincount(i-2500,weights=delta,minlength=2500)/den
            ci.append([net,key,base,delta.sum()/valid.sum(),*np.quantile(samples,[.025,.975]),100*delta.sum()/mass[base].sum()])
    for file,header,rows in [("det_scores",["net","method","scope","target","count","log","brier","mean","rate","ece20"],scores),("ap",["net","method","split","count","map","ap50","ap75","ap90","ar100"],aprows),("det_ci",["net","method","base","gain","lower","upper","percent"],ci)]:
        with open(file+".csv","w") as f:
            writer=csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    with open("guard.json","w") as f:
        json.dump(guard,f)
d.load()
for net in ["detr","yolo"]:
    run(net)
