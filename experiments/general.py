import csv
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(3)
scores=[]
intervals=[]
def odds(z,k):
    j=torch.arange(len(k),device=k.device)
    a=z[j,k]
    z[j,k]=-torch.inf
    return a-z.logsumexp(1)

def fit(bases,y,nll=False):
    pred=bases[0].argmax(1)
    target=(pred==y).float()
    j=torch.arange(len(y),device=y.device)
    def fg(theta):
        x=bases[0]*float(theta[0])
        for a,b in zip(theta[1:],bases[1:]):
            x.add_(b,alpha=float(a))
        if nll:
            l=F.cross_entropy(x,y,reduction="none").double().mean()
            g=x.softmax(1)
            g[j,y]-=1
        else:
            m=odds(x,pred)
            l=F.binary_cross_entropy_with_logits(m.double(),target.double())
            g=-x.softmax(1)
            g[j,pred]=1
            g*= (m.sigmoid()-target)[:,None]
        return l.item(),np.array([torch.dot(g.flatten(),a.flatten()).item()/len(y) for a in bases])
    res=minimize(fg,[1.]+[0.]*(len(bases)-1),jac=True,method="L-BFGS-B",bounds=[(.05,5.)]+[(None,None)]*(len(bases)-1),options={"gtol":1e-6,"ftol":1e-11})
    print("fit",res.x,res.jac,flush=True)
    return res.x

def diagnostics(z):
    top=z.topk(2).values
    m=odds(z.clone(),z.argmax(1))
    return torch.stack([m,m.sigmoid(),top[:,0]-top[:,1],top[:,0]-z.mean(1),z.std(1),-(z.softmax(1)*z.log_softmax(1)).sum(1)],1).cpu().numpy()

def test(model,domain,group,measured):
    _,g=np.unique(group,return_inverse=True)
    n=g.max()+1
    boot=np.random.default_rng(945).multinomial(n,np.full(n,1/n),size=2000).astype(float)
    den=boot@np.bincount(g)
    for key,v in measured.items():
        scores.append([model,domain,key,len(g),n,*v.mean(0)])
        if key=="direct":
            continue
        diff=v-measured["direct"]
        summed=np.zeros((n,diff.shape[1]))
        np.add.at(summed,g,diff)
        low,high=np.quantile((boot@summed)/den[:,None],[.025,.975],axis=0)
        for j,label in enumerate(columns):
            intervals.append([model,domain,key,label,diff[:,j].mean(),low[j],high[j]])

def run(name):
    lang=name in ["gpt2","distil"]
    if lang:
        sets,w,layer=torch.load(name+".pt",weights_only=True,map_location="cpu")
        h,y,g=sets[0]
        cut=int(torch.where(g>=int(len(set(g.tolist()))*.6))[0][0])
        tests=list(zip(["wiki","news"],sets[1:]))
        w=w.cuda()
        b=torch.zeros(len(w),device="cuda")
    else:
        h,w,b,y=torch.load(name+"_fit_images.pt",weights_only=True)
        
        w,b=w.cuda(),b.cuda()
        cut=3200
        tests=[]
        for key in ["in","v2"]:
            r,v,gt,ids=torch.load(key+".pt",weights_only=True)
            tests.append((key,(r if name=="resnet" else v,gt,np.arange(len(gt)))))
    h,y=h.cuda(),y.cuda()
    z=F.linear(h,w,b)
    print(name,len(y),cut,flush=True)
    ts=fit([z],y)[0]
    ce=fit([z],y,True)[0]
    first=fit([z[:cut]],y[:cut])[0]
    clean=np.concatenate([diagnostics(a) for a in z.split(400)])
    scaler=StandardScaler().fit(clean)
    lr=LogisticRegression(C=.1,max_iter=500).fit(scaler.transform(clean),(z.argmax(1)==y).cpu().numpy())
    j=torch.arange(cut,device="cuda")
    k=z[:cut].argmax(1)
    x=z[:cut]*float(first)
    residual=(k==y[:cut]).float()-odds(x,k).sigmoid()
    v=-x.softmax(1)
    v[j,k]=1
    v*=residual[:,None]
    del x
    mu=h[:cut].mean(0)
    if lang:
        grad=v@w
        scale=(grad*(h[:cut]-mu)).sum(0)
        shift=grad.sum(0)
        ds=[(scale,-mu*scale),(torch.zeros_like(scale),shift)]
        directions=[(h[cut:]*a+c)@w.T for a,c in ds]
    else:
        m=v.T@(h[:cut]-mu)
        d=w*(m*w).sum(0)
        ds=[(m,-m@mu),(torch.zeros_like(m),v.sum(0)),(d,-d@mu)]
        directions=[F.linear(h[cut:],a,c) for a,c in ds]
    del v
    def norm(a):
        return a.std(1).square().mean().sqrt().clamp(min=1e-8)
    norms=[norm(a) for a in directions]
    for v,l in zip(directions,norms):
        v.div_(l)
    coef=fit([z[cut:],*directions],y[cut:])
    del z,directions,v
    a=float(coef[0])*(torch.ones_like(mu) if lang else w)
    c=torch.zeros_like(mu) if lang else b*float(coef[0])
    for (da,dc),l,u in zip(ds,norms,coef[1:]):
        a+=da*(float(u)/l)
        c+=dc*(float(u)/l)
    if lang:
        new={"weight":layer["weight"].cuda()*a,"bias":layer["bias"].cuda()*a+c}
    else:
        new={"weight":a,"bias":c}
    torch.save({k:v.cpu() for k,v in new.items()},name+"_direct.pt")
    for key,(f,target,groups) in tests:
        values={k:[] for k in ["raw","ce","temp","logistic","direct"]}
        for hh,yy in zip(f.cuda().split(384),target.cuda().split(384)):
            raw=F.linear(hh,w,b)
            direct=F.linear(hh*a+c,w,b) if lang else F.linear(hh,a,c)
            ref=raw.argmax(1)
            ok=(ref==yy).double()
            for method,p in [("raw",raw),("ce",raw*float(ce)),("temp",raw*float(ts)),("direct",direct)]:
                win=p.argmax(1)
                m=odds(p.clone(),ref).double()
                confidence=m.sigmoid()
                vals=torch.stack([F.binary_cross_entropy_with_logits(m,ok,reduction="none"),(confidence-ok)**2,confidence,ok,F.cross_entropy(p,yy,reduction="none"),win==yy,win!=ref],1)
                values[method].append(vals.cpu().numpy())
            q=torch.tensor(lr.decision_function(scaler.transform(diagnostics(raw))),device="cuda")
            blank=torch.full_like(ok,float("nan"))
            vals=torch.stack([F.binary_cross_entropy_with_logits(q,ok,reduction="none"),(q.sigmoid()-ok)**2,q.sigmoid(),ok,blank,blank,blank],1)
            values["logistic"].append(vals.cpu().numpy())
        test(name,key,groups,{k:np.concatenate(v) for k,v in values.items()})
    for file,header,rows in [("general",["model","domain","method","n","groups",*columns],scores),("general_ci",["model","domain","reference","metric","reference_minus_direct","low","high"],intervals)]:
        with open(file+".csv","w") as out:
            wr=csv.writer(out)
            wr.writerow(header)
            wr.writerows(rows)

columns=["loss","brier","confidence","rate","nll","accuracy","changed"]
with torch.no_grad():
    for net in ["resnet","vit","gpt2","distil"]:
        run(net)

