import csv
import numpy as np
import matplotlib.pyplot as plt

def rows(file):
    with open(file+".csv") as f:
        return list(csv.DictReader(f))

plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.spines.bottom":False,"axes.spines.left":False,"text.color":"#182C39","xtick.color":"#536875","ytick.color":"#182C39"})
green="#006D68"
rust="#AF421A"
grey="#e6ebed"
fig,axs=plt.subplots(1,2,figsize=(12,5.4))
fig.subplots_adjust(left=.16,right=.965,wspace=.75,top=.705,bottom=.22)
fig.text(.025,.91,"Does direct correctness transfer?",fontsize=20,weight="bold")
fig.text(.025,.835,"Left shows changes to detection ranking. Right shows changes in confidence about the original answer.",fontsize=11)
ap={(r["model"],r["method"]):float(r["map"]) for r in rows("official")}
raw=rows("general")
a=axs[0]
a.set_title("COCO   /   change in mAP points",fontsize=12,weight="bold",loc="left",pad=14)
b=axs[1]
b.set_title("Transfer   /   log loss reduction (%)",fontsize=12,weight="bold",loc="left",pad=14)
for ax in axs:
    ax.axvline(0,color="#536875",lw=1)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=grey)
    ax.invert_yaxis()
for j,(key,label) in enumerate([("direct","Direct"),("plus","Direct + offset"),("simple","Simple")]):
    for t,(model,title) in enumerate([("detr","DETR"),("yolo","YOLO")]):
        diff=ap[model,key]-ap[model,"raw"]
        y=j*2+t
        a.barh(y,diff,color=green if diff>=0 else rust,height=.55)
        a.text(diff+.003 if diff>=0 else diff-.003,y,f"{diff:+.3f}" if abs(diff)>.0005 else "≈ 0",va="center",ha="left" if diff>=0 else "right",size=9)
a.set_yticks(range(6),[f"{x} · {y}" for x in ["Direct","Direct + offset","Simple"] for y in ["DETR","YOLO"]],fontsize=9)
a.set_xlim(-.063,.093)
a.set_xticks([-.05,0,.05])
vals={(r["model"],r["domain"],r["method"]):float(r["loss"]) for r in raw}
cases=[("resnet","in"),("resnet","v2"),("vit","in"),("vit","v2"),("gpt2","wiki"),("gpt2","news"),("distil","wiki"),("distil","news")]
for j,(net,domain) in enumerate(cases):
    diff=100*(1-vals[net,domain,"direct"]/vals[net,domain,"temp"])
    b.barh(j,diff,color=green if diff>=0 else rust,height=.55)
    b.text(diff+.45 if diff>=0 else diff-.45,j,f"{diff:+.2f}" if abs(diff)>.005 else "≈ 0",va="center",ha="left" if diff>=0 else "right",size=9)
b.set_yticks(range(8),["ResNet · ImageNet","ResNet · V2","ViT · ImageNet","ViT · V2","GPT-2 · WikiText","GPT-2 · News","DistilGPT-2 · WikiText","DistilGPT-2 · News"],fontsize=9)
b.set_xlim(-15.5,10.5)
b.set_xticks([-10,-5,0,5,10])
fig.text(.025,.086,"Positive is better. COCO compares with the original detector. Transfer compares with fixed-answer temperature scaling.",fontsize=10)
fig.text(.025,.035,"COCO uses 2,500 held-out images. News is AG News. The language task evaluates the next token, not factual accuracy.",color="#536875",fontsize=9)
fig.savefig("comparison.png",dpi=145)
fig.savefig("comparison.pdf")


