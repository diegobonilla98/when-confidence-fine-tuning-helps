import csv
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import GPT2Model
import extract as e
from install_weights import apply_readout

def loss(z,k,y):
    l=z.log_softmax(1).gather(1,k[:,None]).flatten().double()
    return torch.where(k==y,-l,-torch.log1p(-l.exp().clamp(max=1-1e-14)))

@torch.inference_mode()
def run():
    det,yol=e.setup()
    for arch,net in [("detr",det),("yolo",yol)]:
        for method in ["simple","direct","plus"]:
            apply_readout(net,arch,method)
            layers=[net.class_embed] if arch=="detr" else [s[-1] for s in net.model[-1].cv3]
            val=torch.stack([torch.cat([l.weight.flatten(1),l.bias[:,None]],1) for l in layers])
            a=torch.load(arch+"_fit.pt",weights_only=False)["avg"][method][0]
            assert torch.equal(a,val.cpu())
        print(arch,"installer verified")
    tokenizer=Tokenizer.from_file("../gpt2/tokenizer.json")
    isword=torch.tensor([any(char.isalpha() for char in tokenizer.decode([k])) for k in range(50257)],device="cuda")
    rows=[]
    for name,file in [("gpt2","../gpt2"),("distil","distil")]:
        sets,w,layer=torch.load(name+".pt",map_location="cpu",weights_only=True)
        net=GPT2Model.from_pretrained(file).cuda().eval()
        w=w.cuda()
        state=torch.load(name+"_direct.pt",map_location="cuda",weights_only=True)
        a=state["weight"]/layer["weight"].cuda()
        c=state["bias"]-a*layer["bias"].cuda()
        tokens=torch.arange(2048,device="cuda").view(16,128)
        h=net(tokens,use_cache=False).last_hidden_state
        net.ln_f.load_state_dict(state)
        r=net(tokens,use_cache=False).last_hidden_state
        err=float((h*a+c-r).abs().max())
        print(name,"max layer error",err)
        assert err<.0005
        for split,(features,y,groups) in zip(["wiki","news"],sets[1:]):
            output=[]
            for x,yy in zip(features.cuda().split(256),y.cuda().split(256)):
                z=x@w.T
                new=(x*a+c)@w.T
                ref=z.argmax(1)
                selected=new.argmax(1)
                output.append(torch.stack([isword[ref],loss(z,ref,yy),loss(new,ref,yy),ref==yy,selected==yy],1).cpu().numpy())
            q=np.concatenate(output)
            for value in [0,1]:
                part=q[q[:,0]==value]
                rows.append([name,split,value,len(part),*part[:,1:].mean(0)])
    with open("tokens.csv","w") as f:
        writer=csv.writer(f)
        writer.writerow(["model","set","original_answer_has_letter","n","raw_loss","direct_loss","raw_accuracy","updated_accuracy"])
        writer.writerows(rows)

run()
