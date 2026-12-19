import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
import torch
import torchvision.models as m
import torchvision.transforms.functional as T
from PIL import Image
from transformers import GPT2Model
from tokenizers import Tokenizer

torch.set_num_threads(3)
def read(b):
    im=Image.open(io.BytesIO(b)).convert("RGB")
    return T.pil_to_tensor(T.center_crop(T.resize(im,256),224))

def originals(shards):
    for j in shards:
        file=pq.ParquetFile(f"/mnt/hdd/ImageNet1k/data/validation-{j:05d}-of-00014.parquet")
        for group in file.iter_batches(batch_size=64):
            for row in group.to_pylist():
                yield row["image"]["bytes"],row["label"]

def shifted():
    with tarfile.open("imv2.tar.gz") as tar:
        for entry in tar:
            f=Path(entry.name)
            if entry.isfile() and f.suffix.lower() in [".jpg",".jpeg"] and f.parent.name.isdigit():
                yield tar.extractfile(entry).read(),int(f.parent.name)

def classify():
    spec=json.loads(Path("split.json").read_text())
    seen=set(spec["excluded"])
    def calibration():
        wanted=set(spec["fit"])
        for data,label in originals([9,10,11]):
            if hashlib.sha256(data).hexdigest() in wanted:
                yield data,label
    nets=[m.resnet50(weights="DEFAULT"),m.vit_b_16(weights="DEFAULT")]
    heads=[nets[0].fc,nets[1].heads.head]
    nets[0].fc=torch.nn.Identity()
    nets[1].heads.head=torch.nn.Identity()
    nets=[v.cuda().eval() for v in nets]
    with ThreadPoolExecutor(5) as pool:
        for key,ds in [("fit",calibration()),("in",originals([12,13])),("v2",shifted())]:
            a,b,labels,hashes=[],[],[],[]
            batch=[]
            def run():
                x=torch.stack(list(pool.map(read,batch))).cuda().float()/255
                x=T.normalize(x,[0.485,0.456,0.406],[0.229,0.224,0.225])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    a.append(nets[0](x).float().cpu())
                    b.append(nets[1](x).float().cpu())
                batch.clear()
            for data,label in ds:
                source=hashlib.sha256(data).hexdigest()
                if source in seen:
                    continue
                seen.add(source)
                labels.append(label)
                hashes.append(source)
                batch.append(data)
                if len(batch)==64:
                    run()
                    if len(labels)%2048==0:
                        print(key,len(labels),flush=True)
            if batch:
                run()
            print(key,len(labels),len(set(labels)),flush=True)
            if key=="fit":
                assert hashes==spec["fit"]
                for name,rows,head in zip(["resnet","vit"],[a,b],heads):
                    torch.save((torch.cat(rows),head.weight.detach(),head.bias.detach(),torch.tensor(labels)),name+"_fit_images.pt")
                continue
            torch.save((torch.cat(a),torch.cat(b),torch.tensor(labels),hashes),key+".pt")

def language():
    tokenizer=Tokenizer.from_file("../gpt2/tokenizer.json")
    sets=[]
    for file in ["validation.parquet","../wiki.parquet","news.parquet"]:
        lines=pq.read_table(file)["text"].to_pylist()
        snippets=[]
        if file=="news.parquet":
            snippets=lines
        else:
            for line in lines:
                if re.fullmatch(r" = [^=]+ =\s*",line):
                    snippets.append("")
                if snippets:
                    snippets[-1]+=line
        x=[]
        groups=[]
        for i,doc in enumerate(snippets):
            ids=tokenizer.encode(doc).ids
            step=32 if file=="news.parquet" else 128
            for j in range(0,len(ids)-step,step):
                x.append(ids[j:j+step+1])
                groups.append(i)
                if file=="news.parquet":
                    break
        sets.append((torch.tensor(x),torch.tensor(groups)))
        print(file,len(x),len(set(groups)),flush=True)
    for name,file in [("gpt2","../gpt2"),("distil","distil")]:
        model=GPT2Model.from_pretrained(file).eval().cuda()
        out=[]
        for x,groups in sets:
            positions=torch.arange(15,x.shape[1]-1,16) if x.shape[1]>40 else torch.tensor([31])
            h=torch.cat([model(row[:,:-1].cuda(),use_cache=False).last_hidden_state[:,positions].cpu() for row in x.split(48)])
            out.append((h.flatten(0,1),x[:,positions+1].flatten(),groups.repeat_interleave(len(positions))))
        torch.save((out,model.wte.weight.detach().cpu(),model.ln_f.state_dict()),name+".pt")

with torch.inference_mode():
    if not Path("distil.pt").exists():
        language()
    if not Path("v2.pt").exists():
        classify()



