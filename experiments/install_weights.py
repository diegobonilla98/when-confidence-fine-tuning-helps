from pathlib import Path
import json
import torch

folder=Path(__file__).resolve().parent

def apply_readout(network,architecture,method="simple"):
    if architecture not in {"detr","yolo"} or method not in {"simple","direct","plus"}:
        raise ValueError("Unknown architecture or method")
    metadata=json.loads((folder/"heads.json").read_text())[architecture+"_"+method]
    layers=[network.class_embed] if architecture=="detr" else [block[-1] for block in network.model[-1].cv3]
    states=torch.load(folder/(architecture+"_"+method+"_heads.pt"),map_location="cpu",weights_only=True)
    if len(layers)!=len(states):
        raise ValueError("Incompatible classifier")
    for layer,state in zip(layers,states):
        layer.load_state_dict(state,strict=True)
    return metadata["cutoff"]
