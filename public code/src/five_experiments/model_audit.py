"""Architecture audit with the same trials, offsets, splits and fit budget."""

import argparse

from common import OUT, assign, summarize, unit_scores
from dose_surface import splits

import numpy as np
import pandas as pd
import torch
from braindecode import models

ARCH = ("EEGNet","FBCNet","ShallowFBCSPNet","Deep4Net","EEGConformer")


def fit(name, source, slots, target, seed, epochs, dataset):
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(source.wave[np.arange(len(slots)),slots]).to(device, dtype=torch.float32)
    y = torch.from_numpy(source.y).to(device, dtype=torch.long)
    val = torch.from_numpy(target.wave.reshape(-1,*target.wave.shape[-2:])).to(device, dtype=torch.float32)
    channels, times = x.shape[-2:]
    kwargs = {"n_chans": channels, "n_times": times, "n_outputs": 2, "sfreq": 100}
    if dataset == "p300":
        # Common upsampling for architecture compatibility; it adds no signal bandwidth.
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        kwargs.update(n_times=2*times, sfreq=240)
        if name in ("ShallowFBCSPNet", "EEGConformer"):
            kwargs.update(filter_time_length=12,pool_time_length=30,pool_time_stride=10)
        if name == "FBCNet":
            kwargs.update(n_bands=[(2,6),(6,10),(10,14),(14,18),(18,24),(24,30)])
    elif name == "FBCNet":
        kwargs.update(n_bands=8)
    model = getattr(models,name)(**kwargs).to(device)
    count = sum(w.numel() for w in model.parameters())
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    weights = len(y) / (2*torch.bincount(y))
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(x),device=device).split(128):
            if len(ids)<2:
                continue
            opt.zero_grad(set_to_none=True)
            score = model(x[ids])
            loss = torch.nn.functional.cross_entropy(score,y[ids],weight=weights)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        batches = [model(torch.nn.functional.interpolate(chunk, scale_factor=2, mode="linear",align_corners=False)
                         if dataset=="p300" else chunk) for chunk in val.split(128)]
        logits = torch.cat(batches)
        prediction = (logits[:,1]-logits[:,0]).cpu().numpy().reshape(-1,3)
    assert np.isfinite(prediction).all()
    return prediction,count


def run(dataset,names,epochs):
    for name in names:
        dfs = []
        for task,fold,source,target in splits(dataset,5 if dataset=="p300" else 7,full=True):
            seed = 66103 + fold
            results = {}
            for condition,rho in (("associated",.35),("independent",0.)):
                phase = assign(source.y,source.block,rho,seed)
                results[condition],count = fit(name,source,phase,target,seed,epochs,dataset)
            frame=unit_scores(target,results,.35,seed+3000)
            dfs.append(frame.assign(task=task,fold=fold,architecture=name,parameters=count,epochs=epochs))
            print(dataset,name,fold,"scored",flush=True)
        evals=pd.concat(dfs,ignore_index=True)
        evals.to_csv(OUT/f"03_{dataset}_{name}_units.csv",index=False)
        estimates=summarize(evals,["task","architecture","parameters","epochs"])
        estimates.to_csv(OUT/f"03_{dataset}_{name}_summary.csv",index=False)
        print(estimates.to_string(index=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=("mcd","physio","p300"))
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--models",nargs="+",choices=ARCH,default=ARCH)
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.dataset,args.models,args.epochs)
