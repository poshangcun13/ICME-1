"""Frozen EEGPT encoder probe, comparing verified released weights to random weights."""

import hashlib
import json
import sys
from zipfile import ZipFile

from common import OUT, ROOT, Trials, assign, ridge_fit, score_linear, summarize, unit_scores
from dose_surface import splits
from prepare_eeg import DATA

import numpy as np
import pandas as pd
import torch
from braindecode.models import EEGPT
from safetensors.torch import load_file


def montage():
    archive=DATA/"BCI III A"/"subject_A"/"BCI_Comp_III_Wads_2004.zip"
    with ZipFile(archive) as z:
        rows=z.read("BCI_Comp_III_Wads_2004/eloc64.txt").decode().splitlines()
    names=[r.split()[-1].rstrip(".").upper() for r in rows if r.strip()]
    assert len(names)==64
    metadata=json.loads((ROOT/"cache"/"eegpt-mirror-config.json").read_text())
    pretrain_montage={x["ch_name"] for x in metadata["chs_info"]}-{ "AF7","AF8","PO5","PO6"}
    indexes=[i for i,n in enumerate(names) if n in pretrain_montage]
    return indexes,[{"ch_name":names[i]} for i in indexes]


def sample(trials, seed):
    rng=np.random.default_rng(seed)
    kept=[]
    for block in np.unique(trials.block):
        for label, count in ((1,8),(0,40)):
            rows=np.flatnonzero((trials.block==block)&(trials.y==label))
            kept.extend(rng.choice(rows,count,replace=False))
    i=np.sort(kept)
    return Trials(trials.wave[i],trials.y[i],trials.block[i],trials.cluster[i])


def encode(model,trials,indexes):
    waves=trials.wave.reshape(-1,*trials.wave.shape[-2:])
    views=[]
    with torch.inference_mode():
        for start in range(0,len(waves),32):
            x=torch.from_numpy(waves[start:start+32,indexes,:]).to("cuda",dtype=torch.float32)
            x=torch.nn.functional.interpolate(x,size=115,mode="linear",align_corners=False)
            x=torch.nn.functional.pad(x,(0,13))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model(x)
            views.append(z.float().mean(dim=2).flatten(1).cpu().numpy())
    return np.concatenate(views).reshape(len(trials.y),3,-1)


def main():
    path=ROOT/"cache"/"eegpt-mirror.safetensors"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="fb34c20609983324679b9534f9d17a2289a232d0276dd2b8b7d5b088f876f621"
    weights={k:v for k,v in load_file(path).items() if k.startswith("target_encoder.")}
    indexes,chs=montage()
    frames=[]
    for pretrain in ("random_frozen","pretrained_frozen"):
        torch.manual_seed(4913)
        model=EEGPT(n_outputs=1,n_chans=len(chs),n_times=128,sfreq=256,chs_info=chs,
                    chan_proj_type="none",return_encoder_output=True,patch_stride=64)
        if pretrain=="pretrained_frozen":
            model.load_state_dict(weights,strict=True)
        model.eval().cuda()
        for task,fold,tr,te in splits("p300",5,full=True):
            source,target=sample(tr,1213),sample(te,3739)
            del tr,te
            x,t=encode(model,source,indexes),encode(model,target,indexes)
            scores={}
            for name,rho in (("associated",.35),("independent",0.)):
                sl=assign(source.y,source.block,rho,66103)
                fitted=ridge_fit(x[np.arange(len(source.y)),sl],source.y)
                scores[name]=score_linear(t,fitted)
            rows=unit_scores(target,scores,.35,69103)
            frames.append(rows.assign(task=task,fold=fold,architecture="EEGPT",initialization=pretrain,
                                      channels=len(chs),train_trials=len(source.y),test_trials=len(target.y)))
            print(pretrain,task,"scored",flush=True)
    full=pd.concat(frames,ignore_index=True)
    full.to_csv(OUT/"03_p300_EEGPT_units.csv",index=False)
    summarize(full,["task","architecture","initialization","channels","train_trials","test_trials"]).to_csv(
        OUT/"03_p300_EEGPT_summary.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
