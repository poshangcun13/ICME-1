"""Patient-disjoint matched-marginal replication on MIT-BIH ECG beats."""

from concurrent.futures import ThreadPoolExecutor

from common import ROOT, OUT, Trials, assign, ridge_fit, score_linear, summarize, unit_scores

import numpy as np
import pandas as pd
import requests
from scipy import signal
import wfdb

BASE = "https://physionet.org/files/mitdb/1.0.0"
RAW = ROOT / "cache" / "mitdb"
LEVELS = (0, 40, 80, 140)


def get(url, path=None):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=35)
            r.raise_for_status()
            if path:
                path.write_bytes(r.content)
            return r.content
        except requests.RequestException as err:
            last = err
    raise last


def fetch(rec):
    for ext in ("hea", "atr", "dat"):
        name = f"{rec}.{ext}"
        target = RAW/name
        if not target.exists():
            get(f"{BASE}/{name}", target)


def dataset(rec, rng, amplitudes=LEVELS):
    header = wfdb.rdheader(str(RAW/rec))
    if "MLII" not in header.sig_name:
        return
    assert header.fs == 360
    annotation = wfdb.rdann(str(RAW/rec), "atr")
    record = wfdb.rdrecord(str(RAW/rec), channels=[header.sig_name.index("MLII")])
    trace = signal.sosfiltfilt(signal.butter(3, [0.5, 40], fs=360,btype="bandpass",output="sos"),
                              record.p_signal[:,0])
    locations, types = annotation.sample, np.asarray(annotation.symbol)
    valid = (locations > 136) & (locations < len(trace)-136)
    chosen = []
    for symbol in ("N","V"):
        can = np.flatnonzero((types == symbol) & valid)
        if len(can) < (80 if symbol == "N" else 12):
            return
        chosen.extend(rng.choice(can, min(500,len(can)), replace=False))
    picked = np.sort(chosen)
    centers, y = locations[picked], (types[picked]=="V").astype(int)
    # Exclude neighboring annotated beats from the union of all offset windows.
    beat_symbols = set("NLRBAaJSVrFejnE/fQ")
    beats = locations[np.isin(types, list(beat_symbols))]
    center_idx = np.searchsorted(beats, centers)
    left = centers - beats[np.maximum(center_idx - 1, 0)]
    right = beats[np.minimum(center_idx + 1,len(beats)-1)] - centers
    isolated = ((left > 133) | (center_idx == 0)) & ((right > 133) | (center_idx == len(beats)-1))
    segment = np.arange(-81,81)
    views = []
    for amplitude in amplitudes:
        wave = []
        step = round(amplitude*.36)
        for shift in (-step,0,step):
            x = trace[centers[:,None] + shift + segment]
            x = x - np.median(x,axis=1, keepdims=True)
            x = x.reshape(-1,54,3).mean(axis=-1)
            wave.append(x)
        views.append(np.stack(wave,axis=1).astype(np.float32))
    return dict(wave=np.stack(views, axis=1), y=y, isolated=isolated,
                group=np.full(len(y), 201 if rec == "202" else int(rec)))


def run():
    RAW.mkdir(exist_ok=True, parents=True)
    recs = get(f"{BASE}/RECORDS").decode().split()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, recs))
    rng = np.random.default_rng(93803)
    used = [(r,dataset(r,rng)) for r in recs]
    used = [(r,data) for r,data in used if data is not None]
    pd.DataFrame([dict(record=r, participant=int(d["group"][0]), beats=len(d["y"]),
                           pvc=int(d["y"].sum()), isolated=int(d["isolated"].sum()))
                  for r,d in used]).to_csv(OUT/"04_ecg_cohort.csv",index=False)
    data = {k: np.concatenate([d[k] for _,d in used]) for k in used[0][1]}
    all_units = []
    for outcome in ("all","isolated"):
        keep = np.ones(len(data["y"]),dtype=bool) if outcome=="all" else data["isolated"]
        group, y = data["group"][keep], data["y"][keep]
        eligible = [u for u in np.unique(group) if min(np.bincount(y[group==u], minlength=2))>=12]
        kept_units = np.isin(group, eligible)
        folds = np.array_split(np.random.default_rng(2214).permutation(eligible), 5)
        for fold, held in enumerate(folds):
            test = np.isin(group,held)
            train = kept_units & ~test
            for level, amplitude in enumerate(LEVELS):
                w = data["wave"][keep,level]
                source, target = w[train], w[test]
                results = {}
                for name, rho in (("associated",.35),("independent",0)):
                    slots = assign(y[train],group[train],rho,9271+fold)
                    fit = ridge_fit(source[np.arange(len(source)),slots],y[train])
                    results[name] = score_linear(target,fit)
                batch = unit_scores(Trials(target,y[test],group[test],group[test]),results,.35,5101+fold)
                all_units.append(batch.assign(task=outcome, amplitude_ms=amplitude,fold=fold))
    units = pd.concat(all_units,ignore_index=True)
    units.to_csv(OUT/"04_ecg_units.csv",index=False)
    output = summarize(units,["task","amplitude_ms"])
    output.to_csv(OUT/"04_ecg_summary.csv",index=False)
    print(output.to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
