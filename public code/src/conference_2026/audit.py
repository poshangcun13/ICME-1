"""Assign matched offsets and audit five frozen conference encoders."""

import argparse
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "five_experiments"))
from common import Trials, assign, ridge_fit, score_linear, summarize, unit_scores
from dose_surface import load
from evaluate_eeg import p300_official_labels
from prepare_eeg import DATA
from time_regions import nested_subject_splits



OUT = HERE / "results"
CACHE = HERE / "features"
ARCHITECTURES = ("steegformer", "brainpro", "leaf", "tfm", "codebrain")
DATASETS = ("mcd", "physio", "p300")
DOSES = {"mcd": 220., "physio": 220., "p300": 100/3}


def channel_names(dataset):
    if dataset == "mcd":
        # Sensor order for the MCD-EEG arrays. No additional recordings required.
        return ("FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 "
                "FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 "
                "P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 O1 OZ O2").split()
    if dataset == "physio":
        import mne
        path = DATA / "PhysionetMI" / "eegmmidb" / "S001" / "S001R04.edf"
        return [name.rstrip(".").upper() for name in mne.io.read_raw_edf(path, verbose="ERROR").ch_names]
    path = DATA / "BCI III A" / "subject_A" / "BCI_Comp_III_Wads_2004.zip"
    with ZipFile(path) as archive:
        rows = archive.read("BCI_Comp_III_Wads_2004/eloc64.txt").decode().splitlines()
    return [row.split()[-1].rstrip(".").upper() for row in rows if row.strip()]


def choose_flashes(y, block, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for group in np.unique(block):
        for label, count in ((1, 8), (0, 40)):
            ids = np.flatnonzero((block == group) & (label == y))
            selected.extend(rng.choice(ids, count, replace=False))
    return np.sort(selected)


def inputs(dataset):
    names = channel_names(dataset)
    c = len(names)
    if dataset != "p300":
        meta, data = load(dataset, 7, True)
        group = meta["group"]
        wave = data.reshape(-1, 3, c, int(meta["bins"]))
        assert np.prod(data.shape) == np.prod(wave.shape) and len(wave) == len(meta["y"])
        yield dataset, "shared", Trials(wave, meta["y"].astype(int), group, group), names, 100
        return
    for part in ("train", "test"):
        meta, data = load(f"p300-{part}", 5, True)
        y = meta["y"] if part == "train" else p300_official_labels(meta["group"], meta["offset"])
        repeated = np.repeat(y[:, None], 15, axis=1).ravel().astype(int)
        block = np.repeat(meta["offset"], 180)
        wave = data.reshape(-1, 3, c, int(meta["bins"]))
        seed = 1213 if part == "train" else 3739
        assert len(wave) == len(repeated) == len(block)
        for person in ("A", "B"):
            eligible = (meta["group"] == person)
            if part == "train":
                eligible &= meta["offset"] < 70
            rows = np.flatnonzero(np.repeat(eligible, 180))
            ix = rows[choose_flashes(repeated[rows], block[rows], seed)]
            yield person, part, Trials(wave[ix], repeated[ix], block[ix], block[ix]//5), names, 120


def path_cache(model, task, part):
    return CACHE / f"{model}_{task}_{part}.npz"


def store_features(model, dataset):
    from encoders import create
    for task, part, raw, channels, fs in inputs(dataset):
        path = path_cache(model, task, part)
        if path.is_file():
            print(model, task, part, "cached", flush=True)
            continue
        predict, batch, info = create(model, dataset, channels, fs, raw.wave.shape[-1])
        output = []
        for start in range(0, len(raw.y), batch):
            chunk = raw.wave[start:start+batch].reshape(-1, raw.wave.shape[-2], raw.wave.shape[-1])
            with torch.inference_mode():
                values = predict(chunk)
            if values.shape[0] != len(chunk) or not np.isfinite(values).all():
                raise ValueError(f"{model} returned nonfinite or incorrect embeddings")
            output.append(values.reshape(-1, 3, values.shape[-1]))
            if start == 0:
                print(model, task, part, "start", len(raw.y), "trials", info, values.shape, flush=True)
        result = np.concatenate(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, wave=result, y=raw.y, block=raw.block, cluster=raw.cluster,
                     description=np.asarray(info))
        os.replace(temporary, path)
        print(model, task, part, "complete", result.shape, flush=True)
        del predict


def embedded(model, task, part):
    with np.load(path_cache(model, task, part), allow_pickle=False) as z:
        return Trials(z["wave"], z["y"], z["block"], z["cluster"])


def subset(data, mask):
    return Trials(data.wave[mask], data.y[mask], data.block[mask], data.cluster[mask])


def fit_splits(model, dataset):
    if dataset == "p300":
        for person in ("A", "B"):
            yield person, 0, embedded(model, person, "train"), embedded(model, person, "test")
    else:
        data = embedded(model, dataset, "shared")
        for fold, (train, val, test) in enumerate(nested_subject_splits(data.cluster, dataset)):
            yield dataset, fold, subset(data, train | val), subset(data, test)


def evaluate(model, dataset):
    frames = []
    for task, fold, source, target in fit_splits(model, dataset):
        seed = 66103 + fold
        predictions = {}
        for name, rho in (("associated", .35), ("independent", 0.)):
            chosen = assign(source.y, source.block, rho, seed)
            weights = ridge_fit(source.wave[np.arange(len(chosen)), chosen], source.y)
            predictions[name] = score_linear(target.wave, weights)
        frame = unit_scores(target, predictions, .35, seed+3000)
        frames.append(frame.assign(task=task, fold=fold, architecture=model, amplitude_ms=DOSES[dataset]))
    combined = pd.concat(frames, ignore_index=True)
    OUT.mkdir(exist_ok=True)
    combined.to_csv(OUT / f"{model}_{dataset}_units.csv", index=False)
    table = summarize(combined, ["task", "architecture", "amplitude_ms"])
    table.to_csv(OUT / f"{model}_{dataset}_summary.csv", index=False)
    print(table[["task", "architecture", "A_plus_independent", "interaction", "low", "high"]].to_string(index=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ARCHITECTURES)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for dataset in args.datasets:
        if not args.cached:
            store_features(args.model, dataset)
        evaluate(args.model, dataset)
