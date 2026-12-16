"""Fractional continuous-crop dose surface with group-matched assignments."""

import argparse
from contextlib import ExitStack

from common import OUT, ROOT, Trials, assign, ridge_fit, score_linear, summarize, unit_scores

import numpy as np
import pandas as pd

from evaluate_eeg import p300_official_labels
from independent_timing_validation.hardware_replay import fractional_crop
from prepare_eeg import mcd_stage, p300, physio, reduce_trials, waveform
from time_regions import nested_subject_splits

GRID = tuple(enumerate((0., .25, 2., 10., 20., 100/3, 100., 220.)))
STRENGTHS = (0., .05, .10, .20, .28, .35)
CACHE = ROOT / "cache"


def extractors(dataset, full=False):
    p = dataset == "p300"
    center, width, bins = (8, 108, 27) if p else (22, 330, 30)
    used = GRID[:6] if p else GRID
    if full:
        used = used[-1:]

    def features(x, fs, rng):
        result = {}
        for code, dose in used:
            views = []
            for delta in (-dose, 0, dose):
                if delta == 0 and dose == 0 and views:
                    views.append(views[0])
                    continue
                start = center + fs * delta / 1000
                wave = fractional_crop(x, start, width)
                if p:
                    assert start + width < 126
                    wave = reduce_trials(wave, 240, 120, high=30)
                else:
                    wave = wave - wave.mean(axis=-1, keepdims=True)
                v = wave.reshape(len(wave), -1) if full else waveform(wave, bins)
                views.append(v)
            result[f"x{code}"] = np.concatenate(views, axis=1).astype(np.float32)
        return result
    return features, used, 54 if p and full else 330 if full else bins


def prepare(dataset, full=False):
    features, used, bins = extractors(dataset, full)
    if dataset == "p300":
        loaders = [(f"p300-{s}", p300(s, features, native_samples=True)) for s in ("train","test")]
    elif dataset == "mcd":
        loaders = [(dataset, mcd_stage(features))]
    else:
        loaders = [(dataset, (r for r in physio(features) if r["run"][0] in (4,8,12)))]
    CACHE.mkdir(exist_ok=True)
    mode = "full" if full else "bins"
    for name, stream in loaders:
        tag = CACHE / f"{name}-{mode}"
        keys = [f"x{i}" for i, _ in used]
        metadata = []
        shape = None
        with ExitStack() as context:
            files = {key: context.enter_context(tag.with_suffix(f".{key}").open("wb")) for key in keys}
            for r in stream:
                for key, f in files.items():
                    a = r.pop(key)
                    shape = a.shape[1:]
                    a.tofile(f)
                metadata.append({k: v for k,v in r.items() if k in ("group","y","offset")})
        meta = {k: np.concatenate([r[k] for r in metadata]) for k in metadata[0]}
        np.savez(tag.with_suffix(".npz"), **meta, shape=(len(meta["group"]), *shape), bins=bins)
        print(name, mode, "prepared", len(meta["group"]), flush=True)


def load(name, code, full):
    mode = "full" if full else "bins"
    tag = CACHE / f"{name}-{mode}"
    with np.load(tag.with_suffix(".npz")) as result:
        meta = {k: result[k] for k in result.files}
    wave = np.memmap(tag.with_suffix(f".x{code}"), mode="r", dtype=np.float32, shape=tuple(meta["shape"]))
    return meta, wave


def subset(meta, wave, mask, cross):
    labels = meta["y"][mask]
    block = meta["offset" if cross else "group"][mask]
    if cross:
        labels = np.repeat(labels[:,None], 15, axis=1).ravel()
        block = np.repeat(block, 180)
    y = labels.astype(int)
    x = wave[mask].reshape(len(y), 3, -1, int(meta["bins"]))
    return Trials(x, y, block, block // 5 if cross else block)


def splits(dataset, code, full=False):
    if dataset == "p300":
        source, sw = load("p300-train", code, full)
        target, tw = load("p300-test", code, full)
        target["y"] = p300_official_labels(target["group"], target["offset"])
        for person in ("A","B"):
            source_mask = (source["group"] == person) & (source["offset"] < 70)
            target_mask = target["group"] == person
            yield person, 0, subset(source, sw, source_mask, True), subset(target, tw, target_mask, True)
    else:
        meta, wave = load(dataset, code, full)
        for fold,(fit, val, test) in enumerate(nested_subject_splits(meta["group"], dataset)):
            yield dataset, fold, subset(meta, wave, fit|val, False), subset(meta, wave, test, False)


def run(dataset):
    _, levels, _ = extractors(dataset)
    records = []
    for code, amplitude in levels:
        for task, fold, source, target in splits(dataset, code):
            seed = 66103 + fold
            ix = np.arange(len(source.y))
            independ = assign(source.y, source.block, 0., seed)
            control = score_linear(target.wave, ridge_fit(source.wave[ix, independ], source.y))
            for strength in STRENGTHS:
                same = assign(source.y, source.block, strength, seed)
                if amplitude == 0 or strength == 0:
                    treated = control
                else:
                    treated = score_linear(target.wave, ridge_fit(source.wave[ix,same], source.y))
                matched = unit_scores(target, {"associated": treated, "independent": control},
                                      strength, seed+3000)
                records.append(matched.assign(task=task, fold=fold, amplitude_ms=amplitude, coupling=strength))
            print(dataset, amplitude, task, fold, "scored", flush=True)
    result = pd.concat(records, ignore_index=True)
    result.to_csv(OUT / f"02_{dataset}_units.csv", index=False)
    summary = summarize(result, ["task","amplitude_ms","coupling"])
    assert np.max(np.abs(summary.loc[(summary.coupling==0)|(summary.amplitude_ms==0), "interaction"])) < 1e-12
    summary.to_csv(OUT / f"02_{dataset}_surface.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mcd","physio","p300"))
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--full-only", action="store_true")
    opt = parser.parse_args()
    if opt.full_only:
        prepare(opt.dataset, full=True)
    else:
        if not opt.skip_prepare:
            prepare(opt.dataset)
        run(opt.dataset)
