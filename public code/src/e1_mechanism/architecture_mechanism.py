"""Matched filter-bank pooling ablations and frozen score diagnostics."""

import argparse
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "five_experiments"))
from common import assign, unit_scores
from dose_surface import splits
from linear_mechanism import association_weights
from braindecode import models


OUT = HERE / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARCHITECTURES = ("EEGNet", "FBC_logvar4", "FBC_mean4", "FBC_logvar_global")


def sample_grid(x, dataset):
    if dataset == "p300":
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
    return x


def fbc_parameters(channels, times, dataset):
    params = dict(n_chans=channels, n_times=times, n_outputs=2)
    if dataset == "p300":
        return dict(**params, sfreq=240, n_bands=[(2, 6), (6, 10), (10, 14), (14, 18), (18, 24), (24, 30)])
    return dict(**params, sfreq=100, n_bands=8)


def make_filter_model(params, layer="LogVarLayer"):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Time dimension .* will be padded")
        return models.FBCNet(**params, temporal_layer=layer).to(DEVICE)


def cache_bands(filterbank, raw):
    """Use the same fixed filterbank for each trained pooling variant."""
    storage = None
    with torch.no_grad():
        for i, batch in enumerate(raw.split(96)):
            filtered = filterbank(batch)
            if storage is None:
                storage = torch.empty((len(raw), *filtered.shape[1:]), device=raw.device,
                                      dtype=torch.float16 if raw.is_cuda else torch.float32)
            storage[i*96:(i+1)*96] = filtered
    return storage


def pooling_logits(model, spatial, whole_window):
    batches, features, _, times = spatial.shape
    if whole_window:
        # Repeat the same full-window variance under the original classifier's parameter dimensions.
        pooled = model.temporal_layer(spatial.reshape(batches, features, 1, times))
        pooled = pooled.expand(-1, -1, model.stride_factor, -1)
    else:
        padded = model.padding_layer(spatial)
        pooled = model.temporal_layer(padded.reshape(batches, features, model.stride_factor, -1))
    return model.final_layer(model.flatten_layer(pooled))


def fbc_forward(model, bands, whole_window):
    return pooling_logits(model, model.spatial_conv(bands.float()), whole_window)


def logits_to_score(logits):
    return logits[:, 1] - logits[:, 0]


def train(model, forward, x, y, test, seed, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    weights = len(y) / (2*torch.bincount(y))
    order = torch.Generator(device=y.device).manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(x), generator=order, device=y.device).split(128):
            if len(ids) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(forward(x[ids]), y[ids], weight=weights)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        values = torch.cat([logits_to_score(forward(chunk)) for chunk in test.split(128)])
    return values.reshape(-1, 3).cpu().numpy()


def rotation_probe(model, filtered_center, whole_window):
    with torch.inference_mode():
        h = model.spatial_conv(filtered_center.float())
        anchor = logits_to_score(pooling_logits(model, h, whole_window))
        span = max(1, h.shape[-1]//10)
        shifted = [logits_to_score(pooling_logits(model, torch.roll(h, d, dims=-1), whole_window))
                   for d in (-span, span)]
        variation = torch.cat([v-anchor for v in shifted])
        return dict(rotation_samples=span, rotation_rms=float(variation.square().mean().sqrt()),
                    rotation_max=float(variation.abs().max()),
                    rotation_relative=float(variation.square().mean().sqrt()/anchor.std().clamp_min(1e-8)))


def score_geometry(target, scores):
    association = association_weights(target.y, target.block)
    result = []
    for unit in np.unique(target.cluster):
        explicit = target.cluster == unit
        y, z = target.y[explicit], scores[explicit].astype(float)
        if not 0 < y.mean() < 1:
            continue
        sd = max(z[:, 1].std(), 1e-8)
        contrast = z @ np.array([.4, .2, .4])
        odds = (z[:, 0] - z[:, 2]) * association[explicit]
        shift = .35 * (odds[y == 1].mean() + odds[y == 0].mean()) / sd
        base = (contrast[y == 1].mean() - contrast[y == 0].mean()) / sd
        result.append(dict(unit=unit, rank_scale=sd, paired_rms=float(np.mean((z[:, 0]-z[:, 2])**2)**.5/sd),
                           base_score_contrast=base, timing_score_contrast=shift,
                           reverse_score_contrast=base-shift))
    return pd.DataFrame(result)


def run_fold(dataset, task, fold, source, target):
    seed = 66103 + fold
    epochs = 7 if dataset == "p300" else 10
    y = torch.as_tensor(source.y, device=DEVICE, dtype=torch.long)
    slots = [assign(source.y, source.block, rho, seed) for rho in (.35, 0.)]
    x = [sample_grid(torch.from_numpy(source.wave[np.arange(len(y)), a]).to(DEVICE), dataset) for a in slots]
    channels = x[0].shape[-2]
    raw = torch.from_numpy(target.wave.reshape(-1, *target.wave.shape[-2:])).to(DEVICE)
    test = sample_grid(raw, dataset)
    del raw
    times = test.shape[-1]
    params = fbc_parameters(channels, times, dataset)
    estimates, components, rotations = [], [], []
    for family in ARCHITECTURES:
        predictions = {}
        for j, condition in enumerate(("associated", "independent")):
            torch.manual_seed(seed)
            if family == "EEGNet":
                model = models.EEGNet(n_outputs=2, n_chans=channels, n_times=times,
                                      sfreq=params["sfreq"]).to(DEVICE)
                fit, held = x[j], test
                values = train(model, model, fit, y, held, seed+41, epochs)
            else:
                layer = "MeanLayer" if family == "FBC_mean4" else "LogVarLayer"
                model = make_filter_model(params, layer)
                if family == "FBC_logvar4" and j == 0:
                    model.eval()
                    with torch.inference_mode():
                        b = model.spectral_filtering(test[:8])
                        torch.testing.assert_close(model(test[:8]), fbc_forward(model, b, False),
                                                   atol=1e-6, rtol=1e-5)
                    fit_bands = [cache_bands(model.spectral_filtering, waves) for waves in x]
                    test_bands = cache_bands(model.spectral_filtering, test)
                    del x, test
                whole = family == "FBC_logvar_global"
                values = train(model, lambda b: fbc_forward(model, b, whole), fit_bands[j], y, test_bands,
                               seed+41, epochs)
                row = rotation_probe(model, test_bands[1:3*256:3], whole)
                rotations.append(dict(task=task, fold=fold, architecture=family, model=condition, **row))
            predictions[condition] = values
            components.append(score_geometry(target, values).assign(task=task, fold=fold,
                                     architecture=family, model=condition))
        estimates.append(unit_scores(target, predictions, .35, seed+3000).assign(
            task=task, fold=fold, architecture=family))
        print(f"{dataset} {task} fold {fold} {family} complete", flush=True)
        if family == "EEGNet":
            del fit, held
    return pd.concat(estimates), pd.concat(components), pd.DataFrame(rotations)


def run(dataset):
    accum = [[], [], []]
    for task, fold, source, target in splits(dataset, 5 if dataset == "p300" else 7, full=True):
        for dest, frame in zip(accum, run_fold(dataset, task, fold, source, target)):
            dest.append(frame)
    for dest, tag in zip(accum, ("architecture_units", "architecture_scores", "pooling_rotations")):
        pd.concat(dest).to_csv(OUT / f"{dataset}_{tag}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("mcd", "physio", "p300"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    OUT.mkdir(exist_ok=True)
    for name in args.datasets:
        run(name)
