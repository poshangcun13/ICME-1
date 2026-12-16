"""Build source-only risk features and separately scored audit outcomes."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "five_experiments")]
from common import Trials, assign, ridge_fit
from dose_surface import GRID, splits


OUT = HERE / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_RHO = (.10, .20, .35)
TEST_RHO = (.05, .10, .20, .28, .35)
METHODS = ("wave_ridge", "spectral_ridge", "temporal_cnn", "compact_eegnet")
EEG = ("mcd", "physio", "p300")
DATASETS = EEG + ("ecg",)
ECG_DOSES = (10., 20., 100/3, 40., 80., 140.)
KEYS = ["dataset", "task", "fold", "architecture", "dose_ms", "rho_train", "rho_test"]


def waveform_splits(dataset):
    if dataset != "ecg":
        levels = GRID[1:6] if dataset == "p300" else GRID[1:]
        for code, dose in levels:
            for task, fold, source, target in splits(dataset, code):
                yield task, fold, dose, source, target
        return

    from ecg_transfer import RAW, dataset as read_ecg
    records = sorted(path.stem for path in RAW.glob("*.hea"))
    if len(records) != 48:
        raise RuntimeError(f"Expected the complete existing MIT-BIH cache, found {len(records)} records.")
    rng = np.random.default_rng(93803)
    segments = [item for rec in records if (item := read_ecg(rec, rng, ECG_DOSES)) is not None]
    batch = {key: np.concatenate([v[key] for v in segments]) for key in ("wave", "y", "group", "isolated")}
    y, patient = (batch[key][batch["isolated"]] for key in ("y", "group"))
    waves = batch["wave"][batch["isolated"]][:, :, :, None, :]
    eligible = [u for u in np.unique(patient) if min(np.bincount(y[patient == u], minlength=2)) >= 12]
    assert len(eligible) == 20
    folds = np.array_split(np.random.default_rng(2214).permutation(eligible), 5)
    for idx, dose in enumerate(ECG_DOSES):
        for fold, held in enumerate(folds):
            test = np.isin(patient, held)
            fit = np.isin(patient, eligible) & ~test
            yield ("mitbih", fold, dose,
                   Trials(waves[fit, idx], y[fit], patient[fit], patient[fit]),
                   Trials(waves[test, idx], y[test], patient[test], patient[test]))


def separate_probe(source, fold):
    groups = np.random.default_rng(92451 + fold).permutation(np.unique(source.cluster))
    pilot = np.isin(source.cluster, groups[:max(2, len(groups)//4)])
    partitions = [Trials(source.wave[m], source.y[m], source.block[m], source.cluster[m]) for m in (~pilot, pilot)]
    assert np.intersect1d(partitions[0].cluster, partitions[1].cluster).size == 0
    return partitions


class TemporalCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.temporal = nn.Sequential(nn.Conv1d(channels, 24, kernel_size=7, padding=3),
                                      nn.BatchNorm1d(24), nn.GELU(),
                                      nn.Conv1d(24, 24, kernel_size=5, padding=2), nn.GELU())
        self.head = nn.Linear(24*5, 1)

    def forward(self, x):
        h = self.temporal(x)
        return self.head(F.adaptive_avg_pool1d(h, 5).flatten(1)).flatten()


def spectral_view(waves):
    """Pooled binned spectral magnitudes and channel energy, with no position readout."""
    x = torch.as_tensor(waves, device=DEVICE)
    variance = x.var(dim=-1, unbiased=False)
    spectrum = torch.fft.rfft(x - x.mean(dim=-1, keepdim=True), dim=-1).abs().square()[..., 1:]
    bands = [torch.log(chunk.mean(-1) + 1e-8) for chunk in spectrum.tensor_split(4, dim=-1)]
    features = torch.stack((torch.log(variance + 1e-8), *bands), dim=-1)
    return features.cpu().numpy()


def neural_fit(name, x, y, reference, seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    y = torch.as_tensor(y, device=DEVICE, dtype=torch.long)
    channels, bins = x.shape[-2:]
    if name == "temporal_cnn":
        model = TemporalCNN(channels).to(DEVICE)
    else:
        from braindecode.models import EEGNet
        model = EEGNet(n_chans=channels, n_times=bins, n_outputs=2, kernel_length=16,
                       depthwise_kernel_length=8, pool1_kernel_size=2, pool2_kernel_size=2,
                       drop_prob=.25).to(DEVICE)

    def logits(batch):
        output = model(batch)
        return output if output.ndim == 1 else output[:, 1] - output[:, 0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    weights = len(y)/(2*torch.bincount(y))
    x = torch.as_tensor(x, device=DEVICE) / reference
    rng = torch.Generator(device=DEVICE).manual_seed(seed + 1)
    model.train()
    for _ in range(6):
        for idx in torch.randperm(len(x), generator=rng, device=DEVICE).split(192):
            value = logits(x[idx])
            risk = (F.softplus((1-2*y[idx])*value) * weights[y[idx]]).mean()
            optimizer.zero_grad(set_to_none=True)
            risk.backward()
            optimizer.step()
    model.eval()

    def predict(waves):
        tensor = torch.as_tensor(waves.reshape(-1, channels, bins), device=DEVICE)
        with torch.inference_mode():
            return torch.cat([logits(batch/reference) for batch in tensor.split(512)]).cpu().numpy().reshape(-1, 3)

    return predict


def fit_readout(name, train, slots, scale, seed):
    x = train.wave[np.arange(len(train.y)), slots]
    if name in ("wave_ridge", "spectral_ridge"):
        beta, bias = ridge_fit(x, train.y)
        return lambda waves: (waves.reshape(len(waves), 3, -1).astype(np.float32) @ beta) + bias
    return neural_fit(name, x, train.y, scale, seed)


def change_representation(trials, architecture):
    if architecture == "spectral_ridge":
        return Trials(spectral_view(trials.wave), trials.y, trials.block, trials.cluster)
    return trials


def law(y, blocks, rho):
    slots = assign(y, blocks, rho, 12986)
    _, key = np.unique(blocks, return_inverse=True)
    class_group = 2*key + y
    counts = np.bincount(3*class_group + slots, minlength=6*(key.max()+1)).reshape(-1, 3)
    selected = counts[class_group]
    return selected / selected.sum(axis=1, keepdims=True)


@dataclass
class ScoreDistribution:
    scores: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        repeated = np.repeat(self.y, 3)
        n1, n0 = self.y.sum(), len(self.y)-self.y.sum()
        order = np.argsort(self.scores.ravel(), kind="stable")
        ranks = self.scores.ravel()[order]
        self.order = order
        self.flat_label = repeated[order]
        self.tie_starts = np.r_[0, np.flatnonzero(np.diff(ranks) != 0)+1]
        self.n1, self.n0 = n1, n0

    def measure(self, mass):
        ordered = mass.ravel()[self.order]
        p = np.add.reduceat(ordered*self.flat_label, self.tie_starts)
        n = np.add.reduceat(ordered*(1-self.flat_label), self.tie_starts)
        exact = p @ (n.cumsum() - .5*n) / (self.n1*self.n0)
        a = self.y == 1
        b = ~a
        mean_a = np.sum(mass[a]*self.scores[a])/self.n1
        mean_b = np.sum(mass[b]*self.scores[b])/self.n0
        variance = (np.sum(mass[a]*(self.scores[a]-mean_a)**2)/self.n1
                    + np.sum(mass[b]*(self.scores[b]-mean_b)**2)/self.n0)
        return float(exact), float(ndtr((mean_a-mean_b)/max(variance, 1e-18)**.5)), mean_a-mean_b


class GroupAudit:
    def __init__(self, trials):
        self.trials = trials
        self.probs = {sign*rho: law(trials.y, trials.block, sign*rho) for rho in TEST_RHO for sign in (-1, 1)}
        self.probs[0.] = law(trials.y, trials.block, 0.)
        self.units = [(int(u), rows) for u in np.unique(trials.cluster)
                      if (rows := np.flatnonzero(trials.cluster == u)).size
                      and 0 < trials.y[rows].mean() < 1]

    def evaluate(self, scores):
        y = self.trials.y
        table = {}
        for group, rows in self.units:
            array = scores[rows].astype(float)
            dist = ScoreDistribution(array, y[rows])
            scale = max(float(array[:, 1].std()), 1e-8)
            rms = float(np.mean((array[:, 0] - array[:, 2])**2)**.5)/scale
            curvature = float(np.mean(((array[:, 0]+array[:, 2])/2-array[:, 1])**2)**.5)/scale
            distributions = {rho: dist.measure(mass[rows]) for rho, mass in self.probs.items()}
            table[group] = (distributions, scale, rms, curvature)
        return table


def task_descriptor(probe, dataset):
    duration = 450. if dataset in ("p300", "ecg") else 3300.
    anchor = -225. if dataset == "ecg" else (100/3 if dataset == "p300" else 220.)
    center = probe.wave[:, 1].astype(np.float64)
    y = probe.y
    templates = np.stack([center[y == c].mean(axis=0) for c in (0, 1)])
    response = templates[1]-templates[0]
    model_time = (np.arange(center.shape[-1])+.5) * duration/center.shape[-1]
    energy = np.square(response).mean(axis=0)
    energy = (energy+1e-12)/(energy+1e-12).sum()
    center_ms = model_time @ energy
    width = max(float(np.sqrt((model_time-center_ms)**2 @ energy)), 1.)
    avg = templates.mean(axis=0)
    rms = np.sqrt(np.square(avg).mean())
    velocity = np.sqrt(np.square(np.diff(avg, axis=-1)).mean()) / (duration/len(model_time))
    noise = np.sqrt(sum(np.square(center[y == c] - templates[c]).mean() for c in (0, 1))/2)
    return dict(window_ms=duration, latency_ms=anchor+center_ms, latency_frac=center_ms/duration,
                response_width_ms=width, velocity_per_ms=velocity/max(rms, 1e-9),
                response_snr=np.sqrt(np.square(response).mean())/max(noise, 1e-9))


def model_descriptor(associated, independent, rho):
    rows = []
    for unit in associated:
        a, a_std, a_rms, a_curve = associated[unit]
        z, z_std, z_rms, z_curve = independent[unit]
        rows.append(dict(source_rank=(a[rho][0]-a[-rho][0])-(z[rho][0]-z[-rho][0]),
                         source_gaussian=(a[rho][1]-a[-rho][1])-(z[rho][1]-z[-rho][1]),
                         base_auc=a[0.][0], control_auc=z[0.][0],
                         assoc_margin=a[0.][2]/a_std, ind_margin=z[0.][2]/z_std,
                         assoc_odd=(a[rho][2]-a[-rho][2])/(2*a_std),
                         ind_odd=(z[rho][2]-z[-rho][2])/(2*z_std),
                         assoc_sensitivity=a_rms, ind_sensitivity=z_rms,
                         assoc_even=a_curve, ind_even=z_curve))
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def run_fold(dataset, task, fold, dose, source, target):
    fitting, probe = separate_probe(source, fold)
    if task != "A" and task != "B":
        assert not np.intersect1d(source.cluster, target.cluster).size
    task_info = task_descriptor(probe, dataset)
    probe_audit, test_audit = GroupAudit(probe), GroupAudit(target)
    seed = 82931 + fold
    inputs, outcomes = [], []
    for architecture in METHODS:
        fit, pilot, held = [change_representation(part, architecture) for part in (fitting, probe, target)]
        scale = torch.as_tensor(fit.wave[:, 1], device=DEVICE).square().mean(dim=(0, 2)).clamp_min(1e-12).sqrt()[None, :, None]
        control = fit_readout(architecture, fit, assign(fit.y, fit.block, 0., seed), scale, seed)
        control_probe = probe_audit.evaluate(control(pilot.wave))
        control_test = test_audit.evaluate(control(held.wave))
        for train_rho in TRAIN_RHO:
            model = fit_readout(architecture, fit, assign(fit.y, fit.block, train_rho, seed), scale, seed)
            model_probe = probe_audit.evaluate(model(pilot.wave))
            for test_rho in TEST_RHO:
                meta = (dataset, task, fold, architecture, dose, train_rho, test_rho)
                inputs.append(dict(zip(KEYS, meta), **task_info, **model_descriptor(model_probe, control_probe, test_rho),
                                   probe_units=len(probe_audit.units), probe_trials=len(probe.y)))
            model_test = test_audit.evaluate(model(held.wave))
            for test_rho in TEST_RHO:
                meta = (dataset, task, fold, architecture, dose, train_rho, test_rho)
                for unit in model_test:
                    a = model_test[unit][0]
                    z = control_test[unit][0]
                    outcomes.append(dict(zip(KEYS, meta), unit=unit, observed_I=(a[test_rho][0]-a[-test_rho][0])
                                         -(z[test_rho][0]-z[-test_rho][0]), reversal_auc=a[-test_rho][0]))
    return inputs, outcomes


def run(dataset):
    features, truths = [], []
    for task, fold, dose, source, target in waveform_splits(dataset):
        a, b = run_fold(dataset, task, fold, dose, source, target)
        features.extend(a)
        truths.extend(b)
        print(f"{dataset} {task} {dose:g} ms fold {fold} complete", flush=True)
    features = pd.DataFrame(features)
    truths = pd.DataFrame(truths)
    assert not features.duplicated(KEYS).any()
    assert not truths.duplicated(KEYS + ["unit"]).any()
    assert np.isfinite(features.select_dtypes(include="number")).all().all()
    features.to_csv(OUT / f"{dataset}_features.csv", index=False)
    truths.to_csv(OUT / f"{dataset}_truth_units.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for name in args.datasets:
        run(name)
