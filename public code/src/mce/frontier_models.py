"""Matched single-window baselines and source-only ensemble training."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'conference_2026'))
from audit import ARCHITECTURES, embedded, inputs
from common import assign
from evaluation import CouplingDomain, OFFSET_PROBABILITIES
from run_eeg import (RobustRidge, extend_intercept, normalize_features, pooled_features, ridge_single,
                     spatial_projection, temporal_bank)
from time_regions import nested_subject_splits


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BANDS = ((1, 4), (4, 8), (8, 13), (13, 21), (21, 30), (30, 41))


def data_splits(dataset):
    if dataset == 'p300':
        raw = {(person, part): data for person, part, data, _, _ in inputs(dataset)}
        for person in ('A', 'B'):
            train, test = (raw[person, part] for part in ('train', 'test'))
            read = lambda model: (embedded(model, person, 'train'), embedded(model, person, 'test'))
            yield person, 0, train, test, read, np.arange(len(train.y)), np.arange(len(test.y)), 120
    else:
        _, _, raw, _, rate = next(inputs(dataset))
        read = lambda model: (embedded(model, dataset, 'shared'),) * 2
        for fold, (fit, val, test) in enumerate(nested_subject_splits(raw.cluster, dataset)):
            yield dataset, fold, raw, raw, read, np.flatnonzero(fit | val), np.flatnonzero(test), rate


def time_bins(wave, bins):
    shape = wave.shape[:2]
    return F.adaptive_avg_pool1d(wave.flatten(0, 1), bins).reshape(*shape, -1)


def filter_bank(wave, rate):
    frequency = torch.fft.rfftfreq(wave.shape[-1], d=1/rate, device=wave.device)
    # Pull in each band once and retain covariance, not the filtered waveforms.
    result = []
    for lo, hi in BANDS:
        sampled = []
        mask = (frequency >= lo) & (frequency < hi)
        for chunk in wave.split(160):
            spec = torch.fft.rfft(chunk, dim=-1) * mask
            filtered = torch.fft.irfft(spec, n=chunk.shape[-1], dim=-1)
            cov = (filtered @ filtered.transpose(-1, -2)) / filtered.shape[-1]
            sampled.append(cov)
        result.append(torch.cat(sampled))
    return result


def csp_features(covariances, indices, labels, q):
    indices = torch.as_tensor(indices, device=labels.device)
    pcs = []
    for cov in covariances:
        class_cov = []
        for k in (0, 1):
            means = cov[indices[labels == k]].mean(dim=0)
            means = (means * q[:, None, None]).sum(dim=0)
            class_cov.append(means / means.trace().clamp_min(1e-9))
        bg = (class_cov[0] + class_cov[1]) / 2
        values, vectors = torch.linalg.eigh(bg)
        wh = (vectors * (.92*values + .08*values.mean()).clamp_min(1e-8).rsqrt()) @ vectors.T
        _, order = torch.linalg.eigh(wh @ (class_cov[1]-class_cov[0]) @ wh)
        filters = (wh @ torch.cat((order[:, :6], order[:, -6:]), dim=-1)).T
        power = torch.einsum('kc,uvcd,kd->uvk', filters, cov, filters).clamp_min(1e-10)
        electrode_power = cov.diagonal(dim1=-1, dim2=-2).clamp_min(1e-10)
        pcs.extend([power.log(), electrode_power.log()])
    return torch.cat(pcs, dim=-1)


def paired_feature_selection(train, labels, q):
    average = (train * q[None, :, None]).sum(dim=1)
    variation = ((train-average[:, None, :]).square() * q[None, :, None]).mean(dim=(0, 1))
    contrast = (average[labels == 1].mean(0) - average[labels == 0].mean(0)).abs()
    priority = contrast * (1+4*variation).rsqrt()
    return priority.topk(min(128, len(priority))).indices


def fusion_heads(train, held, labels, q, seed):
    train, held = torch.cat(train, -1), torch.cat(held, -1)
    weight = len(labels)/(2*torch.bincount(labels))
    scores = {}
    for strength in (.1, .5, 2., 8.):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Dropout(.10), nn.Linear(train.shape[-1], 96), nn.LayerNorm(96),
                              nn.GELU(), nn.Dropout(.20), nn.Linear(96, 1)).to(train.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.05)
        for epoch in range(1, 22):
            model.train()
            for index in torch.randperm(len(train), device=train.device).split(160):
                y = labels[index]
                s = model(train[index])[..., 0]
                center = s @ q
                per_view = F.softplus((1-2*y[:, None])*s) @ q
                averaged = F.softplus((1-2*y)*center)
                disagreement = (s-center[:, None]).square() @ q
                loss = (weight[y] * (.6*per_view + .4*averaged + strength*disagreement)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch in (7, 14, 21):
                model.eval()
                with torch.inference_mode():
                    prediction = torch.cat([model(x)[..., 0] for x in held.split(384)])
                    fitted = torch.cat([model(x)[..., 0] for x in train.split(384)])
                    avg = fitted.mean(dim=0) @ q
                    dev = ((fitted-avg).square().mean(dim=0) @ q).clamp_min(1e-10).sqrt()
                    scores[f'fusion_{strength:g}_ep{epoch}'] = ((prediction-avg)/dev).cpu().numpy().astype(float)
    return scores


class ModelBank:
    def __init__(self, train, test, read, fit_index, test_index, rate):
        self.y = train.y[fit_index]
        self.block = train.block[fit_index]
        self.group = train.cluster[fit_index]
        self.q = torch.as_tensor(OFFSET_PROBABILITIES, dtype=torch.float32, device=DEVICE)
        self.source_count = len(fit_index)
        wave = np.concatenate([train.wave[fit_index], test.wave[test_index]])
        self.wave = torch.as_tensor(wave, dtype=torch.float32, device=DEVICE)
        self.features = {'wave': time_bins(self.wave, 14),
                         'pool': pooled_features(self.wave.flatten(0, 1)).reshape(len(wave), 3, -1)}
        del wave
        for key in ARCHITECTURES:
            a, b = read(key)
            np.testing.assert_array_equal(self.y, a.y[fit_index])
            np.testing.assert_array_equal(train.cluster[fit_index], a.cluster[fit_index])
            np.testing.assert_array_equal(test.y[test_index], b.y[test_index])
            np.testing.assert_array_equal(test.cluster[test_index], b.cluster[test_index])
            self.features[key] = torch.as_tensor(np.concatenate([a.wave[fit_index], b.wave[test_index]]),
                                                 dtype=torch.float32, device=DEVICE)
        self.covariances = filter_bank(self.wave, rate)

    def score(self, fit, lookup, seed, fusion=False):
        # 'lookup' contains only evaluation rows; standards always come from fit rows.
        y = torch.as_tensor(self.y[fit], dtype=torch.long, device=DEVICE)
        slots = torch.as_tensor(assign(self.y[fit], self.block[fit], 0., seed), device=DEVICE, dtype=torch.long)
        linked = torch.as_tensor(assign(self.y[fit], self.block[fit], .35, seed), device=DEVICE, dtype=torch.long)
        fit_all = np.arange(len(fit))
        q = self.q
        domain = CouplingDomain.make(float(self.y[fit].mean()))
        scores = {}
        fusion_source, fusion_held = [], []
        direction = spatial_projection(self.wave, y, fit, q)[:, :12].T
        erp = time_bins(direction @ self.wave, 18)
        source_features = {**self.features, 'xdawn': erp, 'fbcsp': csp_features(self.covariances, fit, y, q)}

        for name, features in source_features.items():
            train, target = features[fit].clone(), features[lookup].clone()
            normalize_features(train, self.y[fit], target, fit_all, q)
            if fusion:
                selected = paired_feature_selection(train, y, q)
                fusion_source.append(train[:, :, selected])
                fusion_held.append(target[:, :, selected])
            train, target = extend_intercept(train), extend_intercept(target)
            stats = RobustRidge(train, y, q)

            def score_head(label, beta):
                reference = train @ beta
                center = (reference.mean(dim=0) * q).sum()
                scale = (((reference - center).square().mean(dim=0) * q).sum()).clamp_min(1e-12).sqrt()
                values = ((target @ beta - center) / scale).cpu().numpy()
                scores[label] = values.astype(np.float64)

            if name == 'wave':
                for method, values in (('center', train[:, 1]), ('associated', train[fit_all, linked]),
                                       ('independent', train[fit_all, slots])):
                    score_head(f'wave_{method}', ridge_single(values, y, stats.penalty))
                robust, _ = stats.minimax(0., domain)
                score_head('wave_minimax', robust)
            elif name in ARCHITECTURES:
                score_head(f'{name}_independent', ridge_single(train[fit_all, slots], y, stats.penalty))
                score_head(f'{name}_associated', ridge_single(train[fit_all, linked], y, stats.penalty))
            for weight in (0., .3, 3., 30.):
                score_head(f'{name}_penalty_{weight:g}', stats.ordinary(weight))

        # The published MCE temporal candidate uses all three windows during training.
        # Score only one window at a time on held-out rows.
        temporal = temporal_bank(self.wave[:self.source_count], self.wave[lookup], fit, y, q, seed + 1701)
        for name, (source_scores, test_scores) in temporal.items():
            center = (source_scores[fit].mean(axis=0) * OFFSET_PROBABILITIES).sum()
            scale = np.sqrt(((source_scores[fit]-center)**2).mean(axis=0) @ OFFSET_PROBABILITIES)
            scores[name] = (test_scores.astype(float)-center) / max(float(scale), 1e-6)
        if fusion:
            scores.update(fusion_heads(fusion_source, fusion_held, y, q, seed + 3117))
        return scores
