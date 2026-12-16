"""Replicate marginally matched dependence using contiguous EEG samples."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from clock_dependence import CONDITIONS, MARGINAL, profile_gain
from contiguous_clock import splits
from joint_clock_prior import PRIORS, conditional_templates
from prepare_eeg import OUT
from summarize_evidence import paired_interval


def selected_views(waves, positions, laws, rng):
    n = len(positions[0])
    marginal = np.round(n * 2 * MARGINAL).astype(int)
    marginal[1] += n * 2 - marginal.sum()
    counts0 = np.round(n * laws[0]).astype(int)
    counts0[1] += n - counts0.sum()
    counts1 = marginal - counts0
    assert counts0.sum() == counts1.sum() == n and min(counts0.min(), counts1.min()) >= 0
    picked = [rng.permutation(np.repeat(np.arange(3), counts)) for counts in (counts0, counts1)]
    each = [waves[idx, lag].mean(axis=0, dtype=np.float64) for idx, lag in zip(positions, picked)]
    merged = (each[0] + each[1]) / 2
    return merged


def balanced_profiles(source, test, groups, seed):
    labels, x, _ = source
    outcome, wave, _ = test
    scale = x.std(axis=(0, 1), keepdims=True).clip(.03)
    class_profiles = conditional_templates(x / scale, labels).astype(np.float64)
    alt = class_profiles.reshape(6, -1)
    null = class_profiles[0] + PRIORS[:, None, None] * (class_profiles[1] - class_profiles[0])
    wave = wave / scale
    rng = np.random.default_rng(seed)
    identifiers = rng.permutation(np.unique(groups))
    rows = []
    for subgroup, selected in enumerate(np.array_split(identifiers, max(2, len(identifiers) // 3))):
        mask = np.isin(groups, selected)
        counts = min(250, mask.sum() // 2)
        eligible = [np.flatnonzero(mask & (outcome == k)) for k in (0, 1)]
        if min(map(len, eligible)) < 10:
            continue
        averages = np.stack([wave[part].mean(axis=0, dtype=np.float64) for part in eligible])
        draws = [tuple(rng.choice(idx, counts, replace=counts > len(idx)) for idx in eligible) for _ in range(10)]
        for condition, effect in CONDITIONS.items():
            for sign in (-1, 1) if effect else (1,):
                perturbation = np.array([effect * sign, 0, -effect * sign])
                laws = np.stack((MARGINAL + perturbation, MARGINAL - perturbation))
                exact_mean = np.einsum('cjd,cj->d', averages, laws) / 2
                cases = [('expected', 0, exact_mean)]
                cases.extend(('finite', r, selected_views(wave, picks, laws, rng)) for r, picks in enumerate(draws))
                for mode, draw, result in cases:
                    rows.append(dict(cohort=subgroup, sampling=mode, draw=draw, severity=condition,
                                     direction=sign, score=profile_gain(alt, null, result)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    args = parser.parse_args()
    data = []
    for name, fold, source, target, group in splits(args.dataset, args.dataset != 'p300'):
        result = balanced_profiles(source, target, group, seed=520917 + fold)
        data.append(result.assign(task=name, fold=fold))
        print(name, fold, 'done', flush=True)
    results = pd.concat(data, ignore_index=True)
    results.to_csv(OUT / f'contiguous_dependence_{args.dataset}.csv', index=False)
    for key, frame in results.groupby(['task', 'sampling']):
        groups = frame.groupby(['fold', 'cohort', 'severity']).score.mean().unstack()
        gain = (groups.strong - groups.independent).to_numpy()
        auc = roc_auc_score(np.repeat([0, 1], len(groups)), np.r_[groups.independent, groups.strong])
        print(key, len(groups), 'paired score gain', round(gain.mean(), 6), paired_interval([gain]).round(6),
              'Detection AUROC', round(auc, 4), flush=True)


if __name__ == '__main__':
    main()
