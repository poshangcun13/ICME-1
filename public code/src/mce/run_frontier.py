"""Fit the audit comparators and choose single-window ensembles on source data."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation import pairwise_auc
from frontier import Frontier
from frontier_models import ARCHITECTURES, ModelBank, data_splits


OUTPUT = Path(__file__).resolve().parent / 'frontier_results'
BASELINES = ('wave_center', 'wave_associated', 'wave_independent', 'wave_penalty_0', 'wave_minimax',
             'pool_penalty_0', 'fbcsp_penalty_0', 'xdawn_penalty_0', 'temporal_0_ep12',
             *(f'{name}_{fit}' for name in ARCHITECTURES for fit in ('associated', 'independent')),
             'uniform_ensemble', 'independent_selection', 'mce_selection')
FAMILIES = ('wave', 'pool', 'fbcsp', 'xdawn', *ARCHITECTURES)


def grouping(labels, groups):
    indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    indices = [ix for ix in indices if len(np.unique(labels[ix])) == 2]
    return indices, np.asarray([labels[ix].mean() for ix in indices])


def cells(scores, labels, indices):
    return np.stack([pairwise_auc(labels[g], scores[g]) for g in indices])


def choose_ensemble(scores, labels, groups, fusion=False):
    indices, priors = grouping(labels, groups)
    frontier = Frontier(priors)
    names = list(scores)
    bank = np.stack([scores[name] for name in names], axis=0)
    cached = {}

    def measures(weights):
        key = tuple(np.round(weights, 10))
        if key not in cached:
            combined = np.einsum('k,kud->ud', weights, bank)
            poly = frontier.polynomial(cells(combined, labels, indices))
            independence = poly.constant.mean()
            worst = frontier.bounded(poly)[0]
            gap = -frontier.bounded(-poly)[0] - worst
            middle = frontier.bounded(poly, .2)[0]
            sensitivity = np.ptp(combined, axis=1).mean() / max(1e-6, combined.std())
            cached[key] = (independence, worst, gap, middle, sensitivity)
        return cached[key]

    def utilities(weights):
        iid, worst, gap, middle, sens = measures(weights)
        return .15*iid + .50*worst + .35*middle - .20*gap - .01*sens

    identity = np.eye(len(names))
    # Keep one and only one estimate per feature family in the uniform comparator.
    uniform = np.zeros(len(names))
    for name in FAMILIES:
        uniform[names.index(f'{name}_penalty_0')] = 1/len(FAMILIES)
    eligible = [identity[i] for i, name in enumerate(names) if 'penalty_' in name or name.startswith('temporal_')]
    old_choice = max(eligible, key=lambda w: measures(w)[1] - .25*measures(w)[2])
    pool = [*eligible, uniform]
    iid_initial = max(pool, key=lambda w: measures(w)[0])
    robust_initial = max(pool, key=utilities)
    for objective, initial in ((lambda w: measures(w)[0], iid_initial), (utilities, robust_initial)):
        current = initial
        for _ in range(3):
            additions = sorted(eligible, key=objective, reverse=True)[:18]
            candidates = [(1-weight)*current + weight*base for base in additions for weight in (.2, .4, .6)]
            updated = max([current, *candidates], key=objective)
            if objective(updated) <= objective(current) + 1e-6:
                break
            current = updated
        pool.append(current)
    iid, robust = pool[-2:]
    iid_threshold = measures(iid_initial)[0] - .015
    alternatives = [robust, iid, *(weights for weights in pool[:-2] if measures(weights)[0] >= iid_threshold)]
    candidates = [v for v in alternatives if measures(v)[0] >= iid_threshold]
    robust = max(candidates, key=utilities)
    final = dict(uniform_ensemble=uniform, independent_selection=iid, mce_selection=old_choice,
                 frontier_ensemble=robust)
    if fusion:
        final['frontier_ensemble_v1'] = robust
        extra = [identity[i] for i, name in enumerate(names) if name.startswith('fusion_')]
        base = [*eligible, *extra, uniform, iid, robust]

        def multiobjective(w):
            a, worst, spread, effective, sensitivity = measures(w)
            return .22*a + .51*worst + .27*effective - .32*spread - .017*sensitivity

        current = max(base, key=multiobjective)
        robust_pool = [current, robust, iid]
        for objective in (multiobjective, utilities):
            current = max(base, key=objective)
            additions = sorted(base, key=objective, reverse=True)[:24]
            for _ in range(4):
                proposals = [(1-w)*current + w*c for c in additions for w in (.15, .30, .50)]
                updated = max([current, *proposals], key=objective)
                robust_pool.append(updated)
                if objective(updated) <= objective(current) + 1e-6:
                    break
                current = updated
        final['frontier_ensemble'] = max(
            (v for v in robust_pool if measures(v)[0] >= iid_threshold), key=multiobjective)
    variants = {name: {key: float(w) for key, w in zip(names, weights) if w > 1e-10}
                for name, weights in final.items()}
    return variants, {name: list(map(float, measures(weights))) for name, weights in final.items()}


def run(dataset, fusion=False):
    output = OUTPUT / 'fusion' if fusion else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    for task, fold, source, target, reader, train_idx, test_idx, rate in data_splits(dataset):
        started = perf_counter()
        cache = output / f'{task}_{fold}_predictions.npz'
        if cache.is_file():
            print(task, fold, 'cached', flush=True)
            continue
        model = ModelBank(source, target, reader, train_idx, test_idx, rate)
        fit = np.arange(len(model.y))
        groups = np.random.default_rng(90013+fold).permutation(np.unique(model.group))
        inner = np.array_split(groups, 3)
        developed = {}
        for part, identifiers in enumerate(inner):
            val = np.isin(model.group, identifiers)
            estimates = model.score(fit[~val], fit[val], 57919 + fold*23 + part, fusion)
            for name, values in estimates.items():
                developed.setdefault(name, np.empty((len(fit), 3)))[val] = values
            print(task, fold, 'inner', part+1, f'{perf_counter()-started:.1f}s', flush=True)
        weights, val_metrics = choose_ensemble(developed, model.y, model.group, fusion)
        print(task, fold, 'source selection', weights['frontier_ensemble'], flush=True)
        held = model.score(fit, len(fit)+np.arange(len(test_idx)), 57919+fold*23, fusion)
        for name, combination in weights.items():
            developed[name] = sum(weight * developed[key] for key, weight in combination.items())
            held[name] = sum(weight * held[key] for key, weight in combination.items())
        included = (*BASELINES, 'frontier_ensemble_v1', 'frontier_ensemble') if fusion else (*BASELINES, 'frontier_ensemble')
        with cache.with_suffix('.tmp').open('wb') as file:
            np.savez(file, names=np.array(included), y=target.y[test_idx], groups=target.cluster[test_idx],
                     scores=np.stack([held[name] for name in included]),
                     source_scores=np.stack([developed[name] for name in included]), source_y=model.y,
                     source_groups=model.group, weights=np.asarray(json.dumps(weights)),
                     development=np.asarray(json.dumps(val_metrics)))
        cache.with_suffix('.tmp').replace(cache)
        print(task, fold, 'complete', f'{perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=('mcd', 'physio', 'p300'))
    parser.add_argument('--fusion', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for data in args.datasets:
        run(data, args.fusion)
