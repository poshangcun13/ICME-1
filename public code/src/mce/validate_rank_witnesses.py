"""Validate common ranking-reversal couplings on trials unused to choose the witness."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import pairwise_auc
from frontier import Frontier


PAIRS = (('independent_selection', 'wave_associated'), ('independent_selection', 'brainpro_associated'))


def counts_for_two_parts(indices, y, task, rng):
    if task in ('A', 'B'):
        chars = indices.reshape(-1, 48)
        np.testing.assert_array_equal(y[chars].sum(axis=1), np.full(len(chars), 8))
        parts = np.array_split(rng.permutation(len(chars)), 2)
        return tuple(chars[part].ravel() for part in parts)
    halves = [np.array_split(rng.permutation(indices[y[indices] == label]), 2) for label in (0, 1)]
    return tuple(np.concatenate([halves[label][part] for label in (0, 1)]) for part in (0, 1))


def validate(root, task):
    groups = []
    names = sorted({name for pair in PAIRS for name in pair})
    for path in sorted(root.glob(f'{task}_*_predictions.npz')):
        with np.load(path, allow_pickle=False) as z:
            lookup = {name: scores for name, scores in zip(z['names'], z['scores']) if name in names}
            for unit in np.unique(z['groups']):
                mask = z['groups'] == unit
                groups.append((z['y'][mask], {name: lookup[name][mask] for name in names}))

    repeated = {pair: [] for pair in PAIRS}
    shifts = {pair: [] for pair in PAIRS}
    for repeat in range(8):
        rng = np.random.default_rng(7623+repeat)
        partitions = [counts_for_two_parts(np.arange(len(y)), y, task, rng) for y, _ in groups]
        priors = [[y[split[side]].mean() for (y, _), split in zip(groups, partitions)] for side in (0, 1)]
        domains = [Frontier(p) for p in priors]
        for first, second in PAIRS:
            polys = []
            for side in (0, 1):
                differences = [pairwise_auc(y[part[side]], score[first][part[side]])
                               - pairwise_auc(y[part[side]], score[second][part[side]])
                               for (y, score), part in zip(groups, partitions)]
                polys.append(domains[side].polynomial(differences))
            checked = []
            for side in (0, 1):
                _, witness = domains[side].bounded(polys[side], common=True)
                other = 1-side
                # Validation applies the selected normalized shift without changing it.
                # Mixture shares differ by at most rounding, so confirm the shift is still feasible.
                factor = np.where(witness > 0,
                                  np.divide(domains[other].upper, witness, out=np.ones_like(domains[other].upper),
                                            where=witness > 0),
                                  np.divide(domains[other].lower, witness, out=np.ones_like(domains[other].lower),
                                            where=witness < 0))
                scale = min(1., float(factor.min()))
                fixed = witness*scale
                shifts[first, second].append((scale, float(np.max(np.abs(fixed)))))
                checked.append(np.stack([polys[other].constant, polys[other].evaluate(fixed)]))
            repeated[first, second].append(np.mean(checked, axis=0))

    rows = []
    for key, values in repeated.items():
        empirical = np.mean(values, axis=0)
        index = np.random.default_rng(1973).integers(0, len(groups), (5000, len(groups)))
        interval = np.quantile(empirical[:, index].mean(axis=2), [.025, .975], axis=1)
        feasible, norms = np.array(shifts[key]).T
        rows.append(dict(task=task, nominal_higher=key[0], challenger=key[1], participants_or_blocks=len(groups),
                         independence_gap=empirical[0].mean(), independence_low=interval[0, 0],
                         independence_high=interval[1, 0], witness_gap=empirical[1].mean(),
                         witness_low=interval[0, 1], witness_high=interval[1, 1],
                         mean_radius=norms.mean(), minimum_feasibility_scale=feasible.min()))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    results = [entry for task in ('mcd', 'physio', 'A', 'B') for entry in validate(args.root, task)]
    pd.DataFrame(results).to_csv(args.root / 'heldout_rank_witnesses.csv', index=False, float_format='%.10f')
    print(pd.DataFrame(results).round(4).to_string(index=False))
