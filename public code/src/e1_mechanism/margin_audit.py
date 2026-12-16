"""Check the Gaussian score-sign prediction against exact expected empirical AUROC."""

import argparse

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score
import torch

from linear_mechanism import OUT, RHO, GRID, assign, predict, ridge_fit, splits


def assignment_probabilities(y, groups, rho):
    slots = assign(y, groups, rho, 82931)
    _, group = np.unique(groups, return_inverse=True)
    keys = group*2 + y
    counts = np.bincount(keys*3 + slots, minlength=(group.max()+1)*6).reshape(-1, 3)
    selected = counts[keys]
    return selected / selected.sum(axis=1, keepdims=True)


def moments(y, scores, probability):
    y = y.astype(bool)
    weights = probability / np.where(y, y.sum(), (~y).sum())[:, None]
    means = np.sum((scores*weights)[y]), np.sum((scores*weights)[~y])
    var = (np.sum((np.square(scores[y]-means[0])*weights[y])),
           np.sum((np.square(scores[~y]-means[1])*weights[~y])))
    difference = means[0]-means[1]
    if sum(var) > 0:
        return difference, float(ndtr(difference/np.sqrt(sum(var))))
    return difference, float(.5 + .5*np.sign(difference))


def expected_auc(y, scores, probability):
    return roc_auc_score(np.repeat(y, 3), scores.ravel(), sample_weight=probability.ravel())


def run(dataset):
    output = []
    for code, dose in (GRID[2:6] if dataset == "p300" else GRID[2:]):
        for task, fold, source, target in splits(dataset, code):
            tests = [(int(unit), target.cluster == unit) for unit in np.unique(target.cluster)]
            groups = [(unit, rows) for unit, rows in tests if 0 < target.y[rows].mean() < 1]
            for rho in RHO[1:]:
                seed = 66103 + fold
                train_slots = assign(source.y, source.block, rho, seed)
                beta = ridge_fit(source.wave[np.arange(len(source.y)), train_slots], source.y)[0]
                scores = predict(target, {"associated": beta})["associated"].astype(float)
                laws = [assignment_probabilities(target.y, target.block, direction*rho) for direction in (1, 0, -1)]
                for unit, rows in groups:
                    y, x = target.y[rows], scores[rows]
                    pm, pz, pr = [law[rows] for law in laws]
                    same, _ = moments(y, x, pm)
                    independent, _ = moments(y, x, pz)
                    reverse, gaussian = moments(y, x, pr)
                    exact = expected_auc(y, x, pr)
                    score_scale = max(x[:, 1].std(), 1e-9)
                    output.append(dict(task=task, fold=fold, unit=unit, dose_ms=dose, rho=rho,
                                       independent_margin=independent/score_scale,
                                       odd_margin=(same-reverse)/(2*score_scale),
                                       reverse_margin=reverse/score_scale, reverse_gaussian=gaussian,
                                       reverse_exact_auc=exact))
        print(f"{dataset}: {dose:g} ms margin audit complete", flush=True)
    pd.DataFrame(output).to_csv(OUT / f"{dataset}_margin_units.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("mcd", "physio", "p300"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.datasets:
        run(name)
