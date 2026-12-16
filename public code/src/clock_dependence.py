"""Detect label-dependent timing when all timing and class marginals are matched."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from joint_clock_prior import OFFSETS, PRIORS, conditional_templates, weighted_simplex
from prepare_eeg import OUT
from summarize_evidence import paired_interval
from unlabeled_clock import experiments, roll_batch


MARGINAL = np.array([.40, .20, .40])
CONDITIONS = {'independent': 0., 'moderate': .20, 'strong': .35}


def profile_gain(alt, null, observed):
    error_to_null = weighted_simplex(null, observed.ravel())[1].min()
    data = alt - observed.ravel()[None, :]
    gram = data @ data.T + np.eye(6) * 1e-8
    unconstrained = np.full(6, 1 / 6)

    def objective(q):
        return q @ gram @ q, 2 * gram @ q

    full = minimize(objective, unconstrained, jac=True, method='SLSQP', bounds=[(0, 1)] * 6,
                    constraints=[{'type': 'eq', 'fun': lambda q: q.sum() - 1,
                                  'jac': lambda q: np.ones_like(q)}],
                    options={'ftol': 1e-10, 'maxiter': 160})
    if not full.success:
        raise RuntimeError(full.message)
    return max(float(error_to_null - full.fun), 0) / max(np.sum(observed**2), 1e-12)


class DependenceTest:
    def __init__(self, x, labels):
        centered = x - x.mean(axis=-1, keepdims=True)
        self.scale = np.sqrt(np.mean(centered**2, axis=(0, 2), keepdims=True)).clip(.03)
        templates = conditional_templates((centered / self.scale).astype(np.float64), labels)
        self.templates = templates
        spectrum = np.fft.rfft(templates, axis=-1)[..., 1:]
        self.sensor_span = []
        self.sensor_rank = []
        for f in range(spectrum.shape[-1]):
            u, singular, _ = np.linalg.svd(spectrum[..., f].T, full_matrices=False)
            self.sensor_span.append(u)
            self.sensor_rank.append(float(singular[-1] / max(singular[0], 1e-12)))
        source_profiles = spectrum[0] + PRIORS[:, None, None] * (spectrum[1] - spectrum[0])
        self.projective_profile = source_profiles / np.sqrt(np.maximum((np.abs(source_profiles)**2).sum(axis=1, keepdims=True), 1e-16))
        self.alt = np.stack([np.roll(templates, offset, axis=-1).reshape(2, -1) for offset in OFFSETS], axis=1).reshape(6, -1)
        compact = self.alt.reshape(2, 3, -1)
        self.null = compact[0] + PRIORS[:, None, None] * (compact[1] - compact[0])

    def test(self, observed):
        spectrum = np.fft.rfft(observed, axis=-1)[..., 1:]
        null_fit = (np.abs(np.einsum('pcf,cf->pf', self.projective_profile.conj(), spectrum))**2).sum(axis=-1).max()
        unrestricted = sum((np.abs(column.conj().T @ spectrum[:, f])**2).sum()
                           for f, column in enumerate(self.sensor_span))
        sensor_energy = np.sum(np.abs(spectrum)**2)
        score = max(float(unrestricted - null_fit), 0) / max(sensor_energy, 1e-12)
        angular = max(float(unrestricted - null_fit), 0) / max(unrestricted, 1e-12)
        score_rank = max(float(unrestricted - null_fit), 0) / max(np.sum(np.abs(self.sensor_rank)), 1e-12)
        relative_lsq = profile_gain(self.alt, self.null, observed)
        return dict(projective=score, projective_angular=angular, projective_rank=score_rank, joint_lsq=relative_lsq)

    def scaling(self, x):
        return (x - x.mean(axis=-1, keepdims=True)) / self.scale


def mixture_mean(data, class_laws):
    total = np.zeros_like(data[0], dtype=np.float64)
    for label in range(2):
        for offset, intensity in zip(OFFSETS, class_laws[label]):
            total += .5 * intensity * np.roll(data[label], offset, axis=-1)
    return total


def finite_mix(wave, sampled, laws, rng):
    parts = []
    n = len(sampled[0])
    marginal = np.round(n * 2 * MARGINAL).astype(int)
    marginal[1] += n * 2 - marginal.sum()
    for label in range(2):
        if label == 0:
            counts = np.round(n * laws[label]).astype(int)
            counts[1] += n - counts.sum()
        else:
            counts = marginal - counts
        assert counts.sum() == n and np.min(counts) >= 0
        shifts = rng.permutation(np.repeat(OFFSETS, counts))
        parts.append(roll_batch(wave[sampled[label]], shifts).sum(axis=0, dtype=np.float64))
    return (parts[0] + parts[1]) / (2 * n)


def simulated(source, heldout, groups, seed):
    train, _, labels = source
    target, _, test_y = heldout
    test = DependenceTest(train, labels)
    normalized = test.scaling(target)
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(groups))
    units = np.array_split(order, max(2, len(order) // 3))
    rows = []
    for n, unit in enumerate(units):
        real_group = np.isin(groups, unit)
        wave = normalized[real_group]
        y = test_y[real_group]
        if np.bincount(y).min() < 12:
            continue
        avg = conditional_templates(wave, y)
        count = int(min(250, len(y) // 2))
        replicates = [tuple(rng.choice(np.flatnonzero(y == k), count, replace=count > np.sum(y == k))
                            for k in (0, 1)) for _ in range(8)]
        for condition, effect in CONDITIONS.items():
            for sign in (-1, 1) if effect else (1,):
                offset = np.array([effect * sign, 0, -effect * sign])
                class_laws = np.stack((MARGINAL + offset, MARGINAL - offset))
                views = [('expected', 0, mixture_mean(avg, class_laws))]
                views.extend(('finite', number, finite_mix(wave, picked, class_laws, rng))
                             for number, picked in enumerate(replicates))
                for mode, rep, observed in views:
                    scores = test.test(observed)
                    rows.extend(dict(cohort=n, draw=rep, sampling=mode, severity=condition,
                                     direction=sign, method=method, score=score)
                                for method, score in scores.items())
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    args = parser.parse_args()
    rows = []
    for task, fold, source, target, groups in experiments(args.dataset, args.dataset != 'p300'):
        measured = simulated(source, target, groups, 520917 + fold)
        rows.append(measured.assign(task=task, fold=fold))
        print(task, fold, 'done', flush=True)
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(OUT / f'clock_dependence_{args.dataset}.csv', index=False)
    for key, cases in results.groupby(['task', 'sampling', 'method']):
        cohorts = cases.groupby(['fold', 'cohort', 'severity']).score.mean().unstack()
        improvement = (cohorts.strong - cohorts.independent).to_numpy()
        moderate = (cohorts.moderate - cohorts.independent).mean()
        label = np.repeat([0, 1], len(cohorts))
        auc = roc_auc_score(label, np.r_[cohorts.independent, cohorts.strong])
        print(key, 'controls', len(cohorts), 'paired score gain', round(improvement.mean(), 5),
              paired_interval([improvement]).round(5), 'derived AUROC', round(auc, 4),
              'moderate', round(moderate, 5), flush=True)


if __name__ == '__main__':
    main()
