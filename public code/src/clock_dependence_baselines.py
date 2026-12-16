"""Compare the timing audit with joint-prior EM and an ordinary mean-shift score."""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clock_dependence import CONDITIONS, MARGINAL, DependenceTest
from joint_clock_prior import OFFSETS
from prepare_eeg import OUT
from unlabeled_clock import experiments


def clock_counts(n, likelihood):
    marginal = np.round(n * 2 * MARGINAL).astype(int)
    marginal[1] += n * 2 - marginal.sum()
    first = np.round(n * likelihood).astype(int)
    first[1] += n - first.sum()
    second = marginal - first
    assert first.sum() == second.sum() == n and min(first.min(), second.min()) >= 0
    return first, second


def fit_joint_classifier(train, labels, rng):
    m = min(1600, np.bincount(labels).min())
    source = [train[rng.choice(np.flatnonzero(labels == c), m, replace=False)] for c in (0, 1)]
    features = np.concatenate([np.roll(part, t, axis=-1).reshape(m, -1)
                               for part in source for t in OFFSETS])
    label = np.repeat(np.arange(6), m)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.025, solver='lbfgs', max_iter=160))
    return model.fit(features, label)


def em_score(posteriors):
    w = np.full(6, 1 / 6)
    for _ in range(130):
        posterior = posteriors * w[None, :]
        posterior /= posterior.sum(axis=-1, keepdims=True)
        updated = (.1 + posterior.sum(axis=0)) / (len(posterior) + .6)
        if np.max(np.abs(updated - w)) < 3e-6:
            w = updated
            break
        w = updated
    joint = w.reshape(2, 3)
    independent = joint.sum(axis=0, keepdims=True) * joint.sum(axis=1, keepdims=True)
    return np.abs(joint - independent).sum() / 2


def controls(source, target, groups, seed):
    train, _, train_labels = source
    test, _, labels = target
    audit = DependenceTest(train, train_labels)
    rng = np.random.default_rng(seed)
    model = fit_joint_classifier(train, train_labels, rng)
    all_wave = np.stack([np.roll(test, offset, axis=-1) for offset in OFFSETS], axis=1)
    probabilities = model.predict_proba(all_wave.reshape(len(test) * 3, -1)).reshape(len(test), 3, 6)
    all_wave = audit.scaling(all_wave)
    anchored_reference = sum(MARGINAL[i] * np.roll(audit.templates.mean(axis=0), offset, axis=-1)
                             for i, offset in enumerate(OFFSETS))
    units = rng.permutation(np.unique(groups))
    rows = []
    for cohort_id, selected in enumerate(np.array_split(units, max(2, len(units) // 3))):
        mask = np.isin(groups, selected)
        class_ids = [np.flatnonzero(mask & (labels == c)) for c in (0, 1)]
        n = min(250, mask.sum() // 2)
        draws = [np.stack([rng.choice(arr, n, replace=n > len(arr)) for arr in class_ids]) for _ in range(8)]
        for state, amount in CONDITIONS.items():
            for sign in (-1, 1) if amount else (1,):
                plan = clock_counts(n, MARGINAL + np.array([sign * amount, 0, -sign * amount]))
                for rep, sample in enumerate(draws):
                    idx = sample.ravel()
                    lag = np.concatenate([rng.permutation(np.repeat(np.arange(3), counts)) for counts in plan])
                    wave = all_wave[idx, lag].mean(axis=0, dtype=np.float64)
                    evidence = audit.test(wave)['joint_lsq']
                    scores = dict(moment_profile=evidence, joint_prior_em=em_score(probabilities[idx, lag]),
                                  generic_mean_shift=np.linalg.norm(wave-anchored_reference))
                    rows.extend(dict(cohort=cohort_id, draw=rep, severity=state, direction=sign,
                                     method=method, value=value) for method, value in scores.items())
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    args = parser.parse_args()
    frames = []
    for task, fold, source, target, groups in experiments(args.dataset, args.dataset != 'p300'):
        frames.append(controls(source, target, groups, 663013 + fold).assign(task=task, fold=fold))
        print(task, fold, 'done', flush=True)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / f'clock_dependence_baselines_{args.dataset}.csv', index=False)
    for note, group in result.groupby(['task', 'method']):
        strong = group[group.severity.eq('strong')].value
        null = group[group.severity.eq('independent')].value
        outcome = np.r_[np.zeros(len(null)), np.ones(len(strong))]
        print(note, 'single-batch detection AUROC', round(roc_auc_score(outcome, np.r_[null, strong]), 4), flush=True)


if __name__ == '__main__':
    main()
