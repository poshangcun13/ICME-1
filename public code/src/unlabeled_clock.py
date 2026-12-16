"""Adapt a timing-sensitive decoder using only the unlabeled target cohort mean."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import OUT
from summarize_evidence import paired_interval
from time_regions import nested_subject_splits


SCENARIOS = {
    'aligned': {0: 1},
    'delay_plus_2': {2: 1},
    'delay_minus_2': {-2: 1},
    'mixed_biased': {-1: .20, 1: .25, 3: .55},
    'mixed_reversed': {1: .20, -1: .25, -3: .55},
    'mixed_centered': {-2: .10, -1: .20, 0: .40, 1: .20, 2: .10},
    'uniform': None,
}


def roll_batch(signals, shifts):
    time = signals.shape[-1]
    index = (np.arange(time)[None, None, :] - shifts[:, None, None]) % time
    return np.take_along_axis(signals, index, axis=-1)


def vectors(n, mapping):
    law = np.full(n, 1 / n) if mapping is None else np.zeros(n)
    if mapping:
        for offset, value in mapping.items():
            law[offset % n] += value
    return law


def fit_clock(source_mean, target_samples):
    n = source_mean.shape[-1]
    axes = np.stack([np.roll(source_mean, k, axis=-1).ravel() for k in range(n)], axis=1)
    target = target_samples.mean(axis=0).ravel()
    ridge = max(np.sum(source_mean**2) * .02, 1e-9)
    fixed = np.full(n, 1 / n)
    covariance = axes.T @ axes + ridge * np.eye(n)
    rhs = axes.T @ target + ridge * fixed

    def objective(q):
        return q @ covariance @ q - 2 * rhs @ q, 2 * (covariance @ q - rhs)

    solution = minimize(objective, fixed, jac=True, method='SLSQP', bounds=[(0, 1)] * n,
                        constraints=[{'type': 'eq', 'fun': lambda q: q.sum() - 1,
                                      'jac': lambda q: np.ones_like(q)}],
                        options={'ftol': 1e-10, 'maxiter': 200})
    if not solution.success:
        raise RuntimeError(solution.message)
    return np.maximum(solution.x, 0) / np.maximum(solution.x, 0).sum()


def samples(data, mask):
    y = data['y'][mask]
    if y.ndim == 2:
        y = np.repeat(y[:, None, :], 15, axis=1).ravel()
    temporal = data['original'][mask]
    spectral = data['static'][mask]
    return temporal.reshape(len(y), -1, 15), spectral.reshape(len(y), -1), y


def experiments(dataset, nested):
    p300 = dataset == 'p300'
    keys = {'y', 'group', 'original', 'static', 'offset' if p300 else 'run'}
    source = load_arrays('timing_p300_train' if p300 else f'timing_{dataset}', keys)
    if p300:
        target = load_arrays('timing_p300_test', keys)
        for person in ('A', 'B'):
            train_mask = (source['group'] == person) & (source['offset'] < 70)
            eval_mask = target['group'] == person
            groups = np.repeat(target['offset'][eval_mask] // 5, 180)
            yield person, 0, samples(source, train_mask), samples(target, eval_mask), groups
        return
    ids = source['group']
    selected = np.ones(len(ids), bool) if dataset == 'mcd' else np.isin(source['run'], (4, 8, 12))
    if nested:
        splits = nested_subject_splits(ids, dataset)
    else:
        fit, val, _, holdout = participant_split(ids, stage=dataset == 'mcd')
        splits = [(fit, val, holdout)]
    for fold, (fit, validation, test) in enumerate(splits):
        train = (fit | validation) & selected
        test = test & selected
        yield 'stage' if dataset == 'mcd' else 'imagery', fold, samples(source, train), samples(source, test), ids[test]


def test_shifted(train, target, groups, p300, seed):
    raw_train, static_train, train_y = train
    raw_test, static_test, test_y = target
    centered = raw_train - raw_train.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(centered**2, axis=(0, 2), keepdims=True)).clip(.03)
    source = (centered / scale).astype(np.float64)
    test = ((raw_test - raw_test.mean(axis=-1, keepdims=True)) / scale).astype(np.float64)
    mean = source.mean(axis=0)
    base = logistic(source.reshape(len(source), -1), train_y)
    standardizer, regression = base.steps[0][1], base.steps[1][1]
    weight = (regression.coef_[0] / standardizer.scale_).reshape(source.shape[1:])
    static_model = logistic(static_train, train_y)
    static_logits = static_model.decision_function(static_test)
    static_logits = static_logits - np.mean(static_model.decision_function(static_train))
    n = source.shape[-1]
    displacements = np.stack([np.roll(weight, offset, axis=-1) for offset in range(n)], axis=0)
    augmented = np.concatenate([np.roll(source, offset, axis=-1).reshape(len(source), -1).astype(np.float32)
                                for offset in (-2, -1, 0, 1, 2)])
    augmentation_model = logistic(augmented, np.tile(train_y, 5))
    del augmented
    wave_norm = np.linalg.norm(weight)
    rng = np.random.default_rng(seed)
    collected = []
    group_ids = rng.permutation(np.unique(groups))
    halves = np.array_split(group_ids, 2)
    for scenario, probabilities in SCENARIOS.items():
        truth = vectors(n, probabilities)
        shift = rng.choice(n, size=len(test), p=truth)
        observed = roll_batch(test, shift)
        offset_scores = observed.reshape(len(test), -1) @ displacements.reshape(n, -1).T
        fixed_prior = vectors(n, {-2: .2, -1: .2, 0: .2, 1: .2, 2: .2})
        trained_jitter = augmentation_model.decision_function(observed.reshape(len(test), -1))
        for fold, evaluation in enumerate(halves):
            adapt = np.isin(groups, halves[1 - fold])
            estimate = fit_clock(mean, observed[adapt])
            wave = offset_scores @ estimate
            strength = float(np.linalg.norm(np.einsum('i,ict->ct', estimate, displacements)) / wave_norm)
            by_method = {
                'aligned_only': offset_scores[:, 0],
                'fixed_augmentation': offset_scores @ fixed_prior,
                'jitter_retrained': trained_jitter,
                'spectral_only': static_logits,
                'oracle_clock': offset_scores @ truth,
                'unlabeled_clock': wave,
                'single_offset': offset_scores[:, estimate.argmax()],
                'unlabeled_plus_spectral': wave + (1 - strength) * static_logits,
            }
            for name, score in by_method.items():
                for group in evaluation:
                    select = groups == group
                    labels = test_y[select]
                    logits = score[select]
                    char = np.nan
                    if p300:
                        char_y = labels.reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                        char_pred = logits.reshape(-1, 15, 2, 6).sum(axis=1).argmax(axis=-1)
                        char = (char_pred == char_y).all(axis=-1).mean()
                    collected.append(dict(scenario=scenario, method=name, unit=group,
                                          auc=roc_auc_score(labels, logits), character_accuracy=char,
                                          clock_total_variation=.5 * np.sum(np.abs(truth - estimate)),
                                          adaptation_units=len(halves[1 - fold])))
    return pd.DataFrame(collected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    parts = []
    for task, fold, x, target, group in experiments(args.dataset, args.nested):
        frame = test_shifted(x, target, group, args.dataset == 'p300', seed=64801 + fold)
        parts.append(frame.assign(task=task, fold=fold))
        print(task, fold, 'done', flush=True)
    results = pd.concat(parts, ignore_index=True)
    path = OUT / f'unlabeled_clock_{args.dataset}{"_nested" if args.nested else ""}.csv'
    results.to_csv(path, index=False)
    by_source = results.groupby(['task', 'scenario', 'method']).auc.mean().unstack().round(4)
    print(by_source.to_string(), flush=True)
    selected = results[results.scenario.isin(['delay_plus_2', 'delay_minus_2', 'mixed_biased', 'mixed_reversed'])]
    for task, cube in selected.groupby('task'):
        by_unit = cube.groupby(['unit', 'method']).auc.mean().unstack()
        for baseline in ('fixed_augmentation', 'jitter_retrained', 'single_offset', 'aligned_only', 'spectral_only'):
            difference = (by_unit.unlabeled_clock - by_unit[baseline]).to_numpy()
            print(task, 'compared with', baseline, round(difference.mean(), 4), paired_interval([difference]).round(4), flush=True)


if __name__ == '__main__':
    main()
