"""Evaluate EEG evidence aggregation and spectrum-matched temporal probes."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.covariance import OAS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_eeg import OUT


def participant_split(groups, stage):
    rng = np.random.default_rng(31127)
    levels = (np.unique(groups[groups < 100]), np.unique(groups[groups >= 100])) if stage else (np.unique(groups),)
    pieces = [[] for _ in range(4)]
    for level in levels:
        ordered = rng.permutation(level)
        for piece, selected in zip(pieces, np.split(ordered, np.round(np.array([0.49, 0.65, 0.77]) * len(level)).astype(int))):
            piece.extend(selected)
    return [np.isin(groups, piece) for piece in pieces]


def logistic(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=100, solver='liblinear'))
    return model.fit(x, y)


def load_arrays(name, keys):
    with np.load(OUT / f'{name}.npz') as archive:
        requested = set(keys)
        if name.endswith('p300_test') and 'y' in requested and 'y' not in archive:
            requested.remove('y')
            data = {key: archive[key] for key in requested | {'group', 'offset'}}
            data['y'] = p300_official_labels(data['group'], data['offset'])
            return data
        return {key: archive[key] for key in requested}


def p300_official_labels(groups, offsets):
    grid = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_'
    with np.load(OUT / 'p300_train.npz') as train:
        empirical = train['y'].reshape(-1, 2, 6).argmax(axis=-1)
        expected = [divmod(grid.index(char), 6)[::-1] for char in train['char']]
        assert np.array_equal(empirical, expected)
    labels = np.zeros((len(groups), 12), dtype=int)
    for person in ('A', 'B'):
        string = (OUT / f'official_p300_labels_{person}.txt').read_text(encoding='utf-8-sig').strip()
        assert len(string) == 100 and set(string).issubset(grid)
        rows = np.flatnonzero(groups == person)
        index = [grid.index(string[pos]) for pos in offsets[rows]]
        row, column = np.divmod(index, 6)
        labels[rows, column] = labels[rows, row + 6] = 1
    return labels


def binary_scores(model, x):
    score = model.decision_function(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1])
    return np.stack((-score / 2, score / 2), axis=-1)


def p300_scores(model, x):
    score = model.decision_function(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1])
    return score.reshape(len(score), score.shape[1], 2, 6).transpose(0, 2, 1, 3).reshape(-1, score.shape[1], 6)


def prepare_episodes(dataset, mode, confirmation, feature='window'):
    p300 = dataset == 'p300'
    keys = {'y', 'group', 'offset', feature} if p300 else {'y', 'group', 'run', feature}
    data = load_arrays('p300_train' if p300 else dataset, keys)
    all_x = data[feature]
    if p300:
        test = load_arrays('p300_test', {'y', 'group', 'offset', feature}) if confirmation else data
        mask_fit = (data['group'] == mode) & (data['offset'] < 55)
        mask_cal = (data['group'] == mode) & (data['offset'] >= 55) & (data['offset'] < 70)
        mask_test = (test['group'] == mode) & ((test['offset'] >= 70) | confirmation)
        fit_y = np.broadcast_to(data['y'][mask_fit, None], all_x[mask_fit].shape[:-1]).reshape(-1)
        model = logistic(all_x[mask_fit].reshape(-1, all_x.shape[-1]), fit_y)
        cal = p300_scores(model, all_x[mask_cal])
        cal_y = data['y'][mask_cal].reshape(-1, 6).argmax(axis=-1)
        eval_scores = p300_scores(model, test[feature][mask_test])
        eval_y = test['y'][mask_test].reshape(-1, 6).argmax(axis=-1)
        groups = np.repeat(test['offset'][mask_test] // 5, 2)
        return cal, cal_y, eval_scores, eval_y, groups

    mask_fit, mask_cal, mask_discovery, mask_confirmation = participant_split(data['group'], dataset == 'mcd')
    in_task = np.ones(len(all_x), bool) if dataset == 'mcd' else np.isin(data['run'], mode)
    mask_fit &= in_task
    mask_cal &= in_task
    mask_test = (mask_confirmation if confirmation else mask_discovery) & in_task
    x_fit = all_x[mask_fit]
    y_fit = np.repeat(data['y'][mask_fit], x_fit.shape[1])
    model = logistic(x_fit.reshape(-1, x_fit.shape[-1]), y_fit)
    return (binary_scores(model, all_x[mask_cal]), data['y'][mask_cal],
            binary_scores(model, all_x[mask_test]), data['y'][mask_test], data['group'][mask_test])


def make_schedules(length, split):
    rng = np.random.default_rng(20536)
    for count in ((2, 4, 8) if split == 'cal' else (2, 3, 4, 6, 8, 12)):
        starts = np.linspace(0, length - count, min(5, length - count + 1)).astype(int)
        dense = [np.arange(start, start + count) for start in starts]
        if split == 'cal':
            yield 'dense', count, dense
            yield 'random', count, [np.sort(rng.choice(length, count, replace=False)) for _ in range(5)]
        else:
            yield 'dense', count, dense
            spaced = [np.linspace(lo, hi, count).round().astype(int) for lo, hi in ((0, length - 1), (1, length - 1), (0, length - 2))]
            yield 'spaced', count, spaced
            if count >= 4:
                yield 'partial_replay', count, [np.r_[s[:2], np.repeat(s[2], count - 2)] for s in spaced]


class CorrelatedScores:
    """Shared Gaussian covariance and lag-only alternative, fit on held-out calibration scores."""

    def __init__(self, score, labels):
        label = np.eye(score.shape[-1])[labels][:, None, :]
        score = score - score.mean(axis=-1, keepdims=True)
        center = np.where(label == 1, 1 - 1 / score.shape[-1], -1 / score.shape[-1])
        effect = (center * score).sum(axis=(0, 2)) / (center * center).sum()
        residuals = (score - center * effect[None, :, None]).transpose(0, 2, 1).reshape(-1, score.shape[1])
        self.covariance = OAS().fit(residuals).covariance_
        self.effect = effect
        length = len(effect)
        mean_diagonals = np.array([np.diag(self.covariance, k=lag).mean() for lag in range(length)])
        distance = np.abs(np.arange(length)[:, None] - np.arange(length))
        self.stationary = mean_diagonals[distance]
        floor = mean_diagonals[0] * .03
        minimum = np.linalg.eigvalsh(self.stationary).min()
        self.stationary += np.eye(length) * max(floor - minimum, 0)
        self.rho = np.mean(mean_diagonals[1:] / mean_diagonals[0])
        self.rho = float(np.clip(self.rho, 0, .95))

    def values(self, score, indices):
        selected = score[:, indices]
        count = len(indices)
        uniq = np.unique(indices)
        unique_score = score[:, uniq]
        span = int(np.ptp(indices)) + 1
        weights = np.linalg.solve(self.covariance[np.ix_(uniq, uniq)], self.effect[uniq])
        lag_weights = np.linalg.solve(self.stationary[np.ix_(uniq, uniq)], np.full(len(uniq), self.effect.mean()))
        return {
            'sum': selected.sum(axis=1),
            'mean': selected.mean(axis=1),
            'unique_mean': unique_score.mean(axis=1),
            'exchangeable': unique_score.sum(axis=1) / (1 + (len(uniq) - 1) * self.rho),
            'span_cal': selected.mean(axis=1),
            'lag_cov': np.einsum('etk,t->ek', unique_score, lag_weights),
            'full_cov': np.einsum('etk,t->ek', unique_score, weights),
        }, (count, span, len(uniq))


def log_loss(labels, logits):
    return logsumexp(logits, axis=-1) - logits[np.arange(len(labels)), labels]


def fit_calibration(estimator, scores, labels):
    batches = {}
    metadata = []
    repeated = []
    for _, _, schedules in make_schedules(scores.shape[1], 'cal'):
        for indices in schedules:
            values, (count, span, _) = estimator.values(scores, indices)
            repeated.append(labels)
            metadata.append(np.broadcast_to(np.log([count, span]), (len(labels), 2)))
            for name, value in values.items():
                batches.setdefault(name, []).append(value)
    meta = np.concatenate(metadata)
    y = np.concatenate(repeated)
    chosen = {}
    for name, parts in batches.items():
        logits = np.concatenate(parts)
        columns = np.column_stack((np.ones(len(y)), meta)) if name == 'span_cal' else np.ones((len(y), 1))

        def loss(params):
            scales = np.exp(columns @ params)
            value = log_loss(y, logits * scales[:, None]).mean()
            return value + 1e-3 * np.dot(params[1:], params[1:])

        fit = minimize(loss, np.zeros(columns.shape[1]), bounds=[(-6, 6)] + [(-2, 2)] * (columns.shape[1] - 1), method='L-BFGS-B')
        chosen[name] = fit.x
    return chosen


def aggregation(cal, cal_y, test, test_y, groups):
    estimator = CorrelatedScores(cal, cal_y)
    parameters = fit_calibration(estimator, cal, cal_y)
    rows = []
    for schedule, size, schedules in make_schedules(test.shape[1], 'test'):
        for subset, indices in enumerate(schedules):
            variants, (count, span, _) = estimator.values(test, indices)
            variants['sum_raw'] = variants['sum']
            for name, logit in variants.items():
                params = parameters.get(name, [0.0])
                design = [1, np.log(count), np.log(span)] if name == 'span_cal' else [1]
                logit = logit * np.exp(np.dot(params, design))
                probability = np.exp(logit - logsumexp(logit, axis=-1, keepdims=True))
                target = np.eye(logit.shape[-1])[test_y]
                rows.append(pd.DataFrame(dict(method=name, schedule=schedule, size=size, subset=subset,
                                              group=groups, nll=log_loss(test_y, logit),
                                              brier=((probability - target) ** 2).sum(axis=-1),
                                              confidence=probability.max(axis=-1),
                                              correct=logit.argmax(axis=-1) == test_y)))
    print('Residual average correlation', round(estimator.rho, 4), flush=True)
    return pd.concat(rows, ignore_index=True)


def phase_analysis(dataset, mode, confirmation):
    feature_names = ('erp', 'shift', 'phase', 'psd')
    p300 = dataset == 'p300'
    keys = {'y', 'group', 'offset', *feature_names} if p300 else {'y', 'group', 'run', *feature_names}
    proper = 'p300_train' if p300 else dataset
    source = load_arrays(proper, keys)
    target = load_arrays('p300_test', keys) if p300 and confirmation else source
    if p300:
        train_mask = (source['group'] == mode) & (source['offset'] < 70)
        test_mask = (target['group'] == mode) & ((target['offset'] >= 70) | confirmation)
        y_train = np.repeat(source['y'][train_mask, None, :], 15, axis=1).ravel()
        y_test = np.repeat(target['y'][test_mask, None, :], 15, axis=1).ravel()
        groups = np.repeat(target['offset'][test_mask] // 5, 180)
    else:
        fit, cal, discovery, confirm = participant_split(source['group'], dataset == 'mcd')
        is_task = np.ones(len(fit), bool) if dataset == 'mcd' else np.isin(source['run'], mode)
        train_mask = (fit | cal) & is_task
        test_mask = (confirm if confirmation else discovery) & is_task
        y_train, y_test = source['y'][train_mask], target['y'][test_mask]
        groups = target['group'][test_mask]
    rows = []
    for train_name in feature_names:
        x_train = source[train_name][train_mask]
        model = logistic(x_train.reshape(-1, x_train.shape[-1]), y_train)
        test_names = feature_names[:3] if train_name == 'erp' else (train_name,)
        for test_name in test_names:
            x_test = target[test_name][test_mask]
            decision = model.decision_function(x_test.reshape(-1, x_test.shape[-1]))
            if p300:
                trial_decision = decision.reshape(-1, 15, 2, 6).sum(axis=1)
                trial_target = y_test.reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                character = (trial_decision.argmax(axis=-1) == trial_target).all(axis=-1).mean()
            else:
                character = np.nan
            print(train_name, '->', test_name, 'AUC', round(roc_auc_score(y_test, decision), 4),
                  'balanced accuracy', round(balanced_accuracy_score(y_test, decision > 0), 4),
                  'character accuracy', round(character, 4), flush=True)
            rows.append(pd.DataFrame(dict(group=groups, y=y_test, score=decision, train=train_name, test=test_name)))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('study', choices=['aggregation', 'phase'])
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    options = {'mcd': [('stage', None)], 'physio': [('imagery', (4, 8, 12)), ('execution', (3, 7, 11))],
               'p300': [('A', 'A'), ('B', 'B')]}
    for label, mode in options[args.dataset]:
        print(args.dataset, label, args.study, flush=True)
        if args.study == 'phase':
            df = phase_analysis(args.dataset, mode, args.confirmation)
        else:
            feature = 'erp' if args.dataset == 'p300' else 'window'
            arrays = prepare_episodes(args.dataset, mode, args.confirmation, feature)
            print('Calibration, test and test groups', arrays[0].shape, arrays[2].shape, len(np.unique(arrays[-1])), flush=True)
            df = aggregation(*arrays)
            print(df.groupby(['schedule', 'method'])[['nll', 'brier', 'correct', 'confidence']].mean().round(4), flush=True)
        split = 'confirmation' if args.confirmation else 'development'
        df.to_csv(OUT / f'{args.dataset}_{label}_{args.study}_{split}.csv', index=False)


if __name__ == '__main__':
    main()
