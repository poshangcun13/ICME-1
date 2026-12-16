"""Test which temporal jitter laws retain a hidden event origin at fixed severity."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, participant_split
from prepare_eeg import OUT
from summarize_evidence import paired_interval
from time_regions import nested_subject_splits


BINS = 15


def shift_laws(length):
    distances = np.minimum(np.arange(length), length - np.arange(length))
    maximum = int(distances.max())
    uniform = np.full(length, 1 / length)
    constraints = np.vstack((np.ones(length), distances, distances ** 2))
    target = constraints @ uniform
    yield 'uniform', uniform
    distance_constraints = np.vstack((np.ones(maximum + 1), np.arange(maximum + 1), np.arange(maximum + 1) ** 2))
    for support in combinations(range(maximum + 1), 3):
        mass = np.linalg.solve(distance_constraints[:, support], target)
        if min(mass) < 1e-8:
            continue
        weights = np.zeros(length)
        for distance, w in zip(support, mass):
            index = distances == distance
            weights[index] = w / index.sum()
        assert np.allclose(constraints @ weights, target)
        yield 'offsets_' + '_'.join(map(str, support)), weights


def tasks(dataset, nested):
    p300 = dataset == 'p300'
    metadata = 'offset' if p300 else 'run'
    keys = {'original', 'y', 'group', metadata}
    train = load_arrays('timing_p300_train' if p300 else f'timing_{dataset}', keys)
    if p300:
        test = load_arrays('timing_p300_test', keys)
        for participant in ('A', 'B'):
            training = (train['group'] == participant) & (train['offset'] < 70)
            fitting_y = np.repeat(train['y'][training, None, :], 15, axis=1).ravel()
            for split, cohort in [('development', train), ('confirmation', test)]:
                testing = cohort['group'] == participant
                if split == 'development':
                    testing &= cohort['offset'] >= 70
                y = np.repeat(cohort['y'][testing, None, :], 15, axis=1).ravel()
                block = np.repeat(cohort['offset'][testing] // 5, 180)
                yield participant, split, train['original'][training], fitting_y, cohort['original'][testing], y, block
    else:
        fit, cal, dev, holdout = participant_split(train['group'], dataset == 'mcd')
        runs = [('stage', None)] if dataset == 'mcd' else [('imagery', (4, 8, 12)), ('execution', (3, 7, 11))]
        for task, included in runs:
            valid = np.ones(len(fit), bool) if included is None else np.isin(train['run'], included)
            definitions = [('development', fit | cal, dev), ('confirmation', fit | cal, holdout)]
            if nested:
                definitions = [(f'outer_{i}', a | b, c) for i, (a, b, c) in enumerate(nested_subject_splits(train['group'], dataset))]
            for split, base, div in definitions:
                training = base & valid
                testing = div & valid
                yield task, split, train['original'][training], train['y'][training], train['original'][testing], train['y'][testing], train['group'][testing]


def evaluate(train, train_y, test, test_y, group, direct_fit):
    train = train.reshape(len(train_y), -1, BINS).astype(np.float64)
    test = test.reshape(len(test_y), -1, BINS).astype(np.float64)
    train -= train.mean(axis=-1, keepdims=True)
    test -= test.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(train**2, axis=(0, 2), keepdims=True)).clip(.03)
    train /= scale
    test /= scale
    contrast = train[train_y == 1].mean(axis=0) - train[train_y == 0].mean(axis=0)
    freq = np.fft.rfft(contrast, axis=-1)
    total = np.sum(np.abs(freq[..., 1:]) ** 2)
    test_freq = np.fft.rfft(test, axis=-1)
    labels = dict((g, np.repeat(test_y[group == g], BINS)) for g in np.unique(group))
    rows = []
    laws = list(shift_laws(BINS))
    energies = {law: np.sum(np.abs((freq * np.fft.rfft(w))[..., 1:]) ** 2) / total for law, w in laws}
    ordered = sorted((name for name in energies if name != 'uniform'), key=energies.get)
    endpoint = {ordered[0]: 'lower', ordered[-1]: 'higher'}
    for law, weights in laws:
        filter_response = np.fft.rfft(weights)
        filtered_freq = freq * filter_response
        retained = np.sum(np.abs(filtered_freq[..., 1:]) ** 2) / total
        cross_correlation = np.sum(test_freq * filtered_freq[None].conj(), axis=1)
        scores = np.fft.irfft(cross_correlation, n=BINS, axis=-1)
        fitted_scores = None
        if direct_fit and law in endpoint:
            active = np.flatnonzero(weights > 0)
            reshaped_train = train.astype(np.float32)
            expanded = np.concatenate([np.roll(reshaped_train, -k, axis=-1).reshape(len(train), -1) for k in active])
            fitted = LogisticRegression(C=.01, max_iter=180, solver='liblinear').fit(
                expanded, np.tile(train_y, len(active)), sample_weight=np.repeat(weights[active], len(train_y)),
            )
            fitted_scores = np.column_stack([
                fitted.decision_function(np.roll(test, -k, axis=-1).reshape(len(test), -1)) if weights[k] > 0 else np.zeros(len(test))
                for k in range(BINS)
            ])
        for unit, label in labels.items():
            evaluation = scores[group == unit].ravel()
            likelihood = np.tile(weights, len(label) // BINS)
            auc = roc_auc_score(label, evaluation, sample_weight=likelihood) if retained > 1e-14 else .5
            direct_auc = np.nan if fitted_scores is None else roc_auc_score(label, fitted_scores[group == unit].ravel(), sample_weight=likelihood)
            rows.append(dict(law=law, group=unit, retained=retained, auc=auc,
                             endpoint=endpoint.get(law, ''), direct_auc=direct_auc,
                             mean_offset=weights @ np.minimum(np.arange(BINS), BINS - np.arange(BINS)),
                             rms_offset=np.sqrt(weights @ np.minimum(np.arange(BINS), BINS - np.arange(BINS)) ** 2)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--nested', action='store_true')
    parser.add_argument('--direct', action='store_true')
    args = parser.parse_args()
    files = []
    for task, split, x, y, test, test_y, group in tasks(args.dataset, args.nested):
        frame = evaluate(x, y, test, test_y, group, args.direct)
        summary = frame.groupby('law')[['retained', 'auc']].mean().sort_values('retained', ascending=False)
        non_uniform = summary.drop('uniform')
        correlation = spearmanr(non_uniform.retained, non_uniform.auc).statistic
        print(task, split, 'severity-matched laws', len(summary), 'held-out rank correlation', round(correlation, 4), flush=True)
        print(summary.iloc[[0, 1, -1]].round(4).to_string(), flush=True)
        files.append(frame.assign(task=task, split=split))
    complete = pd.concat(files, ignore_index=True)
    endpoint = complete[complete.endpoint != '']
    index = ['task', 'group'] if args.nested and args.dataset != 'p300' else ['task', 'split', 'group']
    measures = ['auc', 'direct_auc'] if args.direct else ['auc']
    for metric in measures:
        endpoint_values = endpoint.pivot(index=index, columns='endpoint', values=metric)
        for cluster, pile in endpoint_values.groupby(index[:-1]):
            difference = (pile.higher - pile.lower).to_numpy()
            print(cluster, metric, 'high-low', round(difference.mean(), 5), '95% CI', paired_interval([difference]).round(5), flush=True)
    mode = '_nested' if args.nested else ''
    complete.to_csv(OUT / f'clock_laws_{args.dataset}{mode}.csv', index=False)


if __name__ == '__main__':
    main()
