"""Measure the decoding consequence of reversing a hidden label–timing association."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from clock_dependence import MARGINAL
from contiguous_clock import splits as contiguous_splits
from evaluate_eeg import logistic
from joint_clock_prior import OFFSETS
from prepare_eeg import OUT
from summarize_evidence import paired_interval
from unlabeled_clock import experiments, roll_batch


def matched_assignments(labels, orientation, rng):
    n = len(labels)
    counts = np.round(n * MARGINAL).astype(int)
    counts[1] += n - counts.sum()
    n1 = labels.sum()
    center = round(counts[1] * n1 / n)
    start = round(counts[0] * n1 / n)
    step = round(min(n1, n - n1) * .35) * orientation
    low = max(0, n1 - center - counts[2])
    high = min(counts[0], n1 - center)
    start = np.clip(start + step, low, high)
    positive = np.array([start, center, n1 - center - start], dtype=int)
    negative = counts - positive
    assert min(positive.min(), negative.min()) >= 0 and positive.sum() == n1
    found = np.zeros(n, dtype=int)
    for kind, frequencies in enumerate((negative, positive)):
        found[labels == kind] = rng.permutation(np.repeat(OFFSETS, frequencies))
    assert np.array_equal([np.sum(found == k) for k in OFFSETS], counts)
    return found


def views(x, labels, groups, orientation, rng, contiguous):
    time = np.empty(len(x), dtype=int)
    for unit in np.unique(groups):
        mask = groups == unit
        time[mask] = matched_assignments(labels[mask], orientation, rng)
    if contiguous:
        picked = (time - OFFSETS[0]) // 2
        return x[np.arange(len(x)), picked], picked, np.nan
    view = roll_batch(x, time)
    a, b = (np.fft.rfft(data[:8], axis=-1) for data in (x, view))
    original = a[:, :, None] * a[:, None, :].conj()
    updated = b[:, :, None] * b[:, None, :].conj()
    relative_error = np.linalg.norm(original - updated) / np.linalg.norm(original)
    assert relative_error < 1e-5, relative_error
    return view.reshape(len(view), -1), None, float(relative_error)


def compare(source, target, groups, seed, contiguous):
    train, static_train, labels = source
    test, static_test, truth = target
    rng = np.random.default_rng(seed)
    source_group = np.zeros(len(labels), dtype=int)
    stable_scores = None
    if contiguous:
        fixed = logistic(static_train.reshape(-1, static_train.shape[-1]), np.repeat(labels, 3))
    else:
        fixed = logistic(static_train, labels)
        stable_scores = fixed.decision_function(static_test)
    waveform = {}
    audit = []
    for orientation in (-1, 0, 1):
        augmented, _, error = views(train, labels, source_group, orientation, rng, contiguous)
        waveform[orientation] = logistic(augmented, labels)
        audit.append(error)
    records = []
    for draw in range(12):
        for condition in (-1, 0, 1):
            transformed, slots, error = views(test, truth, groups, condition, rng, contiguous)
            audit.append(error)
            spectral = fixed.decision_function(static_test[np.arange(len(test)), slots]) if contiguous else stable_scores
            functions = {'spectral': spectral, **{str(policy): model.decision_function(transformed)
                                                        for policy, model in waveform.items()}}
            for strategy, scores in functions.items():
                for unit in np.unique(groups):
                    pick = groups == unit
                    records.append(dict(group=unit, draw=draw, train_policy=strategy, test_policy=condition,
                                        auc=roc_auc_score(truth[pick], scores[pick])))
    results = pd.DataFrame(records)
    results['max_relative_cross_spectral_error'] = max(audit)
    return results


def policy_difference(data, exact_spectral_control=True):
    cube = data.groupby(['fold', 'group', 'train_policy', 'test_policy']).auc.mean().unstack()
    sign1 = cube.xs('1', level='train_policy')
    sign2 = cube.xs('-1', level='train_policy')
    linked = (sign1[1] + sign2[-1]) / 2
    reversed = (sign1[-1] + sign2[1]) / 2
    values = linked - reversed
    control = cube.xs('spectral', level='train_policy')
    if exact_spectral_control:
        assert np.array_equal(control[1], control[-1])
    return linked, reversed, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--contiguous', action='store_true')
    args = parser.parse_args()
    frames = []
    source_loader = contiguous_splits if args.contiguous else experiments
    for task, fold, source, target, groups in source_loader(args.dataset, args.dataset != 'p300'):
        if args.contiguous:
            source_y, source_x, source_spectral = source
            target_y, target_x, target_spectral = target
            source, target = (source_x, source_spectral, source_y), (target_x, target_spectral, target_y)
        tables = compare(source, target, groups, 66103 + fold, args.contiguous)
        frames.append(tables.assign(task=task, fold=fold))
        print(task, fold, 'done', flush=True)
    data = pd.concat(frames, ignore_index=True)
    suffix = '_contiguous' if args.contiguous else ''
    data.to_csv(OUT / f'timing_shortcut_{args.dataset}{suffix}.csv', index=False)
    for task, table in data.groupby('task'):
        linked, reversed, change = policy_difference(table, not args.contiguous)
        print(task, len(change), 'same versus reversed orientation', round(linked.mean(), 4),
              round(reversed.mean(), 4), 'paired difference', round(change.mean(), 4),
              paired_interval([change.to_numpy()]).round(4), flush=True)


if __name__ == '__main__':
    main()
