"""Try to infer a hidden EEG time origin from a class-balanced waveform template."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import OUT


BINS = 15


def features(data, mask, name):
    result = data[name][mask]
    return result.reshape(-1, result.shape[-1])


def data_splits(dataset):
    p300 = dataset == 'p300'
    keys = {'y', 'group', 'original', 'static', 'offset' if p300 else 'run'}
    train = load_arrays('timing_p300_train' if p300 else f'timing_{dataset}', keys)
    final = load_arrays('timing_p300_test', keys) if p300 else train
    if p300:
        for subject in ['A', 'B']:
            same = train['group'] == subject
            training = same & (train['offset'] < 55)
            calibrating = same & (train['offset'] >= 55)
            testing = final['group'] == subject
            labels = [np.repeat(source['y'][mask, None, :], 15, axis=1).ravel()
                      for source, mask in [(train, training), (train, calibrating), (final, testing)]]
            groups = np.repeat(final['offset'][testing] // 5, 180)
            views = [(features(source, mask, 'original'), features(source, mask, 'static'))
                     for source, mask in [(train, training), (train, calibrating), (final, testing)]]
            yield subject, views, labels, groups
        return
    train_mask, cal_mask, _, test_mask = participant_split(train['group'], dataset == 'mcd')
    valid = np.ones(len(train_mask), bool) if dataset == 'mcd' else np.isin(train['run'], (4, 8, 12))
    masks = [mask & valid for mask in [train_mask, cal_mask, test_mask]]
    labels = [train['y'][mask] for mask in masks]
    groups = train['group'][masks[-1]]
    views = [(features(train, mask, 'original'), features(train, mask, 'static')) for mask in masks]
    yield 'stage' if dataset == 'mcd' else 'imagery', views, labels, groups


def correlations(x, templates):
    transformed = np.fft.rfft(x, axis=-1)
    kernels = np.fft.rfft(templates, axis=-1)
    cross = np.einsum('ecf,kcf->ekf', transformed, kernels.conj())
    return np.fft.irfft(cross, n=BINS, axis=-1)


def calibrate_prior(score):
    def loss(log_inverse_temp):
        z = score * np.exp(log_inverse_temp)
        return (logsumexp(z, axis=-1) - z[:, 0]).mean()

    result = minimize_scalar(loss, bounds=(-8, 8), method='bounded')
    return np.exp(result.x)


def pair(train, cal, test, train_y, cal_y, test_y, groups, p300):
    original = [raw.reshape(len(raw), -1, BINS).astype(np.float64) for raw, _ in [train, cal, test]]
    original = [x - x.mean(axis=-1, keepdims=True) for x in original]
    scale = np.sqrt(np.mean(original[0] ** 2, axis=(0, 2), keepdims=True)).clip(.03)
    fit, valid, evaluate = [x / scale for x in original]
    class_mean = np.stack([fit[train_y == label].mean(axis=0) for label in (0, 1)])
    class_neutral = class_mean.mean(axis=0)
    templates = np.concatenate((class_neutral[None], class_mean), axis=0)
    common_valid = correlations(valid, templates)[:, 0]
    timing_scale = calibrate_prior(common_valid)
    waveform_model = logistic(train[0], train_y)
    standardizer, fitted = waveform_model.steps[0][1], waveform_model.steps[1][1]
    directions = (fitted.coef_[0] / standardizer.scale_).reshape(-1, BINS)
    raw_waveform_coefficient = directions * scale[0]

    def derived(x):
        k = correlations(x, templates)
        potential = k[:, 0] * timing_scale
        posterior = np.exp(potential - logsumexp(potential, axis=-1, keepdims=True))
        waveform_logit = correlations(x, raw_waveform_coefficient[None])[:, 0]
        class_log_marginal = logsumexp(k[:, 1:] * timing_scale, axis=-1)
        true_alignment = (posterior * waveform_logit).sum(axis=-1)
        max_alignment = waveform_logit[np.arange(len(x)), potential.argmax(axis=-1)]
        potential_strength = posterior.max(axis=-1)
        evidence = np.column_stack((true_alignment, max_alignment,
                                    class_log_marginal[:, 1] - class_log_marginal[:, 0]))
        return evidence, potential.argmax(axis=-1), potential_strength

    cal_evidence, _, _ = derived(valid)
    test_evidence, recovered, strength = derived(evaluate)
    rng = np.random.default_rng(456201)
    shifts = rng.integers(0, BINS, size=len(evaluate))
    warped = np.take_along_axis(evaluate, (np.arange(BINS)[None, None, :] + shifts[:, None, None]) % BINS, axis=-1)
    checked_evidence, recovered_shift, _ = derived(warped)
    np.testing.assert_allclose(checked_evidence, test_evidence, atol=1e-9, rtol=1e-7)
    np.testing.assert_array_equal((recovered_shift + shifts) % BINS, recovered)
    views = dict(
        learned_clock=(cal_evidence, test_evidence),
        spectral=(cal[1], test[1]),
        spectral_and_clock=(np.column_stack((cal[1], cal_evidence)), np.column_stack((test[1], test_evidence))),
    )
    rows = []
    for name, (x0, x1) in views.items():
        model = logistic(x0, cal_y)
        score = model.decision_function(x1)
        for group in np.unique(groups):
            select = groups == group
            labels = test_y[select]
            logits = score[select]
            char = np.nan
            if p300:
                targets = labels.reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                acc = logits.reshape(-1, 15, 2, 6).sum(axis=1).argmax(axis=-1) == targets
                char = acc.all(axis=-1).mean()
            rows.append(dict(group=group, method=name, auc=roc_auc_score(labels, logits), char_acc=char,
                             clock_at_zero=np.mean(recovered[select] == 0), confidence=np.mean(strength[select])))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    args = parser.parse_args()
    completed = []
    for task, views, labels, groups in data_splits(args.dataset):
        result = pair(*views, *labels, groups, args.dataset == 'p300')
        print(task, result.groupby('method').mean(numeric_only=True).round(4).to_string(), flush=True)
        completed.append(result.assign(task=task))
    pd.concat(completed, ignore_index=True).to_csv(OUT / f'clock_recovery_{args.dataset}.csv', index=False)


if __name__ == '__main__':
    main()
