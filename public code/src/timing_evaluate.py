"""Compare trigger alignment, time-origin invariant signal shape, and second-order features."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import OUT


FEATURES = ('original', 'shifted', 'scrambled', 'jitter', 'early', 'late', 'static', 'late_psd', 'shape', 'shape_scrambled')
PROTOCOLS = (
    ('aligned', ('original',), (('original',), ('jitter',), ('shifted',), ('scrambled',))),
    ('retrained_shift', ('shifted',), (('shifted',),)),
    ('retrained_phase', ('scrambled',), (('scrambled',),)),
    ('early', ('early',), (('early',),)),
    ('late', ('late',), (('late',),)),
    ('late_power', ('late_psd',), (('late_psd',),)),
    ('static', ('static',), (('static',),)),
    ('shape', ('shape',), (('shape',), ('shape_scrambled',))),
    ('static_shape', ('static', 'shape'), (('static', 'shape'), ('static', 'shape_scrambled'))),
    ('static_phase_retrained', ('static', 'shape_scrambled'), (('static', 'shape_scrambled'),)),
    ('aligned_static', ('original', 'static'), (('original', 'static'), ('jitter', 'static'), ('shifted', 'static'))),
    ('jitter_static', ('jitter', 'static'), (('original', 'static'), ('jitter', 'static'), ('shifted', 'static'))),
)


def features(data, mask, names):
    values = [data[name][mask] for name in names]
    if len(values) == 1:
        return values[0]
    return np.concatenate(values, axis=-1)


def scores(dataset, mode, phase):
    p300 = dataset == 'p300'
    keys = {'y', 'group', *FEATURES, 'offset' if p300 else 'run'}
    source = load_arrays('timing_p300_train' if p300 else f'timing_{dataset}', keys)
    target = load_arrays('timing_p300_test', keys) if p300 and phase == 'confirmation' else source
    if p300:
        fit = (source['group'] == mode) & (source['offset'] < 70)
        valid = (target['group'] == mode) & ((target['offset'] >= 70) | (phase == 'confirmation'))
        train_y = np.repeat(source['y'][fit, None, :], 15, axis=1).ravel()
        test_y = np.repeat(target['y'][valid, None, :], 15, axis=1).ravel()
        cluster = np.repeat(target['offset'][valid] // 5, 180)
        trial_index = np.repeat(target['offset'][valid], 180)
    else:
        fit_outer, val, dev, holdout = participant_split(source['group'], dataset == 'mcd')
        task = np.ones(len(fit_outer), bool) if dataset == 'mcd' else np.isin(source['run'], mode)
        fit = (fit_outer | val) & task
        valid = (dev if phase == 'development' else holdout) & task
        train_y, test_y = source['y'][fit], target['y'][valid]
        cluster = target['group'][valid]
        trial_index = np.flatnonzero(valid)
    print('training examples', len(train_y), 'evaluation examples', len(test_y), 'evaluation clusters', len(np.unique(cluster)), flush=True)
    rows = []
    for method, train, tests in PROTOCOLS:
        x_train = features(source, fit, train)
        fit_model = logistic(x_train.reshape(-1, x_train.shape[-1]), train_y)
        for test in tests:
            x_test = features(target, valid, test)
            logit = fit_model.decision_function(x_test.reshape(-1, x_test.shape[-1]))
            char_accuracy = np.nan
            if p300:
                char_logits = logit.reshape(-1, 15, 2, 6).sum(axis=1)
                char_y = test_y.reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                char_accuracy = (char_logits.argmax(axis=-1) == char_y).all(axis=-1).mean()
            macro_auc = roc_auc_score(test_y, logit) if p300 else np.mean([
                roc_auc_score(test_y[cluster == g], logit[cluster == g]) for g in np.unique(cluster)
            ])
            print(method, '->', '+'.join(test), 'AUC', round(float(macro_auc), 4), 'character accuracy',
                  round(float(char_accuracy), 4), flush=True)
            rows.append(pd.DataFrame(dict(method=method, test='+'.join(test), cluster=cluster,
                                          trial=trial_index, target=test_y, score=logit)))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'p300', 'physio'])
    parser.add_argument('phase', choices=['development', 'confirmation'])
    args = parser.parse_args()
    options = {'mcd': [('stage', None)], 'physio': [('imagery', (4, 8, 12)), ('execution', (3, 7, 11))],
               'p300': [('A', 'A'), ('B', 'B')]}
    for label, mode in options[args.dataset]:
        print(args.dataset, label, args.phase, flush=True)
        frame = scores(args.dataset, mode, args.phase)
        frame.to_csv(OUT / f'timing_{args.dataset}_{label}_{args.phase}.csv', index=False)


if __name__ == '__main__':
    main()
