"""Validate clock adaptation on real contiguous crops without circular wraparound."""

import argparse

import numpy as np
import pandas as pd
from scipy import fft
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import OUT, collect, mcd_stage, p300, physio, power, waveform
from summarize_evidence import paired_interval
from time_regions import nested_subject_splits


OFFSETS = (-2, 0, 2)
BINS = 30
PROTOCOL = {
    'aligned': (0, 1, 0),
    'late': (0, 0, 1),
    'early': (1, 0, 0),
    'mostly_late': (.10, .20, .70),
    'mostly_early': (.70, .20, .10),
    'symmetric': (.30, .40, .30),
}


def cut(x, fs, rng):
    step = x.shape[-1] // (BINS + 4)
    width = step * BINS
    time_wave, band_power = [], []
    for offset in OFFSETS:
        start = (2 + offset) * step
        clip = x[..., start:start + width]
        clip = clip - clip.mean(axis=-1, keepdims=True)
        spectrum = fft.rfft(clip, axis=-1)
        time_wave.append(waveform(clip, BINS))
        band_power.append(power(spectrum, width, fs))
    return dict(wave=np.column_stack(time_wave).astype(np.float16),
                bands=np.column_stack(band_power).astype(np.float16))


def source_target(data, mask):
    y = data['y'][mask]
    if y.ndim == 2:
        y = np.repeat(y[:, None], 15, axis=1).ravel()
    modalities = [data[name][mask].reshape(len(y), len(OFFSETS), -1).astype(np.float32) for name in ('wave', 'bands')]
    return y, *modalities


def splits(dataset, nested):
    p300 = dataset == 'p300'
    keys = {'y', 'group', 'wave', 'bands', 'offset' if p300 else 'run'}
    train = load_arrays('contiguous_p300_train' if p300 else f'contiguous_{dataset}', keys)
    if p300:
        test = load_arrays('contiguous_p300_test', keys)
        for name in ('A', 'B'):
            fit = (train['group'] == name) & (train['offset'] < 70)
            heldout = test['group'] == name
            group = np.repeat(test['offset'][heldout] // 5, 180)
            yield name, 0, source_target(train, fit), source_target(test, heldout), group
        return
    ids = train['group']
    eligible = np.ones(len(ids), bool) if dataset == 'mcd' else np.isin(train['run'], (4, 8, 12))
    if nested:
        folds = nested_subject_splits(ids, dataset)
    else:
        fit, validation, _, heldout = participant_split(ids, dataset == 'mcd')
        folds = ((fit, validation, heldout),)
    for fold, (fit, validation, heldout) in enumerate(folds):
        train_mask = (fit | validation) & eligible
        test_mask = heldout & eligible
        yield 'stage' if dataset == 'mcd' else 'imagery', fold, source_target(train, train_mask), source_target(train, test_mask), ids[test_mask]


def estimate_law(source, target):
    templates = source.mean(axis=0)
    target = target.mean(axis=0)
    prior = np.full(len(OFFSETS), 1 / len(OFFSETS))
    delta = templates - templates.mean(axis=0, keepdims=True)
    ridge = max(float(np.sum(delta**2) * .015), 1e-9)
    gram = templates @ templates.T + ridge * np.eye(len(OFFSETS))
    projection = templates @ target + ridge * prior

    def objective(q):
        return q @ gram @ q - 2 * projection @ q, 2 * (gram @ q - projection)

    fit = minimize(objective, prior, jac=True, method='SLSQP', bounds=[(0, 1)] * len(OFFSETS),
                   constraints=[{'type': 'eq', 'fun': lambda q: q.sum() - 1, 'jac': lambda q: np.ones_like(q)}],
                   options={'ftol': 1e-10, 'maxiter': 200})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.maximum(fit.x, 0) / np.maximum(fit.x, 0).sum()


def compare(source, target, group, p300, seed):
    training_y, wave_train, power_train = source
    test_y, wave_test, power_test = target
    wave_scale = np.std(wave_train, axis=(0, 1), keepdims=True).clip(.03)
    wave_train = (wave_train / wave_scale).astype(np.float64)
    wave_test = (wave_test / wave_scale).astype(np.float64)
    classifiers = [logistic(wave_train[:, v], training_y) for v in range(len(OFFSETS))]
    paired_y = np.repeat(training_y, len(OFFSETS))
    augmented = logistic(wave_train.reshape(len(paired_y), -1), paired_y)
    spectral = logistic(power_train.reshape(len(paired_y), -1), paired_y)
    rng = np.random.default_rng(seed)
    cohorts = np.array_split(rng.permutation(np.unique(group)), 2)
    rows = []
    for scenario, law in PROTOCOL.items():
        slots = rng.choice(len(OFFSETS), len(test_y), p=law)
        trials = np.arange(len(test_y))
        observed = wave_test[trials, slots]
        scores = np.stack([model.decision_function(observed) for model in classifiers], axis=-1)
        ordinary = augmented.decision_function(observed)
        invariant = spectral.decision_function(power_test[trials, slots])
        for index, test_units in enumerate(cohorts):
            adaptation = np.isin(group, cohorts[1 - index])
            inferred = estimate_law(wave_train, observed[adaptation])
            methods = {
                'nominal_only': scores[:, 1],
                'uniform_mixture': scores.mean(axis=-1),
                'jitter_retrained': ordinary,
                'spectral_only': invariant,
                'single_offset': scores[:, inferred.argmax()],
                'unlabeled_mixture': scores @ inferred,
                'oracle_mixture': scores @ np.asarray(law),
            }
            for method, score in methods.items():
                for unit in test_units:
                    idx = group == unit
                    labels, logits = test_y[idx], score[idx]
                    char = np.nan
                    if p300:
                        true_char = labels.reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                        selected_char = logits.reshape(-1, 15, 2, 6).sum(axis=1).argmax(axis=-1)
                        char = (selected_char == true_char).all(axis=-1).mean()
                    rows.append(dict(scenario=scenario, method=method, group=unit,
                                     auc=roc_auc_score(labels, logits), character_accuracy=char,
                                     distribution_error=.5 * np.abs(inferred - law).sum()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'evaluate'])
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300', 'p300_train', 'p300_test'])
    parser.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        loaders = {'mcd': mcd_stage, 'physio': physio,
                   'p300_train': lambda extract: p300('train', extract),
                   'p300_test': lambda extract: p300('test', extract)}
        collect(loaders[args.dataset](cut), OUT / f'contiguous_{args.dataset}.npz')
        return
    results = []
    for name, fold, source, target, groups in splits(args.dataset, args.nested):
        frame = compare(source, target, groups, args.dataset == 'p300', 560101 + fold)
        results.append(frame.assign(task=name, fold=fold))
        print(name, fold, 'done', flush=True)
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(OUT / f'contiguous_clock_{args.dataset}{"_nested" if args.nested else ""}.csv', index=False)
    print(combined.groupby(['task', 'scenario', 'method']).auc.mean().unstack().round(4).to_string())
    scopes = {'all': combined, 'biased': combined[combined.scenario.isin(['early', 'late', 'mostly_early', 'mostly_late'])]}
    for scope, results in scopes.items():
        for task, part in results.groupby('task'):
            by_unit = part.groupby(['group', 'method']).auc.mean().unstack()
            for base in ('nominal_only', 'jitter_retrained', 'uniform_mixture', 'single_offset', 'spectral_only'):
                change = (by_unit.unlabeled_mixture - by_unit[base]).to_numpy()
                print(scope, task, base, round(change.mean(), 4), paired_interval([change]).round(4), flush=True)


if __name__ == '__main__':
    main()
