"""Subject-disjoint fixed-size and fixed-FPR audit of moderate MCD timing coupling."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from association_followup import OUTPUT, fit_wave, make_trials, shape_logits
from evaluate_eeg import load_arrays, logistic
from joint_clock_prior import PRIORS, conditional_templates
from time_regions import nested_subject_splits


SIZES = (20, 40, 80, 120)
POOLED_SIZES = (120, 240, 360)
ALPHA = .05
REPEATS = 48
CONDITIONS = ('independent', 'reversed')


class Simplex:
    """Exact constrained quadratic minimum, evaluating the affine minimum on each face."""

    def __init__(self, gram):
        self.faces = []
        for size in range(1, gram.shape[-1] + 1):
            for keys in combinations(range(gram.shape[-1]), size):
                idx = np.asarray(keys)
                local = gram[:, idx[:, None], idx]
                inv = np.linalg.inv(local)
                self.faces.append((idx, local, inv, inv.sum(axis=-1), inv.sum(axis=(-1, -2))))

    def minimize(self, projection):
        best = np.full(projection.shape[:2], np.inf)
        for ix, gram, inverse, row_sum, total in self.faces:
            q = projection[..., ix]
            z = np.einsum('bpi,pij->bpj', q, inverse)
            relative = (z.sum(axis=-1) - 1) / total
            weight = z - relative[..., None] * row_sum
            residual = np.einsum('bpi,pij,bpj->bp', weight, gram, weight) - 2 * (weight*q).sum(axis=-1)
            best = np.minimum(best, np.where(np.min(weight, axis=-1) >= -1e-10, residual, np.inf))
        return best.min(axis=-1)


class Detectors:
    def __init__(self, waveform, labels):
        self.scale = waveform.std(axis=(0, 1), keepdims=True).clip(.03)
        x = (waveform / self.scale).astype(np.float64)
        centers = conditional_templates(x, labels)
        self.alt = centers.reshape(1, 6, -1)
        self.null = centers[0] + PRIORS[:, None, None] * (centers[1] - centers[0])
        agram = self.alt @ self.alt.transpose(0, 2, 1)
        ngram = self.null @ self.null.transpose(0, 2, 1)
        ridge = np.maximum(np.trace(ngram, axis1=-2, axis2=-1) * .0001, 1e-10)
        self.free = Simplex(agram + np.eye(6) * 1e-8)
        self.independent = Simplex(ngram + ridge[:, None, None] * np.eye(3))
        rng = np.random.default_rng(32628)
        by_label = [np.flatnonzero(labels == label) for label in (0, 1)]
        count = min(map(len, by_label))
        sample = np.concatenate([rng.choice(idx, count, replace=False) for idx in by_label])
        design = waveform[sample].reshape(len(sample)*3, -1).astype(np.float32)
        z = (labels[sample, None]*3 + np.arange(3)[None, :]).ravel()
        self.classifier = make_pipeline(StandardScaler(), LogisticRegression(C=.025, solver='lbfgs', max_iter=180))
        self.classifier.fit(design, z)

    def distributions(self, waveform):
        shape = waveform.shape
        return self.classifier.predict_proba(waveform.reshape(-1, shape[-1])).reshape(*shape[:2], 6)

    def residual_score(self, observed):
        projections = lambda x: np.einsum('bd,pkd->bpk', observed, x, optimize=True)
        improvement = self.independent.minimize(projections(self.null)) - self.free.minimize(projections(self.alt))
        return np.maximum(improvement, 0) / np.maximum(np.einsum('bi,bi->b', observed, observed), 1e-12)


def em_score_batch(probabilities):
    prior = np.full((len(probabilities), 6), 1 / 6)
    n = probabilities.shape[1]
    for _ in range(130):
        posterior = probabilities * prior[:, None, :]
        posterior /= posterior.sum(axis=-1, keepdims=True)
        updated = (.1 + posterior.sum(axis=1)) / (n + .6)
        if np.max(np.abs(updated - prior)) < 3e-6:
            prior = updated
            break
        prior = updated
    joint = prior.reshape(-1, 2, 3)
    product = joint.sum(axis=1, keepdims=True) * joint.sum(axis=2, keepdims=True)
    return np.abs(joint - product).sum(axis=(1, 2)) / 2


def make_counts(n, orientation):
    # The analysis sizes are multiples of 20, so p(y), p(lag), and coupling are exact.
    assert n % 10 == 0
    return np.asarray([[4 - 2*orientation, 2, 4 + 2*orientation],
                       [4 + 2*orientation, 2, 4 - 2*orientation]]) * (n//10)


def schedule(y, groups, size, repetitions, seed, cohort_width=1):
    if cohort_width > 1:
        return pooled_schedule(y, groups, size, repetitions, seed, cohort_width)
    n = size // 2
    group_list, draw_list, selected, assigned = [], [], [], []
    default = (0, -1, 1)
    slots = [np.stack([np.repeat(np.arange(3), counts) for counts in make_counts(n, sign)]) for sign in default]
    for group in np.unique(groups):
        available = [np.flatnonzero((groups == group) & (y == c)) for c in (0, 1)]
        assert min(map(len, available)) >= n
        for rep in range(repetitions):
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(group), rep]))
            indexes = np.stack([rng.permutation(idx)[:n] for idx in available])
            assert np.unique(indexes).size == size
            order = np.stack([rng.permutation(n) for _ in range(2)])
            selected.append(indexes.reshape(-1))
            assigned.append(np.stack([np.take_along_axis(arr, order, axis=-1).ravel() for arr in slots]))
            group_list.append(group)
            draw_list.append(rep)
    return np.asarray(group_list), np.asarray(draw_list), np.asarray(selected), np.asarray(assigned)


def pooled_schedule(y, groups, size, repetitions, seed, width):
    group, draw, selected, assigned = schedule(y, groups, size//width, repetitions, seed)
    units = np.random.default_rng(371020).permutation(np.unique(group))
    cohorts = units[:len(units)//width*width].reshape(-1, width)
    index, lag, labels = [], [], []
    for i, cohort in enumerate(cohorts):
        inside = [np.flatnonzero(group == unit) for unit in cohort]
        a = selected[inside].reshape(width, repetitions, 2, -1).transpose(1, 2, 0, 3).reshape(repetitions, size)
        b = assigned[inside].reshape(width, repetitions, 3, 2, -1).transpose(1, 2, 3, 0, 4).reshape(repetitions, 3, size)
        assert np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0)
        index.append(a)
        lag.append(b)
        labels.extend([i] * repetitions)
    return np.asarray(labels), np.tile(np.arange(repetitions), len(cohorts)), np.concatenate(index), np.concatenate(lag)


def batch_features(wave, index, lag):
    x = wave[index, lag]
    return np.column_stack((x.mean(axis=1), np.log(np.maximum(x.var(axis=1), 1e-6))))


def supervised_environment(wave, labels, units, size, seed, cohort_width):
    _, _, idx, lags = schedule(labels, units, size, 20, seed, cohort_width)
    features = np.concatenate([batch_features(wave, idx, lags[:, i]) for i in range(2)])
    return logistic(features, np.repeat(np.arange(2), len(idx)))


def assess(trials, wave, probabilities, fitted, size, seed, *, calibration, environment, cohort_width, predictors=None):
    group, draw, index, lags = schedule(trials.y, trials.block, size, REPEATS, seed, cohort_width)
    batches = []
    batch_labels = trials.y[index]
    if not calibration:
        baseline_auc = {name: batch_auc(value[index, lags[:, 2]], batch_labels) for name, value in predictors.items()}
    for position, condition in enumerate(CONDITIONS[:1] if calibration else CONDITIONS):
        lag = lags[:, position]
        means = []
        em = []
        for first in range(0, len(index), 128):
            selected, sl = index[first:first + 128], lag[first:first + 128]
            means.append(wave[selected, sl].mean(axis=1, dtype=np.float64))
            em.append(em_score_batch(probabilities[selected, sl]))
        values = {'residual': fitted.residual_score(np.concatenate(means)), 'joint_em': np.concatenate(em)}
        if environment is not None:
            values['environment_classifier'] = environment.decision_function(batch_features(wave, index, lag))
        for method, score in values.items():
            records = pd.DataFrame(dict(group=group, draw=draw, size=size, condition=condition, detector=method,
                                        score=score))
            if not calibration:
                for name, logits in predictors.items():
                    auc = batch_auc(logits[index, lag], batch_labels)
                    records[f'{name}_reference_auc'] = baseline_auc[name]
                    records[f'{name}_observed_auc'] = auc
                    records[f'{name}_drop'] = baseline_auc[name] - auc
            batches.append(records)
    return pd.concat(batches, ignore_index=True)


def batch_auc(projected, labels):
    n = labels.shape[1] // 2
    assert (labels[:, :n] == 0).all() and (labels[:, n:] == 1).all()
    pair = projected[:, n:, None] - projected[:, None, :n]
    return (pair > 0).mean(axis=(1, 2)) + .5*(pair == 0).mean(axis=(1, 2))


def moderate_plus(train):
    slots = np.empty(len(train.y), dtype=int)
    for u in np.unique(train.block):
        rand = np.random.default_rng(np.random.SeedSequence([513217, int(u)]))
        for label in (0, 1):
            idx = np.flatnonzero((train.block == u) & (train.y == label))
            fractions = np.array([.2, .2, .6]) if label == 0 else np.array([.6, .2, .2])
            counts = np.round(len(idx) * fractions).astype(int)
            counts[1] += len(idx) - counts.sum()
            slots[idx] = rand.permutation(np.repeat(np.arange(3), counts))
    return train.wave[np.arange(len(train.y)), slots]


def threshold_at_five_percent(scores):
    rank = int(np.ceil((len(scores)+1) * (1-ALPHA)))
    return np.sort(scores)[rank-1] if rank <= len(scores) else np.inf


def run(diagnostic, pooled):
    data = load_arrays('contiguous_mcd', {'wave', 'y', 'group'})
    ids = data['group']
    calibrations, all_result = [], []
    for i, (fit, cal, test) in enumerate(nested_subject_splits(ids, 'mcd')):
        assert all(not np.intersect1d(ids[a], ids[b]).size for a, b in ((fit, cal), (fit, test), (cal, test)))
        train, calibration, heldout = [make_trials(data, mask, 'contiguous') for mask in (fit, cal, test)]
        train, calibration, heldout = [flatten(trials) for trials in (train, calibration, heldout)]
        fitted = Detectors(train.wave, train.y)
        probabilities = [fitted.distributions(trials.wave) for trials in (calibration, heldout)]
        scaled = [trials.wave / fitted.scale for trials in (train, calibration, heldout)]
        shaped_train = make_trials(data, fit, 'contiguous')
        shaped_heldout = make_trials(data, test, 'contiguous')
        timed = fit_wave(moderate_plus(shaped_train), train.y, shaped_heldout.wave, 'logistic', 55510 + i)
        predictors = {'waveform': timed, 'covariance': shape_logits(shaped_train, shaped_heldout)}
        width = 3 if pooled else 1
        for size in POOLED_SIZES if pooled else SIZES:
            model = supervised_environment(scaled[0], train.y, train.block, size, seed=36430 + i, cohort_width=width) if diagnostic else None
            thresholds = assess(calibration, scaled[1], probabilities[0], fitted, size, seed=77700+i,
                                calibration=True, environment=model, cohort_width=width)
            metrics = assess(heldout, scaled[2], probabilities[1], fitted, size, seed=99900+i, calibration=False,
                             environment=model, predictors=predictors, cohort_width=width)
            cutoffs = thresholds.groupby('detector').score.apply(threshold_at_five_percent)
            metrics['threshold'] = metrics.detector.map(cutoffs)
            metrics['alarm'] = metrics.score > metrics.threshold
            all_result.append(metrics.assign(fold=i))
            calibrations.append(thresholds.assign(fold=i))
        print('audit fold', i, 'done', flush=True)
    return pd.concat(all_result, ignore_index=True), pd.concat(calibrations, ignore_index=True)


def flatten(trials):
    trials.wave = trials.wave.reshape(*trials.wave.shape[:2], -1).astype(np.float32)
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--pooled', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    data, calibration = run(args.diagnostic, args.pooled)
    suffix = ('_pooled' if args.pooled else '') + ('_diagnostic' if args.diagnostic else '')
    data.to_csv(OUTPUT/f'audit_power_batches{suffix}.csv', index=False)
    calibration.to_csv(OUTPUT/f'audit_calibration_null{suffix}.csv', index=False)
    print(data.groupby(['size','detector','condition']).alarm.mean().round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
