"""Test whether unlabeled EEG can separate timing drift from class-prevalence drift."""

import argparse

import numpy as np
import pandas as pd

from evaluate_eeg import logistic
from prepare_eeg import OUT
from summarize_evidence import paired_interval
from unlabeled_clock import experiments, roll_batch


OFFSETS = (-2, 0, 2)
PRIORS = np.linspace(0, 1, 101)
LAWS = {
    'aligned': (0., 1., 0.),
    'left_heavy': (.70, .20, .10),
    'right_heavy': (.10, .20, .70),
    'symmetric': (.35, .30, .35),
}


def conditional_templates(x, y):
    return np.stack([x[y == label].mean(axis=0) for label in (0, 1)])


def weighted_simplex(templates, observation):
    """Solve three-component constrained least squares over all simplex faces."""
    n = templates.shape[0]
    residual = templates - observation[None, None, :]
    gram = np.einsum('pid,pjd->pij', residual, residual)
    ridge = np.maximum(np.einsum('pid,pid->p', templates, templates) * .0001, 1e-10)
    gram += np.eye(3)[None] * ridge[:, None, None]
    vertices = np.broadcast_to(np.eye(3), (n, 3, 3))
    candidates = [vertices[:, i] for i in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        fitted = ((gram[:, b, b] - gram[:, a, b]) /
                  np.maximum(gram[:, a, a] + gram[:, b, b] - 2 * gram[:, a, b], 1e-12)).clip(0, 1)
        candidates.append(vertices[:, a] * fitted[:, None] + vertices[:, b] * (1 - fitted[:, None]))
    affine = np.linalg.solve(gram, np.ones((n, 3, 1))).squeeze(-1)
    affine /= affine.sum(axis=-1, keepdims=True)
    candidates.append(np.where((affine >= 0).all(axis=-1, keepdims=True), affine, vertices[:, 0]))
    candidate = np.stack(candidates, axis=1)
    objectives = np.einsum('pki,pij,pkj->pk', candidate, gram, candidate)
    chosen = objectives.argmin(axis=-1)
    return candidate[np.arange(n), chosen], objectives[np.arange(n), chosen]


class JointEstimator:
    def __init__(self, waveform, static, labels):
        self.source_prevalence = float(labels.mean())
        centered = waveform - waveform.mean(axis=-1, keepdims=True)
        self.scale = np.sqrt(np.mean(centered**2, axis=(0, 2), keepdims=True)).clip(.03)
        centered = (centered / self.scale).astype(np.float64)
        self.class_rows = conditional_templates(centered, labels)
        self.end_to_end = logistic(static, labels)
        static_examples = self.end_to_end.decision_function(static)
        self.static_class = conditional_templates(static_examples, labels)
        class_at_pi = self.mean(PRIORS)
        self.wave_templates = self.offset_templates(class_at_pi)
        frequency_rows = np.fft.rfft(class_at_pi, axis=-1)[..., 1:]
        norma = np.sum(np.abs(frequency_rows)**2, axis=1, keepdims=True)
        self.direction_rows = frequency_rows / np.sqrt(np.maximum(norma, 1e-16))

    def mean(self, prior):
        prior = np.asarray(prior)
        return self.class_rows[0] + prior[..., None, None] * (self.class_rows[1] - self.class_rows[0])

    def offset_templates(self, center):
        center = center if center.ndim == 3 else center[None]
        return np.stack([np.roll(center, offset, axis=-1).reshape(len(center), -1) for offset in OFFSETS], axis=1)

    def clock(self, prior, observed):
        return weighted_simplex(self.offset_templates(self.mean(prior)), observed.ravel())[0][0]

    def estimate(self, waveform, static, oracle):
        wave = waveform - waveform.mean(axis=-1, keepdims=True)
        observed = np.mean(wave / self.scale, axis=0, dtype=np.float64)
        spec = np.fft.rfft(observed, axis=-1)[..., 1:]
        directional_match = np.abs(np.einsum('pcf,cf->pf', self.direction_rows.conj(), spec)) ** 2
        direction_loss = -directional_match.sum(axis=-1)
        projective = PRIORS[direction_loss.argmin()]
        static_z = self.end_to_end.decision_function(static).mean()
        spectral_pi = np.clip((static_z - self.static_class[0]) / max(self.static_class[1] - self.static_class[0], 1e-10), 0, 1)
        weights, costs = weighted_simplex(self.wave_templates, observed.ravel())
        simultaneous = costs.argmin()
        return {
            'fixed_prevalence': (self.source_prevalence, self.clock(self.source_prevalence, observed)),
            'spectral_prevalence': (spectral_pi, self.clock(spectral_pi, observed)),
            'projective_prevalence': (projective, self.clock(projective, observed)),
            'joint_waveform': (PRIORS[simultaneous], weights[simultaneous]),
            'oracle_prevalence': (oracle, self.clock(oracle, observed)),
        }


def simulate(source, test, groups, seed):
    waveform, static, labels = source
    test_wave, test_static, test_y = test
    estimator = JointEstimator(waveform, static, labels)
    rng = np.random.default_rng(seed)
    units = rng.permutation(np.unique(groups))
    cohorts = np.array_split(units, max(2, len(units) // 3))
    rows = []
    for cohort_number, participants in enumerate(cohorts):
        cohort = np.isin(groups, participants)
        class_ids = {c: np.flatnonzero(cohort & (test_y == c)) for c in (0, 1)}
        if min(map(len, class_ids.values())) < 10:
            continue
        n = min(1280, int(cohort.sum()))
        for true_prior in sorted(set((.2, .5, .8, estimator.source_prevalence))):
            for draw in range(6):
                positive = round(n * true_prior)
                selected = np.concatenate([rng.choice(class_ids[c], count, replace=count > len(class_ids[c]))
                                           for c, count in [(0, n - positive), (1, positive)]])
                actual = positive / n
                for clock, probabilities in LAWS.items():
                    truth = np.asarray(probabilities)
                    shift = rng.choice(OFFSETS, size=n, p=truth)
                    shifted = roll_batch(test_wave[selected], shift)
                    paired = estimator.estimate(shifted, test_static[selected], actual)
                    for method, (given_prior, predicted) in paired.items():
                        rows.append(dict(cohort=cohort_number, target_prior=actual, draw=draw, clock=clock,
                                         method=method, prevalence_error=abs(given_prior - actual),
                                         clock_error=np.abs(predicted - truth).sum() / 2,
                                         pi_estimated=given_prior, p_early=predicted[0], p_center=predicted[1], p_late=predicted[2]))
    return pd.DataFrame(rows)


def compare(frame):
    for mode, selected in [('all', frame), ('aligned', frame[frame.clock == 'aligned'])]:
        data = selected.groupby(['fold', 'cohort', 'method'])[['clock_error', 'prevalence_error']].mean().unstack()
        print(mode, data.mean().unstack(0).round(4).to_string(), flush=True)
        for method in ('spectral_prevalence', 'projective_prevalence', 'joint_waveform'):
            improvement = (data['clock_error']['fixed_prevalence'] - data['clock_error'][method]).to_numpy()
            print(mode, method, 'clock TV gain', round(improvement.mean(), 5),
                  '95% CI', paired_interval([improvement]).round(5), 'units', len(improvement), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    parts = []
    for task, fold, train, heldout, groups in experiments(args.dataset, args.nested):
        result = simulate(train, heldout, groups, 270120 + fold)
        parts.append(result.assign(task=task, fold=fold))
        print(task, fold, 'joint shift completed', flush=True)
    frame = pd.concat(parts, ignore_index=True)
    frame.to_csv(OUT / f'joint_clock_prior_{args.dataset}.csv', index=False)
    for task, part in frame.groupby('task'):
        print(task, flush=True)
        compare(part)


if __name__ == '__main__':
    main()
