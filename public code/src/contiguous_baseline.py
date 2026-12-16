"""Run covariance-alignment controls on exactly the same EEG crops."""

import argparse

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from contiguous_clock import PROTOCOL, splits
from evaluate_eeg import logistic
from prepare_eeg import OUT
from summarize_evidence import paired_interval


def covariance_transform(x, exponent):
    covariance = np.cov(x, rowvar=False)
    ridge = .1 * np.trace(covariance) / covariance.shape[0]
    values, basis = np.linalg.eigh(covariance + ridge * np.eye(len(covariance)))
    return (basis * np.maximum(values, 1e-8) ** exponent) @ basis.T


def run(source, target, group, seed):
    source_y, source_wave, _ = source
    target_y, target_wave, _ = target
    nominal = source_wave[:, 1]
    pca = PCA(n_components=64, svd_solver='randomized', random_state=43951)
    x = pca.fit_transform(nominal)
    cov_root = covariance_transform(x, .5)
    score_model = logistic(x, source_y)
    rng = np.random.default_rng(seed)
    cohorts = np.array_split(rng.permutation(np.unique(group)), 2)
    out = []
    for scenario, law in PROTOCOL.items():
        slots = rng.choice(3, len(target_y), p=law)
        trial = np.arange(len(target_y))
        observed = pca.transform(target_wave[trial, slots])
        nominal_score = score_model.decision_function(observed)
        for fold, evaluation in enumerate(cohorts):
            adaptation = np.isin(group, cohorts[1 - fold])
            cohort = observed[adaptation]
            centered = observed - cohort.mean(axis=0)
            remapped = centered @ covariance_transform(cohort, -.5) @ cov_root
            coral_score = score_model.decision_function(remapped)
            for name, score in [('pca_nominal', nominal_score), ('pca_coral', coral_score)]:
                for unit in evaluation:
                    sel = group == unit
                    out.append(dict(scenario=scenario, group=unit, method=name,
                                    auc=roc_auc_score(target_y[sel], score[sel])))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    parts = []
    for name, fold, source, target, group in splits(args.dataset, args.nested):
        parts.append(run(source, target, group, seed=560101 + fold).assign(task=name, fold=fold))
        print(name, fold, 'done', flush=True)
    controls = pd.concat(parts, ignore_index=True)
    suffix = '_nested' if args.nested else ''
    controls.to_csv(OUT/f'contiguous_controls_{args.dataset}{suffix}.csv', index=False)
    original = pd.read_csv(OUT/f'contiguous_clock_{args.dataset}{suffix}.csv')
    controls = pd.concat([controls, original], ignore_index=True)
    selected = controls[controls.scenario.isin(['early', 'late', 'mostly_early', 'mostly_late'])]
    for name, cases in selected.groupby('task'):
        values = cases.groupby(['group', 'method']).auc.mean().unstack()
        difference = (values.unlabeled_mixture - values.pca_coral).to_numpy()
        print(name, values.mean().round(4).to_dict(), 'unlabeled minus PCA CORAL',
              round(difference.mean(), 4), paired_interval([difference]).round(4), flush=True)


if __name__ == '__main__':
    main()
