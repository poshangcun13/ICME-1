"""Verify alignment dependence in equal-duration subwindows and nested subject splits."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import OUT, collect, mcd_nback, mcd_stage, p300, physio, waveform
from summarize_evidence import paired_interval


REGIONS = 5
VIEWS = ('ordered', 'exact_shift')


def equal_regions(x, fs, rng):
    width = x.shape[-1] // REGIONS
    warped = {view: [] for view in VIEWS}
    for slot in range(REGIONS):
        clip = x[..., slot * width:(slot + 1) * width]
        clip = clip - clip.mean(axis=-1, keepdims=True)
        offsets = rng.integers(0, width, size=len(clip))
        indices = (np.arange(width)[None, None, :] + offsets[:, None, None]) % width
        warped['ordered'].append(waveform(clip, 5))
        warped['exact_shift'].append(waveform(np.take_along_axis(clip, indices, axis=-1), 5))
    return {name: np.column_stack(parts) for name, parts in warped.items()}


def nested_subject_splits(groups, project):
    rng = np.random.default_rng(83011)
    strata = np.unique(groups),
    if project == 'mcd':
        strata = tuple(np.unique(groups[(groups >= 100) == hearing]) for hearing in (False, True))
    joined = [np.array_split(rng.permutation(stratum), 5) for stratum in strata]
    folds = [np.concatenate([stratum[i] for stratum in joined]) for i in range(5)]
    for test_fold in range(5):
        validation = (test_fold + 1) % 5
        source = np.concatenate([groups for f, groups in enumerate(folds) if f not in (test_fold, validation)])
        yield np.isin(groups, source), np.isin(groups, folds[validation]), np.isin(groups, folds[test_fold])


def evaluate_regions(fitting, y_fit, validation, y_val, group_val, test, y_test, group_test):
    fitting = fitting.reshape(len(y_fit), REGIONS, -1)
    validation = validation.reshape(len(y_val), REGIONS, -1)
    original, displaced = (view.reshape(len(y_test), REGIONS, -1) for view in test)
    models = []
    performance = []
    for slot in range(REGIONS):
        model = logistic(fitting[:, slot], y_fit)
        models.append(model)
        pred = model.decision_function(validation[:, slot])
        performance.append(np.mean([roc_auc_score(y_val[group_val == unit], pred[group_val == unit])
                                    for unit in np.unique(group_val)]))
    chosen = int(np.argmax(performance))
    out = []
    for slot, model in enumerate(models):
        original_scores = model.decision_function(original[:, slot])
        shifted_scores = model.decision_function(displaced[:, slot])
        for group in np.unique(group_test):
            rows = group_test == group
            out.append(dict(region=slot, chosen=slot == chosen, group=group, val_auc=performance[slot],
                            original=roc_auc_score(y_test[rows], original_scores[rows]),
                            shifted=roc_auc_score(y_test[rows], shifted_scores[rows])))
    return pd.DataFrame(out)


def read_options(dataset):
    if dataset == 'p300':
        keys = {'y', 'group', 'offset', *VIEWS}
        x = load_arrays('regions_p300_train', keys)
        test = load_arrays('regions_p300_test', keys)
        for subject in ('A', 'B'):
            fit = (x['group'] == subject) & (x['offset'] < 55)
            val = (x['group'] == subject) & (x['offset'] >= 55)
            heldout = test['group'] == subject
            fit_y = np.repeat(x['y'][fit, None, :], 15, axis=1).ravel()
            val_y = np.repeat(x['y'][val, None, :], 15, axis=1).ravel()
            y_test = np.repeat(test['y'][heldout, None, :], 15, axis=1).ravel()
            yield subject, 'official', (
                x['ordered'][fit], fit_y, x['ordered'][val], val_y, np.repeat(x['offset'][val] // 5, 180),
                [test[view][heldout] for view in VIEWS], y_test, np.repeat(test['offset'][heldout] // 5, 180),
            )
        return
    data = load_arrays(f'regions_{dataset}', {'y', 'group', 'run', *VIEWS})
    y, ids = data['y'], data['group']
    task_name = 'imagery' if dataset == 'physio' else 'stage' if dataset == 'mcd' else 'load'
    eligible = np.ones(len(y), bool)
    if dataset == 'physio':
        eligible = np.isin(data['run'], (4, 8, 12))
    fit, val, _, confirmation = participant_split(ids, stage=dataset == 'mcd')
    schemes = [('fixed_holdout', (fit, val, confirmation))] if dataset != 'nback' else []
    schemes.extend((f'outer_{i}', masks) for i, masks in enumerate(nested_subject_splits(ids, dataset)))
    for split, masks in schemes:
        fit, val, test = [mask & eligible for mask in masks]
        if dataset == 'nback':
            fit &= data['run'] == 1
            val &= data['run'] == 1
            test &= data['run'] == 2
        yield task_name, split, (data['ordered'][fit], y[fit], data['ordered'][val], y[val], ids[val],
                                 [data[view][test] for view in VIEWS], y[test], ids[test])


def run_evaluation(dataset):
    results = []
    for name, split, source in read_options(dataset):
        result = evaluate_regions(*source)
        results.append(result.assign(task=name, split=split))
        selected = result[result.chosen]
        print(name, split, 'window', selected.region.unique(), 'AUROCs',
              selected[['original', 'shifted']].mean().round(4).to_dict(), flush=True)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(OUT / f'regions_results_{dataset}.csv', index=False)
    selected = results[results.chosen].copy()
    selected['analysis'] = np.where(selected.split.str.startswith('outer_'), 'nested_grouped', selected.split)
    for name, group in selected.groupby(['task', 'analysis']):
        drops = (group.original - group.shifted).to_numpy()
        print(name, len(drops), 'mean drop', round(drops.mean(), 4), '95% CI', paired_interval([drops]).round(4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'evaluate'])
    parser.add_argument('dataset', choices=['mcd', 'nback', 'physio', 'p300', 'p300_train', 'p300_test'])
    args = parser.parse_args()
    if args.action == 'evaluate':
        run_evaluation(args.dataset)
        return
    loaders = {'mcd': mcd_stage, 'nback': mcd_nback, 'physio': physio,
               'p300_train': lambda extract: p300('train', extract),
               'p300_test': lambda extract: p300('test', extract)}
    collect(loaders[args.dataset](equal_regions), OUT / f'regions_{args.dataset}.npz')


if __name__ == '__main__':
    main()
