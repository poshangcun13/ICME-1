"""Check cue-related decoding and a balanced-cue task in PhysioNet EEGMMIDB."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from contiguous_clock import compare, source_target
from evaluate_eeg import load_arrays, logistic, participant_split
from prepare_eeg import DATA, OUT
from summarize_evidence import paired_interval


def region_models():
    import mne

    raw = mne.io.read_raw_edf(DATA/'PhysionetMI'/'eegmmidb'/'S001'/'S001R04.edf', preload=False, verbose='ERROR')
    names = [name.strip('.').upper() for name in raw.ch_names]
    channels = {
        'front': ['FP1', 'FPZ', 'FP2', 'AF7', 'AF8', 'F7', 'F8', 'F5', 'F6'],
        'motor': ['FC3', 'FCZ', 'FC4', 'C3', 'CZ', 'C4', 'CP3', 'CPZ', 'CP4'],
        'posterior': ['PO3', 'POZ', 'PO4', 'P3', 'PZ', 'P4', 'O1', 'OZ', 'O2'],
        'all': names,
    }
    data = load_arrays('regions_physio', {'ordered', 'exact_shift', 'y', 'group', 'run'})
    signals = {v: data[v].reshape(len(data['y']), 5, 64, 5) for v in ('ordered', 'exact_shift')}
    fit, val, _, confirm = participant_split(data['group'], stage=False)
    task = np.isin(data['run'], [4, 8, 12])
    train_mask, test_mask = (fit | val) & task, confirm & task
    labels = data['y'][test_mask]
    groups = data['group'][test_mask]
    rows = []
    for area, selection in channels.items():
        cols = [names.index(ch) for ch in selection]
        for region in range(5):
            fit = signals['ordered'][:, region][:, cols].reshape(len(task), -1)
            model = logistic(fit[train_mask], data['y'][train_mask])
            for method, value in signals.items():
                feature = value[:, region][:, cols].reshape(len(task), -1)
                logits = model.decision_function(feature[test_mask])
                for group in np.unique(groups):
                    by_group = groups == group
                    rows.append(dict(group=group, region=region, channels=area, transform=method,
                                     auc=roc_auc_score(labels[by_group], logits[by_group])))
    report = pd.DataFrame(rows)
    report.to_csv(OUT/'physio_cue_channel_controls.csv', index=False)
    print(report.groupby(['channels', 'region', 'transform']).auc.mean().unstack().round(4).to_string(), flush=True)


def balanced_visual_cue():
    data = load_arrays('contiguous_physio', {'y', 'wave', 'bands', 'run', 'group'})
    left_or_right = data['y'].copy()
    data['y'] = np.isin(data['run'], (4, 8, 12)).astype(int)
    fit, validation, _, heldout = participant_split(data['group'], stage=False)
    rows = []
    for cue in (0, 1):
        match = left_or_right == cue
        train_mask = (fit | validation) & match
        test_mask = heldout & match
        result = compare(source_target(data, train_mask), source_target(data, test_mask), data['group'][test_mask], False, 104432 + cue)
        rows.append(result.assign(cue=cue))
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(OUT / 'physio_execution_vs_imagery_same_cue.csv', index=False)
    print(results.groupby(['scenario', 'method']).auc.mean().unstack().round(4).to_string(), flush=True)
    biased = results[results.scenario.isin(['early', 'late', 'mostly_early', 'mostly_late'])]
    by_unit = biased.groupby(['group', 'method']).auc.mean().unstack()
    differences = by_unit.unlabeled_mixture - by_unit.jitter_retrained
    print('Same direction cue. AUROC gain vs jitter retraining', differences.mean(), paired_interval([differences.to_numpy()]), flush=True)


if __name__ == '__main__':
    region_models()
    balanced_visual_cue()
