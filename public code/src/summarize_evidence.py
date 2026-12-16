"""Report paired cluster-bootstrap results without treating flashes as independent."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prepare_eeg import OUT


VIEWS = {
    'aligned': ('aligned', 'original'),
    'shifted': ('aligned', 'shifted'),
    'phase_rand': ('aligned', 'scrambled'),
    'jitter': ('aligned', 'jitter'),
    'shift_retrain': ('retrained_shift', 'shifted'),
    'phase_retrain': ('retrained_phase', 'scrambled'),
    'early': ('early', 'early'),
    'late': ('late', 'late'),
    'late_power': ('late_power', 'late_psd'),
    'spectral': ('static', 'static'),
    'shape': ('shape', 'shape'),
    'scrambled_shape': ('shape', 'shape_scrambled'),
    'spectral_shape': ('static_shape', 'static+shape'),
}
COMPARISONS = (
    ('aligned', 'shifted'), ('aligned', 'phase_rand'), ('aligned', 'jitter'),
    ('early', 'late'), ('shape', 'scrambled_shape'), ('spectral_shape', 'spectral'),
)


def paired_interval(folds, seed=4112):
    rng = np.random.default_rng(seed)
    means = np.stack([rng.choice(group, (10000, len(group)), replace=True).mean(axis=-1) for group in folds]).mean(axis=0)
    return np.quantile(means, (.025, .975))


def statistics(frame, p300):
    out = {}
    for label, (method, view) in VIEWS.items():
        data = frame[(frame.method == method) & (frame.test == view)]
        measurements = []
        for group, block in data.groupby('cluster'):
            auc = roc_auc_score(block.target, block.score)
            char = np.nan
            if p300:
                targets = block.target.to_numpy().reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                scores = block.score.to_numpy().reshape(-1, 15, 2, 6).sum(axis=1)
                char = (scores.argmax(axis=-1) == targets).all(axis=-1).mean()
            measurements.append((group, auc, char))
        out[label] = pd.DataFrame(measurements, columns=['cluster', 'auc', 'character_accuracy']).set_index('cluster')
    return out


def main():
    rows = []
    for dataset, units in [('mcd', ['stage']), ('physio', ['imagery', 'execution']), ('p300', ['A', 'B'])]:
        results = {}
        for unit in units:
            path = OUT / f'timing_{dataset}_{unit}_confirmation.csv'
            if not path.exists():
                continue
            data = statistics(pd.read_csv(path), dataset == 'p300')
            results[unit] = data
        if len(results) != len(units):
            print(dataset, 'awaiting completion of all outcomes', flush=True)
            continue
        outcomes = list(results.items())
        if dataset == 'p300':
            outcomes.append(('both', None))
        for name, vals in outcomes:
            data_parts = list(results.values()) if vals is None else [vals]
            for a, b in COMPARISONS:
                for metric in (['auc', 'character_accuracy'] if dataset == 'p300' else ['auc']):
                    paired = [(data[a][metric] - data[b][metric]).to_numpy() for data in data_parts]
                    low, high = paired_interval(paired)
                    rows.append(dict(dataset=dataset, task=name, comparison=a+'__'+b, metric=metric,
                                     value_a=np.mean([data[a][metric].mean() for data in data_parts]),
                                     value_b=np.mean([data[b][metric].mean() for data in data_parts]),
                                     difference=np.mean([x.mean() for x in paired]), lower=low, upper=high,
                                     units=sum(len(x) for x in paired)))
    summaries = pd.DataFrame(rows)
    summaries.to_csv(OUT / 'paired_confirmation_summary.csv', index=False)
    print(summaries.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
