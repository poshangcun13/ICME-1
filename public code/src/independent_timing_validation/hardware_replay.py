"""Extract measured TTL-to-light delays, then replay their quantiles in matched EEG trials."""

import argparse
import io
import sys
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from association_followup import N_DRAWS, Trials, fit_wave, plans
from evaluate_eeg import p300_official_labels
from prepare_eeg import mcd_stage, p300, physio, reduce_trials, waveform
from summarize_evidence import paired_interval
from time_regions import nested_subject_splits


ARCHIVE = ROOT / 'input' / 'timing_megastudy_raw.zip'
CACHE = ROOT / 'cache'
PROFILES = ('within_run', 'across_setup', 'across_setup_tail', 'positive_control')
DATASETS = ('mcd', 'physio', 'p300')


def measured_events():
    from openpyxl import load_workbook

    parts = []
    with ZipFile(ARCHIVE) as archive:
        for member in sorted(archive.namelist()):
            path = Path(member)
            if (len(path.parts) != 4 or path.parts[1] != 'timingTestData'
                    or path.parts[2] not in {'linux', 'macos', 'win10'}
                    or 'desktop' not in path.name.casefold() or path.suffix != '.xlsx'):
                continue
            book = load_workbook(io.BytesIO(archive.read(member)), read_only=True, data_only=True)
            try:
                rows = book.worksheets[0].values
                header = next(rows)
                event_index, time_index = header.index('evt'), header.index('time')
                times = {'TTL1_on': [], 'Opto1_on': []}
                for i, row in enumerate(rows, start=2):
                    if row[event_index] in times:
                        times[row[event_index]].append((i, float(row[time_index])))
            finally:
                book.close()
            ttl, light = (np.array(times[key]) for key in times)
            # Nearest in physical time accommodates an extra Opto event or inverted event order.
            candidates = np.clip(np.searchsorted(light[:, 1], ttl[:, 1])[:, None] + [-1, 0], 0, len(light)-1)
            best = np.abs(light[candidates, 1] - ttl[:, None, 1]).argmin(axis=1)
            chosen = candidates[np.arange(len(ttl)), best]
            lag = (light[chosen, 1] - ttl[:, 1]) * 1000
            keep = np.abs(lag) <= 100
            ttl, chosen, lag = ttl[keep], chosen[keep], lag[keep]
            assert len(ttl) >= 950 and len(np.unique(chosen)) == len(chosen)
            assert np.all(np.diff(ttl[:, 1]) > .2) and np.all(np.diff(chosen) > 0)
            parts.append(pd.DataFrame(dict(platform=path.parts[2], workbook=path.name,
                                           ttl_row=ttl[:, 0].astype(int), opto_row=light[chosen, 0].astype(int),
                                           ttl_seconds=ttl[:, 1], opto_seconds=light[chosen, 1], lag_ms=lag,
                                           ttl_events_total=len(times['TTL1_on']), opto_events_total=len(light))))
    table = pd.concat(parts, ignore_index=True)
    assert table.workbook.nunique() == 14
    table['within_run_ms'] = table.lag_ms - table.groupby('workbook').lag_ms.transform('median')
    table.to_csv(ROOT/'hardware_lag_events.csv', index=False, float_format='%.8f')
    samples = table.groupby(['platform', 'workbook'])
    summary = samples.agg(n=('lag_ms', 'size'), ttl_events=('ttl_events_total', 'first'),
                          opto_events=('opto_events_total', 'first'), min_ms=('lag_ms', 'min'),
                          q05_ms=('lag_ms', lambda x: x.quantile(.05)), median_ms=('lag_ms', 'median'),
                          q95_ms=('lag_ms', lambda x: x.quantile(.95)), max_ms=('lag_ms', 'max'),
                          jitter_sd_ms=('lag_ms', 'std')).reset_index()
    summary.to_csv(ROOT/'hardware_lag_summary.csv', index=False, float_format='%.6f')
    return table


def offsets(table, fs):
    def triplet(x, low, high):
        return np.round(np.quantile(x, [low, .5, high], method='inverted_cdf'), 7)

    calibrated = table.within_run_ms.to_numpy()
    pooled = table.lag_ms.to_numpy()
    nominal = np.median(pooled)
    if fs == 240:
        positive = np.array([-100/3, 0, 100/3])
    else:
        positive = np.array([-220., 0., 220.])
    return dict(within_run=triplet(calibrated, .2, .8), across_setup=triplet(pooled-nominal, .2, .8),
                across_setup_tail=triplet(pooled-nominal, .05, .95), positive_control=positive)


def fractional_crop(x, start, width):
    """Four-point Lagrange interpolation, with exact slicing at sample-aligned starts."""
    if abs(start - round(start)) < 1e-8:
        start = round(start)
    assert start >= 0 and start + width - 1 <= x.shape[-1] - 1
    begin = int(start)
    fraction = start - begin
    if fraction == 0.:
        return x[..., begin:begin+width]
    nodes = np.array([-1, 0, 1, 2])
    indices = begin + np.arange(width)[:, None] + nodes
    weights = []
    for node in nodes:
        others = nodes[nodes != node]
        weights.append(np.prod((fraction-others)/(node-others)))
    return sum(np.float32(weight) * x[..., np.clip(idx, 0, x.shape[-1]-1)]
               for idx, weight in zip(indices.T, weights))


def extractor(table):
    by_rate = {fs: offsets(table, fs) for fs in (100, 240)}

    def extract(x, fs, rng):
        is_p300 = fs == 240
        center, width, bins = (8, 108, 27) if is_p300 else (22, 330, 30)
        expected = by_rate[fs]
        result = {}
        for name, values in expected.items():
            views = []
            for lag in values:
                start = center + fs*lag/1000
                crop = fractional_crop(x, start, width)
                if is_p300:
                    assert start >= -1e-8 and start + width < 126 and start <= 72 < start + width
                    crop = reduce_trials(crop, 240, 120, high=30)
                else:
                    crop = crop - crop.mean(axis=-1, keepdims=True)
                views.append(waveform(crop, bins))
            if values[0] != values[-1]:
                assert np.max(np.abs(views[0] - views[-1])) > 0
            result[name] = np.column_stack(views).astype(np.float32)
        return result

    ramp = np.arange(40)[None, None, :].astype(np.float32)
    np.testing.assert_allclose(fractional_crop(ramp, 5.147, 10).ravel(), 5.147+np.arange(10), atol=2e-6)
    return extract


def cache_groups(name, stream):
    CACHE.mkdir(exist_ok=True)
    metadata = {}
    length = 0
    with ExitStack() as stack:
        sinks = {profile: stack.enter_context((CACHE/f'{name}-{profile}.f32').open('wb')) for profile in PROFILES}
        for record in stream:
            length += len(record['group'])
            shapes = {}
            for profile, sink in sinks.items():
                values = record.pop(profile)
                values.tofile(sink)
                shapes[profile] = values.shape[1:]
            for column, array in record.items():
                metadata.setdefault(column, []).append(array)
    np.savez(CACHE/f'{name}-meta.npz', **{k: np.concatenate(v) for k, v in metadata.items()},
             **{f'shape_{profile}': (length, *shape) for profile, shape in shapes.items()})


def prepare(dataset, table):
    extract = extractor(table)
    if dataset == 'p300':
        for split in ('train', 'test'):
            cache_groups(f'{dataset}-{split}', p300(split, extract, native_samples=True))
    elif dataset == 'mcd':
        cache_groups(dataset, mcd_stage(extract))
    else:
        cache_groups(dataset, (r for r in physio(extract) if r['run'][0] in (4, 8, 12)))


def cached(name, profile):
    with np.load(CACHE/f'{name}-meta.npz') as d:
        shape = tuple(d[f'shape_{profile}'])
        data = {k: d[k] for k in ('group', 'offset', 'run', 'y') if k in d}
    data['wave'] = np.memmap(CACHE/f'{name}-{profile}.f32', dtype='float32', mode='r', shape=shape)
    return data


def group_trials(data, mask, p300_data):
    y = data['y'][mask]
    if p300_data:
        y = np.repeat(y[:, None], 15, axis=1).ravel()
        block = np.repeat(data['offset'][mask], 180)
    else:
        block = data['group'][mask]
    cluster = block // 5 if p300_data else block
    return Trials(data['wave'][mask].reshape(len(y), 3, 64 if p300_data else -1, 27 if p300_data else 30),
                  y, block, cluster)


def splits(dataset, profile):
    if dataset == 'p300':
        train, test = [cached(f'p300-{part}', profile) for part in ('train', 'test')]
        test['y'] = p300_official_labels(test['group'], test['offset'])
        for person in ('A', 'B'):
            source = (train['group'] == person) & (train['offset'] < 70)
            held = test['group'] == person
            yield person, 0, group_trials(train, source, True), group_trials(test, held, True)
        return
    data = cached(dataset, profile)
    ids = data['group']
    for fold, (fit, val, held) in enumerate(nested_subject_splits(ids, dataset)):
        train = fit | val
        assert not np.intersect1d(ids[train], ids[held]).size
        yield 'stage' if dataset == 'mcd' else 'imagery', fold, group_trials(data, train, False), group_trials(data, held, False)


def evaluate(train, test, fold):
    seed = 66103 + fold
    train_slots, _ = plans(train, (1, 0), seed)
    predictions = []
    for slots in train_slots:
        views = train.wave[np.arange(len(train.y)), slots]
        predictions.append(fit_wave(views, train.y, test.wave, 'logistic', seed))
    rows = []
    groups = [(group, np.flatnonzero(test.cluster == group)) for group in np.unique(test.cluster)]
    for draw in range(N_DRAWS):
        test_slots, _ = plans(test, (1, 0, -1), seed+3000+draw)
        for train_policy, values in zip(('plus', 'zero'), predictions):
            ready = values[np.arange(len(test.y))[None, :], test_slots]
            for test_policy, scores in zip(('plus', 'zero', 'minus'), ready):
                for cluster, idx in groups:
                    rows.append((cluster, draw, train_policy, test_policy, roc_auc_score(test.y[idx], scores[idx])))
    return pd.DataFrame(rows, columns=['cluster', 'draw', 'train_policy', 'test_policy', 'auc'])


def run(dataset, table):
    used = offsets(table, 240 if dataset == 'p300' else 100)
    rows = []
    for profile in PROFILES:
        for task, fold, train, test in splits(dataset, profile):
            rows.append(evaluate(train, test, fold).assign(dataset=dataset, task=task, profile=profile, fold=fold))
            print(dataset, profile, task, fold, 'scored', flush=True)
    evidence = pd.concat(rows, ignore_index=True)
    evidence.to_csv(ROOT/f'replay_units_{dataset}.csv', index=False)
    records = []
    for (task, profile), values in evidence.groupby(['task', 'profile'], sort=False):
        mean = values.groupby(['fold', 'cluster', 'train_policy', 'test_policy']).auc.mean().unstack(['train_policy', 'test_policy'])
        deltas = {name: mean[name]['plus']-mean[name]['minus'] for name in ('plus', 'zero')}
        interaction = (deltas['plus'] - deltas['zero']).to_numpy()
        lower, upper = paired_interval([interaction])
        early, middle, late = used[profile]
        records.append(dict(dataset=dataset, task=task, profile=profile, clusters=len(mean), early_ms=early,
                            mid_ms=middle, late_ms=late, **{f'A_{a}_{b}': v for (a, b), v in mean.mean().items()},
                            Delta_plus=deltas['plus'].mean(), Delta_zero=deltas['zero'].mean(),
                            interaction=interaction.mean(), interaction_low=lower, interaction_high=upper))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['all', *DATASETS])
    parser.add_argument('--reuse-cache', action='store_true')
    args = parser.parse_args()
    table = measured_events()
    print('Paired hardware events:', len(table), 'recordings:', table.workbook.nunique(), flush=True)
    print('Replay offsets (ms):', offsets(table, 100), flush=True)
    for dataset in (DATASETS if args.dataset == 'all' else (args.dataset,)):
        if not args.reuse_cache:
            prepare(dataset, table)
        output = run(dataset, table)
        output.to_csv(ROOT/f'replay_summary_{dataset}.csv', index=False)
        print(output.to_string(index=False), flush=True)
    if all((ROOT/f'replay_summary_{name}.csv').exists() for name in DATASETS):
        pd.concat([pd.read_csv(ROOT/f'replay_summary_{name}.csv') for name in DATASETS]).to_csv(
            ROOT/'hardware_replay_results.csv', index=False)


if __name__ == '__main__':
    main()
