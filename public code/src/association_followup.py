"""Matched 2x3 association experiment with a frozen covariance control."""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_eeg import load_arrays, logistic, p300_official_labels
from prepare_eeg import OUT
from time_regions import nested_subject_splits
from timing_shortcut import matched_assignments


OUTPUT = OUT / 'association_followup'
N_DRAWS = 12
LAGS = (-2, 0, 2)


@dataclass
class Trials:
    wave: np.ndarray
    y: np.ndarray
    block: np.ndarray
    cluster: np.ndarray


def make_trials(data, mask, operator, character=False):
    if operator == 'circular':
        raw = data['original'][mask]
        y = data['y'][mask]
        if character:
            y = np.repeat(y[:, None], 15, axis=1).ravel()
        wave = raw.reshape(len(y), -1, 15)
        wave = np.stack([np.roll(wave, k, axis=-1) for k in LAGS], axis=1)
    else:
        y = data['y'][mask]
        if character:
            y = np.repeat(y[:, None], 15, axis=1).ravel()
        bins = 27 if operator == 'contiguous_450ms' else 30
        wave = data['wave'][mask].reshape(len(y), 3, -1, bins)
    blocks = data['offset'][mask] if character else data['group'][mask]
    if character:
        blocks = np.repeat(blocks, 180)
    return Trials(wave, y, blocks, blocks // 5 if character else blocks)


def folds(dataset, operator):
    p300 = dataset == 'p300'
    tag, feature = {'circular': ('timing', 'original'), 'contiguous': ('contiguous', 'wave'),
                    'contiguous_450ms': ('p300_precropped_no_third_flash', 'wave')}[operator]
    key = {'group', 'y', feature, 'offset' if p300 else 'run'}
    if p300:
        prefix = tag if operator == 'contiguous_450ms' else f'{tag}_p300'
        source = load_arrays(f'{prefix}_train', key)
        target = load_arrays(f'{prefix}_test', key - {'y'})
        target['y'] = p300_official_labels(target['group'], target['offset'])
        for person in ('A', 'B'):
            train = (source['group'] == person) & (source['offset'] < 70)
            test = target['group'] == person
            yield person, 0, make_trials(source, train, operator, True), make_trials(target, test, operator, True)
        return
    source = load_arrays(f'{tag}_{dataset}', key)
    ids = source['group']
    valid = np.ones(len(ids), bool) if dataset == 'mcd' else np.isin(source['run'], (4, 8, 12))
    for fold, (fit, validation, test) in enumerate(nested_subject_splits(ids, dataset)):
        train = (fit | validation) & valid
        test = test & valid
        assert not np.intersect1d(ids[train], ids[test]).size
        yield 'stage' if dataset == 'mcd' else 'imagery', fold, make_trials(source, train, operator), make_trials(source, test, operator)


def plans(trials, conditions, seed):
    cube = np.zeros((len(conditions), len(trials.y)), dtype=np.int8)
    rows = []
    for block in np.unique(trials.block):
        idx = np.flatnonzero(trials.block == block)
        labels = trials.y[idx]
        reference = None
        for j, condition in enumerate(conditions):
            # A common random stream ranks examples within each class across conditions.
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(block)]))
            assigned = matched_assignments(labels, condition, rng)
            slots = np.searchsorted(LAGS, assigned)
            cube[j, idx] = slots
            counts = np.bincount(labels * 3 + slots, minlength=6).reshape(2, 3)
            margins = counts.sum(axis=0)
            if reference is None:
                reference = margins
            np.testing.assert_array_equal(margins, reference)
            np.testing.assert_array_equal(counts.sum(axis=1), np.bincount(labels, minlength=2))
            rows.extend((block, condition, label, lag, int(counts[label, offset]))
                        for label in (0, 1) for offset, lag in enumerate(LAGS))
    return cube, pd.DataFrame(rows, columns=['block', 'orientation', 'label', 'offset_code', 'count'])


def shape_covariances(wave):
    sensors = wave.shape[-2]
    tri = np.triu_indices(sensors)
    result = np.empty((*wave.shape[:-2], len(tri[0])), dtype=np.float64)
    flat = wave.reshape(-1, *wave.shape[-2:])
    dest = result.reshape(len(flat), -1)
    for begin in range(0, len(flat), 192):
        x = flat[begin:begin + 192].astype(np.float64)
        x -= x.mean(axis=-1, keepdims=True)
        cov = (x @ np.swapaxes(x, 1, 2)) / max(x.shape[-1] - 1, 1)
        dest[begin:begin + len(x)] = cov[:, tri[0], tri[1]]
    return result


def csd_relative_error(reference, other):
    """Stable per-trial Frobenius error of all spectral outer products."""
    a, b = (np.fft.rfft(t.astype(np.float64), axis=-1) for t in (reference, other))
    aa = (np.abs(a)**2).sum(axis=-2)
    bb = (np.abs(b)**2).sum(axis=-2)
    inner = (a.conj() * b).sum(axis=-2)
    perpendicular = b - a * (inner / np.maximum(aa, 1e-300))[:, None, :]
    error = (aa - bb)**2 + 2 * aa * (np.abs(perpendicular)**2).sum(axis=-2)
    return np.sqrt(error.sum(axis=-1) / np.maximum((aa**2).sum(axis=-1), 1e-300))


def audit_spectrum(waves):
    rows = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        errors = [csd_relative_error(waves[i:i+256, a], waves[i:i+256, b]) for i in range(0, len(waves), 256)]
        errors = np.concatenate(errors)
        # Compare the stable scalar formula against direct complex outer products.
        p, q = [np.fft.rfft(waves[:2, slot].astype(np.float64), axis=-1) for slot in (a, b)]
        p = p[:, :, None] * p[:, None].conj()
        q = q[:, :, None] * q[:, None].conj()
        axes = (1, 2, 3)
        explicit = np.sqrt((np.abs(p-q)**2).sum(axis=axes) / (np.abs(p)**2).sum(axis=axes))
        np.testing.assert_allclose(errors[:2], explicit, atol=3e-15, rtol=1e-11)
        rows.append((LAGS[a], LAGS[b], errors.max(), np.quantile(errors, .95)))
    return pd.DataFrame(rows, columns=['offset_a', 'offset_b', 'max_relative_csd_error', 'p95_relative_csd_error'])


def shape_logits(train, target):
    frozen = logistic(shape_covariances(train.wave[:, 1]), train.y)
    scores = np.column_stack([frozen.decision_function(shape_covariances(target.wave[:, offset]))
                              for offset in range(3)])
    return scores


def fit_wave(waves, labels, targets, architecture, seed):
    if architecture == 'logistic':
        model = logistic(waves.reshape(len(labels), -1).astype(np.float32), labels)
        flat = targets.reshape(len(targets) * 3, -1).astype(np.float32)
        return model.decision_function(flat).reshape(len(targets), 3)

    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    channels, bins = waves.shape[1:]
    model = nn.Sequential(nn.Conv1d(channels, 24, 1, bias=False), nn.BatchNorm1d(24),
                          nn.Conv1d(24, 24, 5, padding=2, groups=24, bias=False),
                          nn.Conv1d(24, 32, 1, bias=False), nn.BatchNorm1d(32), nn.GELU(),
                          nn.AvgPool1d(2), nn.Dropout(.2), nn.Flatten(), nn.Linear(32 * (bins // 2), 1)).to(device)
    x = torch.as_tensor(waves.copy(), device=device, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(1 - y.mean()) / y.mean())
    for _ in range(14):
        for rows in torch.randperm(len(labels), device=device).split(256):
            opt.zero_grad(set_to_none=True)
            criterion(model(x[rows]).flatten(), y[rows]).backward()
            opt.step()
    model.eval()
    tensor = torch.as_tensor(targets.reshape(-1, channels, bins), device=device, dtype=torch.float32)
    with torch.inference_mode():
        values = torch.cat([model(batch).flatten() for batch in tensor.split(512)]).cpu().numpy()
    return values.reshape(len(targets), 3)


def run_fold(train, target, architecture, seed):
    train_slots, table = plans(train, (1, 0), seed)
    counts = [table.assign(split='train', draw=-1)]
    scores = {}
    audits = None
    for orientation, offsets in zip((1, 0), train_slots):
        views = train.wave[np.arange(len(train.y)), offsets]
        scores[orientation] = fit_wave(views, train.y, target.wave, architecture, seed)
    if architecture == 'logistic':
        scores['covariance'] = shape_logits(train, target)
        audits = audit_spectrum(target.wave)
    auc_rows = []
    trial_motion = {key: np.zeros(len(target.y), dtype=float) for key in scores}
    units = [(n, np.flatnonzero(target.cluster == n)) for n in np.unique(target.cluster)]
    for draw in range(N_DRAWS):
        test_slots, table = plans(target, (1, 0, -1), seed + 3000 + draw)
        counts.append(table.assign(split='test', draw=draw))
        for policy, values in scores.items():
            options = values[np.arange(len(target.y))[None, :], test_slots]
            trial_motion[policy] = np.maximum(trial_motion[policy], np.ptp(options, axis=0))
            for condition, prediction in zip((1, 0, -1), options):
                for cluster, rows in units:
                    auc_rows.append((str(policy), condition, cluster, draw, roc_auc_score(target.y[rows], prediction[rows])))
    movement = pd.concat([pd.DataFrame(dict(train_policy=str(key), trial=np.arange(len(value)), block=target.block,
                                            cluster=target.cluster, max_paired_score_difference=value))
                          for key, value in trial_motion.items()], ignore_index=True)
    return (pd.DataFrame(auc_rows, columns=['train_policy', 'test_policy', 'cluster', 'draw', 'auc']),
            pd.concat(counts, ignore_index=True), movement, audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd','physio','p300'])
    parser.add_argument('operator', choices=['circular','contiguous','contiguous_450ms'])
    parser.add_argument('architecture', choices=['logistic','cnn'])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for task, fold, train, test in folds(args.dataset, args.operator):
        pieces = run_fold(train, test, args.architecture, 66103 + fold)
        for name, frame in zip(('auc', 'counts', 'scores', 'csd'), pieces):
            if frame is not None and (name != 'counts' or args.architecture == 'logistic'):
                artifacts.setdefault(name, []).append(frame.assign(dataset=args.dataset, task=task, fold=fold,
                                                                    operator=args.operator, architecture=args.architecture))
        if args.operator == 'circular' and args.architecture == 'logistic':
            assert pieces[3].max_relative_csd_error.max() < 1e-12
            assert pieces[2].query("train_policy == 'covariance'").max_paired_score_difference.max() < 1e-10
        print(args.dataset, args.operator, args.architecture, task, fold, 'done', flush=True)
    for name, tables in artifacts.items():
        path = OUTPUT / f'{name}_{args.dataset}_{args.operator}_{args.architecture}.csv'
        pd.concat(tables, ignore_index=True).to_csv(path, index=False)


if __name__ == '__main__':
    main()
