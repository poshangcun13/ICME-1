"""Audit class-dependent timing variability with disjoint discovery and test groups."""

import argparse
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from compare_audit_decisions import integer_weights
from evaluation import OFFSET_PROBABILITIES, pairwise_auc
from frontier import Frontier, minimize_box

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'five_experiments'), str(PROJECT)]
from common import Trials, ridge_fit, score_linear
from dose_surface import load, subset
from evaluate_eeg import p300_official_labels
from time_regions import nested_subject_splits


OUT = PROJECT / 'mce' / 'frontier_results' / 'jitter_coupling_audit'
SEED = 712239
RADIUS = .20
AXIS = np.array([1., 0., -1.])
SPREAD = np.array([-.5, 1., -.5])
STATES = np.stack([np.zeros(3), RADIUS*AXIS, -RADIUS*AXIS, RADIUS*SPREAD, -RADIUS*SPREAD])
TRAINING = ('independent', 'positive_centered', 'negative_centered')
METRICS = ('iid', 'early', 'late', 'positive_centered', 'negative_centered', 'axis_witness', 'full_witness')


def choose_data(meta, wave, person, trial_mask):
    return subset(meta, wave, (meta['group'] == person) & trial_mask, True)


def subset_trials(data, keep):
    return Trials(data.wave[keep], data.y[keep], data.block[keep], data.cluster[keep])


def splits(dataset, readout):
    if readout in ('steegformer', 'brainpro'):
        sys.path.insert(0, str(PROJECT/'conference_2026'))
        from audit import embedded
        if dataset == 'p300':
            for person in ('A', 'B'):
                train, test = (embedded(readout, person, part) for part in ('train', 'test'))
                yield (person, 0, subset_trials(train, train.block < 50),
                       subset_trials(train, (train.block >= 50) & (train.block < 70)), test)
        else:
            bank = embedded(readout, dataset, 'shared')
            for fold, masks in enumerate(nested_subject_splits(bank.cluster, dataset)):
                yield dataset, fold, *(subset_trials(bank, mask) for mask in masks)
        return
    if dataset == 'p300':
        train, sw = load('p300-train', 5, readout == 'temporal')
        test, tw = load('p300-test', 5, readout == 'temporal')
        test['y'] = p300_official_labels(test['group'], test['offset'])
        for person in ('A', 'B'):
            yield (person, 0, choose_data(train, sw, person, train['offset'] < 50),
                   choose_data(train, sw, person, (train['offset'] >= 50) & (train['offset'] < 70)),
                   choose_data(test, tw, person, np.ones(len(test['offset']), dtype=bool)))
    elif dataset == 'ecg':
        from ecg_transfer import RAW, dataset as load_record
        rng = np.random.default_rng(93803)
        data = [record for path in sorted(RAW.glob('*.hea'))
                if (record := load_record(path.stem, rng, amplitudes=(140,))) is not None]
        y, group, keep, wave = (np.concatenate([d[key] for d in data])
                                for key in ('y', 'group', 'isolated', 'wave'))
        eligible = [g for g in np.unique(group) if min(np.bincount(y[(group == g) & keep], minlength=2)) >= 12]
        folds = np.array_split(np.random.default_rng(2214).permutation(eligible), 5)
        for fold in range(5):
            discovery = (fold+1)%5
            masks = [keep & np.isin(group, ids) for ids in
                     (np.concatenate([part for i, part in enumerate(folds) if i not in (fold, discovery)]),
                      folds[discovery], folds[fold])]
            yield ('ecg', fold, *(Trials(wave[m, 0, :, None, :], y[m], group[m], group[m]) for m in masks))
    else:
        meta, wave = load(dataset, 7, readout == 'temporal')
        for fold, masks in enumerate(nested_subject_splits(meta['group'], dataset)):
            yield dataset, fold, *(subset(meta, wave, mask, False) for mask in masks)


def assign(trials, z, seed):
    y, groups = trials.y, trials.block
    slots = np.empty(len(y), dtype=np.int8)
    for unit in np.unique(groups):
        index = np.flatnonzero(groups == unit)
        positive = int(y[index].sum())
        pos, neg = integer_weights((positive, len(index)), z[None])
        counts = np.rint(np.stack([neg[0]*(len(index)-positive), pos[0]*positive])).astype(int)
        rng = np.random.default_rng([seed, int(unit)])
        for label in (0, 1):
            rows = index[y[index] == label]
            slots[rng.permutation(rows)] = np.repeat(np.arange(3), counts[label])
        columns = np.rint(OFFSET_PROBABILITIES*len(index)).astype(int)
        columns[1] += len(index)-columns.sum()
        np.testing.assert_array_equal(np.bincount(slots[index], minlength=3), columns)
    return slots


def integer_review(count, total, matrix, points, radius=RADIUS):
    q = np.rint(OFFSET_PROBABILITIES*total).astype(int)
    q[1] += total-q.sum()
    independent = q*(count/total)
    minority = min(count, total-count)
    lower = np.maximum(0, np.ceil(independent-radius*minority-1e-10)).astype(int)
    upper = np.minimum(q, np.floor(independent+radius*minority+1e-10)).astype(int)
    a, b = np.meshgrid(np.arange(lower[0], upper[0]+1), np.arange(lower[1], upper[1]+1), indexing='ij')
    c = count-a-b
    valid = (lower[2] <= c) & (c <= upper[2])
    feasible = np.column_stack([a[valid], b[valid], c[valid]])
    centers = independent+minority*points
    squared = np.round(((centers[:, None]-feasible[None])**2).sum(-1), 10)
    pos = feasible[squared.argmin(1)]
    neg = q-pos
    assert np.all(pos.sum(1)==count) and np.all(neg.sum(1)==total-count)
    assert np.max(np.abs(pos-independent))/minority <= radius+1e-10
    return np.einsum('si,ij,sj->s', pos, matrix, neg)/(count*(total-count))


def project(trials, prediction, points=None):
    ids = np.unique(trials.cluster)
    cells, priors, discrete = [], [], []
    for uid in ids:
        mask = trials.cluster == uid
        y = trials.y[mask]
        if min(np.bincount(y, minlength=2)) == 0:
            raise ValueError('Every group must contain both labels.')
        cells.append(pairwise_auc(y, prediction[mask]))
        priors.append(y.mean())
        if points is not None:
            discrete.append(integer_review(int(y.sum()), len(y), cells[-1], points))
    domain = Frontier(priors)
    return ids, domain, domain.polynomial(cells), np.array(discrete)


def predict(fit, slots, dev, test, seed, readout):
    train = fit.wave[np.arange(len(fit.y)), slots]
    if readout != 'temporal':
        model = ridge_fit(train, fit.y)
        return score_linear(dev.wave, model), score_linear(test.wave, model)
    import torch
    from torch.nn import functional as F
    from run_eeg import TemporalDecoder

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    x = torch.as_tensor(train, device=device)
    inverse_scale = x.square().mean(dim=(0, 2), keepdim=True).clamp_min(1e-10).rsqrt()
    x = x*inverse_scale
    y = torch.as_tensor(fit.y, device=device)
    weight = len(y)/(2*torch.bincount(y))
    model = TemporalDecoder(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
    for _ in range(12):
        for ix in torch.randperm(len(y), device=device).split(192):
            loss = F.binary_cross_entropy_with_logits(model(x[ix]), y[ix].float(), weight=weight[y[ix]])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        return tuple(np.concatenate([
            model(torch.as_tensor(w, device=device).flatten(0, 1)*inverse_scale)
            .reshape(-1, 3).cpu().numpy()
            for w in np.array_split(data.wave, (len(data.y)+255)//256)
        ]) for data in (dev, test))


def run(dataset, readout):
    scope = Frontier([1/6 if dataset == 'p300' else .5])
    lower, upper = np.maximum(scope.lower, -RADIUS), np.minimum(scope.upper, RADIUS)
    axis_lo, axis_hi = lower.copy(), upper.copy()
    axis_lo[:, 1] = axis_hi[:, 1] = 0
    groups, audits = [], []
    for task, fold, fit, dev, test in splits(dataset, readout):
        for pair in [(fit, dev), (fit, test), (dev, test)]:
            assert not np.intersect1d(pair[0].cluster, pair[1].cluster).size or (
                dataset == 'p300' and pair[1] is test)
        for name, point in zip(TRAINING, STATES[[0, 3, 4]]):
            assigned = assign(fit, point, SEED+fold)
            source_scores, test_scores = predict(fit, assigned, dev, test, SEED+fold, readout)
            _, domain_dev, dev_poly, _ = project(dev, source_scores)
            if np.any(domain_dev.lower > lower+1e-10) or np.any(domain_dev.upper < upper-1e-10):
                raise ValueError('Infeasible source domain.')
            mean = dev_poly.mean()
            val, opt = minimize_box(mean, lower, upper)
            axis_val, axis_opt = minimize_box(mean, axis_lo, axis_hi)
            iid, plus, minus, centered, dispersed = mean.evaluate(STATES)
            audits.append(dict(task=task, fold=fold, train=name, units=len(dev_poly.constant),
                               iid=iid, three_loss=iid-min(iid, plus, minus),
                               axis_loss=iid-axis_val.item(), full_loss=iid-val.item(),
                               variance_forward=centered, variance_reverse=dispersed,
                               witness_early=opt[0, 0], witness_center=opt[0, 1], witness_late=opt[0, 2]))
            points = np.vstack([STATES, axis_opt[0], opt[0]])
            ids, domain_test, test_poly, discrete = project(test, test_scores, points)
            if np.any(domain_test.lower > lower+1e-10) or np.any(domain_test.upper < upper-1e-10):
                raise ValueError('The fixed witness domain is infeasible on confirmation.')
            scores = np.column_stack([test_poly.evaluate(p) for p in points])
            rows = [dict(task=task, fold=fold, unit=int(uid), train=name,
                         **dict(zip(METRICS, values)),
                         **dict(zip((key+'_integer' for key in METRICS), exact)))
                    for uid, values, exact in zip(ids, scores, discrete)]
            groups.extend(rows)
        print(task, fold, 'scored', flush=True)
    return groups, audits


def summarize(frame, source):
    rows = []
    for i, ((task, train), values) in enumerate(frame.groupby(['task', 'train'], sort=False)):
        # Source witnesses are fixed during the stratified test bootstrap.
        rng = np.random.default_rng([SEED, i])
        weights = np.zeros((10000, len(values)))
        for fold in values.fold.unique():
            ix = np.flatnonzero(values.fold.to_numpy() == fold)
            weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), size=len(weights))
        weights /= len(values)

        def contrast(x):
            three = x[..., :3].min(-1)
            jitter = (x[..., 4] if train == 'positive_centered' else x[..., 3])
            return np.stack([x[..., 0], x[..., 0]-three, x[..., 0]-x[..., 6],
                             three-x[..., 6], x[..., 5]-x[..., 6], x[..., 0]-jitter,
                             three-jitter], axis=-1)

        report = dict(task=task, train=train, units=len(values))
        for suffix in ('', '_integer'):
            matrix = values[[key+suffix for key in METRICS]].to_numpy()
            observed, draws = contrast(matrix.mean(0)), contrast(weights@matrix)
            lo, hi = np.quantile(draws, [.025, .975], axis=0)
            for key, value, low, high in zip(
                    ('iid', 'three_loss', 'full_loss', 'extra_vs_three', 'extra_vs_axis',
                     'prespecified_jitter_loss', 'prespecified_extra'), observed, lo, hi):
                key += suffix
                report.update({key: value, key+'_low': low, key+'_high': high})
        subset = source[(source.task == task) & (source.train == train)]
        report.update(source_iid=subset.iid.mean(), source_three_loss=subset.three_loss.mean(),
                      source_full_loss=subset.full_loss.mean())
        rows.append(report)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='+', choices=('mcd','physio','p300','ecg'))
    parser.add_argument('--readout', choices=('waveform', 'temporal', 'steegformer', 'brainpro'), default='waveform')
    args = parser.parse_args()
    if args.readout in ('steegformer', 'brainpro') and 'ecg' in args.dataset:
        parser.error('The cached frozen backbones contain EEG scores only.')
    output = OUT if args.readout == 'waveform' else OUT/args.readout
    output.mkdir(parents=True, exist_ok=True)
    (output/'protocol.json').write_text(json.dumps(dict(radius=RADIUS, seed=SEED, training=TRAINING,
        states=STATES.tolist(), delays_ms={'mcd':220, 'physio':220, 'p300':100/3, 'ecg':140},
        discovery='Next outer fold or source P300 characters 50–69, never used to fit the ridge.',
        readout=args.readout, comparison=('primary' if args.readout == 'waveform' else
            'Readout follow-up after the waveform ridge comparison. Same fixed domain and splits.'),
        integer_check='Preserve each test unit label/offset counts and the radius budget. '
                      'Choose nearest feasible integer quotas to each source-frozen state, with fixed tie-breaking.',
        criterion='Source independent AUROC >=.55 and three-probe drop <.02. '
                  'On untouched outer units, independent AUROC >=.55, three-probe drop <.02, '
                  'frozen full-witness drop >=.02 with positive paired extra drop, '
                  'and analogous evidence in more than one dataset for a broad claim.',
        role='Controlled variance-shift stress test; constructed training association.',
        bootstrap='10,000 draws by subject or five-character block, retaining outer-fold sizes.',
        primary_training='positive_centered; reverse orientation and independent training are controls.'),
        indent=2)+'\n', encoding='utf-8')
    groups, audits = zip(*(run(dataset, args.readout) for dataset in args.dataset))
    groups, audits = (pd.DataFrame(row for part in outputs for row in part) for outputs in (groups, audits))
    summary = summarize(groups, audits)
    for path, table in (('summary.csv',summary), ('units.csv',groups), ('discovery_and_witnesses.csv',audits)):
        table.to_csv(output/path, index=False, float_format='%.10f')
    print(summary[['task','train','iid','three_loss','full_loss','extra_vs_three_low',
                   'prespecified_jitter_loss','source_iid','source_three_loss','source_full_loss']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
