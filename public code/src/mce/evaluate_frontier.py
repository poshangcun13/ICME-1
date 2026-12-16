"""Report coupled performance, shared-state rankings and minimum failure radii."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import CouplingDomain, OFFSET_PROBABILITIES, RankReference, pairwise_auc, calibrated
from frontier import Frontier
from run_eeg import calibrator


OUTPUT = Path(__file__).resolve().parent / 'frontier_results'
RADIUS_GRID = (0., .025, .05, .1, .15, .2, .25, .35, .5, .65, .8, 1.)
CORE = ('worst', 'independent', 'gap', 'sensitivity', 'brier', 'radius_drop05', 'radius_chance')
NEW = 'frontier_ensemble'
TASKS = ('mcd', 'physio', 'A', 'B')
PROBES = ('three', 'line', 'grid', 'random')


class Probes:
    def __init__(self, domain, kind):
        rng = np.random.default_rng(229)
        points = []
        for lo, hi in zip(domain.lower, domain.upper):
            if kind in ('three', 'line'):
                a, b = max(lo[0], -hi[2]), min(hi[0], -lo[2])
                coordinate = np.clip([-.35, 0., .35], a, b) if kind == 'three' else np.linspace(a, b, 101)
                z = np.column_stack((coordinate, np.zeros(len(coordinate)), -coordinate))
            else:
                if kind == 'grid':
                    axes = [np.linspace(lo[k], hi[k], 21) for k in (0, 1)]
                    coordinates = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 2)
                else:
                    coordinates = rng.uniform(lo[:2], hi[:2], size=(1536, 2))
                z = np.column_stack((coordinates, -coordinates.sum(1)))
                z = z[(z[:, 2] >= lo[2]-1e-12) & (z[:, 2] <= hi[2]+1e-12)]
                if kind == 'random':
                    z = z[:128]
            z = np.concatenate((np.zeros((1, 3)), z))
            points.append(z)
        size = max(len(z) for z in points)
        self.z = np.zeros((len(points), size, 3))
        for unit, z in enumerate(points):
            self.z[unit, :len(z)] = z
        order = np.argsort(np.abs(self.z).max(axis=-1), axis=1)
        self.z = np.take_along_axis(self.z, order[..., None], axis=1)
        self.radius = np.abs(self.z).max(axis=-1)

    def minima(self, poly):
        values = (poly.constant[:, None] + np.einsum('uqi,ui->uq', self.z, poly.linear)
                  + np.einsum('uqi,uij,uqj->uq', self.z, poly.matrix, self.z))
        return np.minimum.accumulate(values, axis=1)

    def critical(self, minimum, threshold):
        if minimum[:, 0].mean() <= threshold + 1e-12:
            return 0.
        if minimum[:, -1].mean() > threshold + 1e-12:
            return np.inf
        lo, hi = 0., 1.
        row = np.arange(len(minimum))
        for _ in range(24):
            mid = (lo+hi)/2
            index = (self.radius <= mid + 1e-12).sum(1)-1
            if minimum[row, index].mean() <= threshold + 1e-12:
                hi = mid
            else:
                lo = mid
        return hi


def integer_check(cell, n1, total_n):
    margins = np.rint(total_n*OFFSET_PROBABILITIES).astype(int)
    margins[1] += total_n - margins.sum()
    i, j = np.meshgrid(np.arange(min(n1, margins[0])+1), np.arange(min(n1, margins[1])+1))
    k = n1 - i - j
    valid = (k >= 0) & (k <= margins[2])
    x = np.column_stack((i[valid], j[valid], k[valid]))
    values = ((x @ cell)*(margins-x)).sum(1) / (n1*(total_n-n1))
    rounded = CouplingDomain.make(n1/total_n, margins/total_n)
    exact = rounded.auc_extrema(cell)[0]
    assert values.min() >= exact-1e-12
    return float(values.min()), exact


def assert_certificate(domain, poly, value, witness, radius=1., common=False):
    scores = poly.evaluate(witness)
    mass = domain.positive_mass(witness)
    assert np.isclose(scores.mean(), value, atol=2e-10, rtol=0)
    assert np.allclose(witness.sum(1), 0., atol=1e-10)
    assert np.all((mass >= -1e-11) & (mass <= domain.offset+1e-11))
    assert np.max(np.abs(witness)) <= radius+1e-10
    if common:
        assert len(witness) == 1


def read_scores(input_root, task):
    counts, ids, weights = [], [], []
    cells, sensitivity, conditional_loss = {}, {}, {}
    for path in sorted(input_root.glob(f'{task}_*_predictions.npz')):
        with np.load(path, allow_pickle=False) as data:
            labels, groups = data['y'], data['groups']
            indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
            indices = [g for g in indices if len(np.unique(labels[g])) == 2]
            counts.extend((int(labels[g].sum()), len(g)) for g in indices)
            ids.extend(int(groups[g[0]]) for g in indices)
            weights.append(dict(task=task, fold=path.stem.split('_')[-2], weights=json.loads(str(data['weights'])),
                                development=json.loads(str(data['development']))))
            for name, scores, source in zip(data['names'], data['scores'], data['source_scores']):
                calibration = calibrator(source, data['source_y'], robust=True)
                prob = calibrated(scores, calibration)
                percentile = RankReference.fit(source).percentile(scores)
                for g in indices:
                    y, s, p = labels[g], scores[g], prob[g]
                    cells.setdefault(name, []).append(pairwise_auc(y, s))
                    sensitivity.setdefault(name, []).append(np.ptp(percentile[g], axis=1).mean())
                    conditional_loss.setdefault(name, []).append(np.stack(
                        [((p[y == k]-k)**2).mean(0) for k in (0, 1)]))
    n = dict(mcd=45, physio=106, A=20, B=20)[task]
    if len(set(ids)) != n or len(ids) != n:
        raise ValueError(f'{task}: expected {n} unique paired units, found {len(ids)}')
    return np.asarray(counts), ids, cells, sensitivity, conditional_loss, weights


def audit(input_root, task):
    counts, ids, cells, sensitivity, losses, weights = read_scores(input_root, task)
    priors = counts[:, 0]/counts[:, 1]
    domains = [CouplingDomain.make(p) for p in priors]
    domain = Frontier(priors)
    probes = {name: Probes(domain, name) for name in PROBES}
    polynomials = {name: domain.polynomial(values) for name, values in cells.items()}
    summary, units, pair_rows, curves, witnesses, comparators = [], [], [], [], [], []

    for name, p in polynomials.items():
        low, point = domain.bounded(p)
        high = -domain.bounded(-p)[0]
        iid = p.constant.mean()
        target = iid-.05
        relative, point_relative = domain.critical(p, target)
        chance, point_chance = domain.critical(p, .5)
        common_low, common_point = domain.bounded(p, common=True)
        common_relative, _ = domain.critical(p, target, common=True)
        assert_certificate(domain, p, low, point)
        assert_certificate(domain, p, common_low, common_point, common=True)
        if point_relative is not None:
            value, _ = domain.bounded(p, relative)
            assert_certificate(domain, p, value, point_relative, relative)
            assert value <= target + 1e-10

        unit_min = p.evaluate(point)
        max_witness = domain.bounded(-p)[1]
        gap = p.evaluate(max_witness) - unit_min
        brier = [d.worst_loss(loss)[0] for d, loss in zip(domains, losses[name])]
        integer = np.array([integer_check(b, *n) for b, n in zip(cells[name], counts)])
        old = np.array([d.auc_extrema(b)[0] for d, b in zip(domains, cells[name])])
        np.testing.assert_allclose(old, unit_min, atol=1e-11, rtol=0)
        summary.append(dict(task=task, model=name, units=len(ids), worst=low, independent=iid, gap=high-low,
                            sensitivity=np.mean(sensitivity[name]), brier=np.mean(brier), radius_drop05=relative,
                            radius_chance=chance, common_worst=common_low, common_radius_drop05=common_relative,
                            integer_floor=integer[:, 0].mean(), integer_grid_gap=(integer[:, 0]-integer[:, 1]).mean()))

        for i, (group, n) in enumerate(zip(ids, counts)):
            units.append(dict(task=task, model=name, unit=group, n1=n[0], n=n[1], worst=unit_min[i],
                              independent=p.constant[i], gap=gap[i], sensitivity=sensitivity[name][i],
                              brier=brier[i], integer_floor=integer[i, 0]))
        for r in RADIUS_GRID:
            curves.append(dict(task=task, model=name, radius=r, worst=domain.bounded(p, r)[0],
                               common_worst=domain.bounded(p, r, common=True)[0]))
        for obj, z in (('worst', point), ('drop05', point_relative), ('chance', point_chance),
                       ('common_worst', common_point)):
            if z is not None:
                witnesses.append(dict(task=task, model=name, objective=obj, units=ids,
                                      normalized_shift=z.tolist(), positive_mass=domain.positive_mass(z).tolist()))
        for method, bank in probes.items():
            minima = bank.minima(p)
            comparators.append(dict(task=task, model=name, estimator=method,
                                    floor_exact=low, floor_estimated=minima[:, -1].mean(), radius_exact=relative,
                                    radius_estimated=bank.critical(minima, target)))

    nominal = sorted(polynomials, key=lambda name: polynomials[name].constant.mean(), reverse=True)
    for first, second in combinations(nominal, 2):
        diff = polynomials[first] - polynomials[second]
        best, point = domain.bounded(diff)
        assert_certificate(domain, diff, best, point)
        common, _ = domain.bounded(diff, common=True)
        critical, rank_point = domain.critical(diff, 0.)
        common_critical, _ = domain.critical(diff, 0., common=True)
        record = dict(task=task, nominal_higher=first, nominal_lower=second, nominal_gap=diff.constant.mean(),
                      min_shared_gap=best, min_common_gap=common, radius_rank_tie=critical,
                      common_radius_rank_tie=common_critical)
        for method, bank in probes.items():
            minima = bank.minima(diff)
            record[f'gap_{method}'] = minima[:, -1].mean()
            record[f'radius_{method}'] = bank.critical(minima, 0.)
        pair_rows.append(record)
        if best < -1e-9:
            witnesses.append(dict(task=task, model=first, other=second, objective='rank_reversal', units=ids,
                                  normalized_shift=point.tolist(), positive_mass=domain.positive_mass(point).tolist(),
                                  first_mean=polynomials[first].evaluate(point).mean(),
                                  second_mean=polynomials[second].evaluate(point).mean(),
                                  nearest_tie=None if rank_point is None else rank_point.tolist()))
    return summary, units, pair_rows, curves, witnesses, comparators, weights


def matchup(summary, units):
    rows = []
    rng = np.random.default_rng(22087)
    for task, frame in summary.groupby('task', sort=False):
        best, others = frame[frame.model == NEW].iloc[0], frame[frame.model != NEW]
        subset = units[units.task == task]
        for metric in CORE:
            ascending = metric in ('gap', 'sensitivity', 'brier')
            exact = others.sort_values(metric, ascending=ascending).iloc[0]
            sign = -1 if ascending else 1
            equal_inf = np.isposinf(best[metric]) and np.isposinf(exact[metric])
            improvement = 0. if equal_inf else sign*(best[metric]-exact[metric])
            lo = hi = np.nan
            if metric in subset:
                pivot = subset.pivot(index='unit', columns='model', values=metric)
                iid = rng.integers(0, len(pivot), size=(5000, len(pivot)))
                value = (pivot.to_numpy()[iid, :]*sign).mean(1)
                index = pivot.columns.get_loc(NEW)
                gap = value[:, index] - np.delete(value, index, axis=1).max(1)
                lo, hi = np.quantile(gap, [.025, .975])
            rows.append(dict(task=task, metric=metric, competing_models=len(others), best_baseline=exact.model,
                             baseline=exact[metric], new=best[metric], improvement=improvement,
                             interval_low=lo, interval_high=hi))
    return pd.DataFrame(rows)


def evaluate(input_root, tasks):
    reports = [[] for _ in range(7)]
    for task in tasks:
        for out, rows in zip(reports, audit(input_root, task)):
            out.extend(rows)
        print(task, 'certificates and baselines verified', flush=True)
    summary, units, pairs, curves, witnesses, probes, weights = reports
    summary = pd.DataFrame(summary)
    units = pd.DataFrame(units)
    matchup(summary, units).to_csv(input_root / 'best_baseline_comparison.csv', index=False)
    for key, data in (('model_summary', summary), ('units', units), ('rank_pairs', pairs),
                      ('frontier_curves', curves), ('probe_comparison', probes)):
        pd.DataFrame(data).to_csv(input_root / f'{key}.csv', index=False, float_format='%.10f')
    for key, value in (('certificates', witnesses), ('source_weights', weights)):
        with (input_root / f'{key}.jsonl').open('w', encoding='utf-8') as file:
            for row in value:
                file.write(json.dumps(row, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+', choices=TASKS)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.root, args.tasks)
