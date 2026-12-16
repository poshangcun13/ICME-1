"""Compare source-only audit decisions in a fixed held-out timing stress test."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import OFFSET_PROBABILITIES, pairwise_auc
from frontier import Frontier, minimize_box


ROOT = Path(__file__).resolve().parent / 'frontier_results'
TASKS = {'mcd': (5, 45, .5), 'physio': (5, 106, .5), 'A': (1, 20, 1/6), 'B': (1, 20, 1/6)}
MODELS = ('wave_independent', 'wave_penalty_0', 'pool_penalty_0', 'fbcsp_penalty_0',
          'xdawn_penalty_0', 'temporal_0_ep12', 'steegformer_independent', 'brainpro_independent',
          'independent_selection')
POLICIES = ('iid', 'three', 'axis', 'full')
RADII = (.35, 1.)
DROP_THRESHOLDS = (.02, .05)
GRID_STEP = .05
SOURCE_IID_FLOOR = .55
SOURCE_DEFICIT = .02
N_BOOT = 10000
SEED = 263572
TOL = 1e-10


def protocol(models, single_model):
    return {
        'model_bank': models,
        'analysis': ('Exploratory single-model deployment constraint added after the primary result.'
                     if single_model else 'Primary analysis with the source-IID fusion candidate.'),
        'source_eligibility': 'Independent-AUROC >= max(0.55, source independent-ridge AUROC - 0.02) '
                              'within each fold. If none qualify, all policies pick the iid leader.',
        'policies': {
            'iid': 'Choose best source independent AUROC.',
            'three': 'Choose best minimum source AUROC at z=(-.35,0,.35), z=0, z=(.35,0,-.35).',
            'axis': 'Choose best exact minimum source AUROC along the full early/late axis at that radius.',
            'full': 'Choose best exact minimum source AUROC over the full feasible domain at that radius.',
        },
        'tie_break': 'Independent AUROC, then fixed model order.',
        'primary_radius': RADII[0], 'additional_radius': RADII[1],
        'reference_positive_fractions': {task: meta[2] for task, meta in TASKS.items()},
        'offset_probabilities': OFFSET_PROBABILITIES.tolist(),
        'environment_test': 'Fixed zero-sum off-axis grid with center coordinate nonzero. Grid selection '
                            'uses only the designated task prior, margins and radius. Each unit keeps all '
                            'trials, its observed label count and the same rounded offset counts in every '
                            'environment. AUROC is averaged exactly over uniform within-class assignments '
                            'with the prescribed integer counts. Equal rounding distances are resolved '
                            'lexicographically by early and center positive counts.',
        'grid_step': GRID_STEP,
        'primary_selection_metric': 'Worst unit-macro held-out AUROC over the fixed environment grid.',
        'drop_thresholds': DROP_THRESHOLDS,
        'relative_failure_rate': 'Share of unit/environment cases with AUROC loss relative to the same '
                                 'unit/model under independent allocation, with equal grid weights.',
        'risk_screen': 'Source macro iid-minus-floor alerts, evaluated against held-out fold macro losses '
                       'on the fixed grid. Only source-qualified candidates count in risk summaries.',
        'intervals': 'Paired percentile bootstrap of subjects or P300 blocks, stratified by held-out fold. '
                     'Recalculate each policy minimum across the common grid in each resample. '
                     'Conditional on source fits and the environment grid.',
        'resamples': N_BOOT, 'seed': SEED,
    }


def fixed_grid(reference, radius):
    domain = Frontier([reference])
    lower = np.maximum(domain.lower[0], -radius)
    upper = np.minimum(domain.upper[0], radius)
    steps = np.arange(-round(1/GRID_STEP), round(1/GRID_STEP)+1)
    points = np.array([(a, b, -a-b) for a, b in product(steps, repeat=2) if b != 0])*GRID_STEP
    mask = np.all((points >= lower-TOL) & (points <= upper+TOL), axis=1)
    return lower, upper, points[mask]


def cells_by_unit(labels, groups, predictions):
    units = np.unique(groups)
    indices = [np.flatnonzero(groups == unit) for unit in units]
    counts = np.array([(labels[index].sum(), len(index)) for index in indices], dtype=int)
    if np.any((counts[:, 0] == 0) | (counts[:, 0] == counts[:, 1])):
        raise ValueError('All analysis units must have both labels.')
    if not np.isfinite(predictions).all():
        raise ValueError('Non-finite frozen predictions.')
    cells = np.array([[pairwise_auc(labels[index], model[index]) for index in indices]
                      for model in predictions])
    return units, counts, cells


def integer_weights(counts, points):
    """Exact offset margins, with nearest feasible integer positive counts."""
    positive, total = counts
    columns = np.rint(OFFSET_PROBABILITIES*total).astype(int)
    columns[1] += total-columns.sum()
    # Scale the rational target counts to integers so tied quotas are reproducible.
    grid_scale = round(1/GRID_STEP)
    denominator = total*grid_scale
    coordinates = np.rint(points*grid_scale).astype(np.int64)
    target = positive*columns*grid_scale + min(positive, total-positive)*total*coordinates
    # Minimize squared error to the specified masses subject to both fixed margins.
    first, center = np.meshgrid(np.arange(columns[0]+1), np.arange(columns[1]+1), indexing='ij')
    last = positive-first-center
    keep = (last >= 0) & (last <= columns[2])
    feasible = np.column_stack((first[keep], center[keep], last[keep]))
    distance = ((target[:, None, :]-denominator*feasible[None, :, :])**2).sum(2)
    pos = feasible[distance.argmin(1)]
    neg = columns-pos
    np.testing.assert_array_equal(pos.sum(1), positive)
    np.testing.assert_array_equal(neg.sum(1), total-positive)
    return pos/positive, neg/(total-positive)


def evaluate_fold(data, task, fold, radius, lower, upper, grid, models):
    indices = [list(data['names']).index(model) for model in models]
    _, source_n, source_b = cells_by_unit(data['source_y'], data['source_groups'], data['source_scores'][indices])
    source_domain = Frontier(source_n[:, 0]/source_n[:, 1])
    if (np.any(source_domain.lower > lower+TOL) or np.any(source_domain.upper < upper-TOL)):
        raise ValueError(f'{task}/{fold}: the fixed domain is infeasible for a source unit.')
    probes = np.array([[-.35, 0., .35], [0., 0., 0.], [.35, 0., -.35]])
    axis_low, axis_high = lower.copy(), upper.copy()
    axis_low[1] = axis_high[1] = 0.
    source_scores = []
    for cells in source_b:
        poly = source_domain.polynomial(cells).mean()
        iid = poly.constant.item()
        three = poly.evaluate(probes).min()
        axis = minimize_box(poly, axis_low[None], axis_high[None])[0].item()
        full = minimize_box(poly, lower[None], upper[None])[0].item()
        assert full <= axis+TOL and axis <= three+TOL and three <= iid+TOL
        source_scores.append([iid, three, axis, full])
    source_scores = np.array(source_scores)
    threshold = max(SOURCE_IID_FLOOR, source_scores[0, 0]-SOURCE_DEFICIT)
    qualified = source_scores[:, 0] >= threshold
    candidates = np.flatnonzero(qualified) if qualified.any() else np.array([source_scores[:, 0].argmax()])
    chosen = {policy: max(candidates, key=lambda i: (source_scores[i, j], source_scores[i, 0], -i))
              for j, policy in enumerate(POLICIES)}

    # Selection is finished. Apply the prespecified environments to the outer held-out scores.
    units, held_n, held_b = cells_by_unit(data['y'], data['groups'], data['scores'][indices])
    if task not in ('A', 'B') and np.intersect1d(data['source_groups'], units).size:
        raise ValueError(f'{task}/{fold}: the source and held-out subjects overlap.')
    pos, neg = zip(*(integer_weights(n, np.vstack([np.zeros(3), grid])) for n in held_n))
    measured = np.einsum('ugi,muij,ugj->mug', np.array(pos), held_b, np.array(neg), optimize=True)
    choices = [dict(task=task, fold=fold, radius=radius, policy=key, model=models[i],
                    qualified_candidates=int(qualified.sum()), source_iid_auc=source_scores[i, 0],
                    source_floor=source_scores[i, POLICIES.index(key)], source_cutoff=threshold)
               for key, i in chosen.items()]
    mean_score = measured.mean(axis=1)
    observed_gap = mean_score[:, 0]-mean_score[:, 1:].min(axis=1)
    decisions = [dict(task=task, fold=fold, radius=radius, model=model, source_qualified=bool(qualified[i]),
                      source_iid_auc=source_scores[i, 0], source_three_loss=source_scores[i, 0]-source_scores[i, 1],
                      source_axis_loss=source_scores[i, 0]-source_scores[i, 2],
                      source_full_loss=source_scores[i, 0]-source_scores[i, 3],
                      heldout_iid_auc=mean_score[i, 0], heldout_maximum_loss=observed_gap[i],
                      heldout_grid_floor=mean_score[i, 1:].min())
                 for i, model in enumerate(models)]
    return units, measured[list(chosen.values())], choices, decisions


def make_summary(task, radius, measured, folds):
    rng = np.random.default_rng([SEED, list(TASKS).index(task)])
    weights = np.zeros((N_BOOT, len(folds)))
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), size=N_BOOT)
    weights /= len(folds)
    keys = ('iid_auc', 'grid_mean_auc', 'grid_worst_auc', 'drop_rate_002', 'drop_rate_005')
    records, samples = {}, {}
    for policy, value in zip(POLICIES, measured):
        iid, grid = value[:, 0], value[:, 1:]
        fail = [(iid[:, None]-grid >= threshold-TOL).mean(1) for threshold in DROP_THRESHOLDS]
        stats = np.array([iid.mean(), grid.mean(), grid.mean(0).min(), *(f.mean() for f in fail)])
        draw = np.column_stack((weights@iid, weights@grid.mean(1), (weights@grid).min(1),
                                *(weights@f for f in fail)))
        records[policy], samples[policy] = stats, draw
    rows = [dict(task=task, radius=radius, units=len(folds), policy=key, **dict(zip(keys, value)))
            for key, value in records.items()]
    for baseline in ('three', 'axis'):
        delta = records['full']-records[baseline]
        interval = np.quantile(samples['full']-samples[baseline], [.025, .975], axis=0)
        rows.append(dict(task=task, radius=radius, units=len(folds), policy=f'full_minus_{baseline}',
                         **dict(zip(keys, delta)), **dict(zip((k+'_low' for k in keys), interval[0])),
                         **dict(zip((k+'_high' for k in keys), interval[1]))))
    return rows


def summarize_risk(decisions):
    rows = []
    for (task, radius), group in decisions[decisions.source_qualified].groupby(['task', 'radius'], sort=False):
        for threshold in DROP_THRESHOLDS:
            actual = group.heldout_maximum_loss >= threshold-TOL
            for policy in ('three', 'axis', 'full'):
                flagged = group[f'source_{policy}_loss'] >= threshold-TOL
                rows.append(dict(task=task, radius=radius, threshold=threshold, policy=policy,
                                 fold_models=len(group), observed_failures=int(actual.sum()),
                                 true_alarm=int((flagged & actual).sum()), false_safe=int((~flagged & actual).sum()),
                                 false_alarm=int((flagged & ~actual).sum()), true_safe=int((~flagged & ~actual).sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, default=ROOT/'fusion')
    parser.add_argument('--output', type=Path, default=ROOT/'audit_decision_value')
    parser.add_argument('--single-model', action='store_true', help='Exclude the source-IID fusion candidate.')
    args = parser.parse_args()
    output = args.output/'single_model' if args.single_model else args.output
    models = tuple(model for model in MODELS if model != 'independent_selection') if args.single_model else MODELS
    output.mkdir(parents=True, exist_ok=True)
    (output/'protocol.json').write_text(json.dumps(protocol(models, args.single_model), indent=2)+'\n',
                                        encoding='utf-8')
    choices, decisions, summary, environments = [], [], [], []
    for task, (expected_folds, expected_units, reference) in TASKS.items():
        paths = sorted(args.scores.glob(f'{task}_*_predictions.npz'))
        if len(paths) != expected_folds:
            raise ValueError(f'{task}: outer fold files are incomplete.')
        for radius in RADII:
            lower, upper, grid = fixed_grid(reference, radius)
            units, folds, measured = [], [], []
            for path in paths:
                fold = int(path.stem.split('_')[1])
                with np.load(path, allow_pickle=False) as data:
                    ids, score, picks, alerts = evaluate_fold(data, task, fold, radius, lower, upper, grid, models)
                units.extend(ids)
                folds.extend([fold]*len(ids))
                measured.append(score)
                choices.extend(picks)
                decisions.extend(alerts)
            if len(units) != expected_units or len(set(units)) != expected_units:
                raise ValueError(f'{task}: expected exactly {expected_units} distinct held-out units.')
            measured = np.concatenate(measured, axis=1)
            summary.extend(make_summary(task, radius, measured, np.array(folds)))
            means = measured[:, :, 1:].mean(1).T
            environments.extend(dict(task=task, radius=radius, early=z[0], center=z[1], late=z[2],
                                     **dict(zip(POLICIES, values)))
                                for z, values in zip(grid, means))
    summary = pd.DataFrame(summary)
    decisions = pd.DataFrame(decisions)
    for name, table in (('selection_by_fold', pd.DataFrame(choices)), ('task_outcomes', summary),
                        ('risk_decisions', decisions), ('risk_summary', summarize_risk(decisions)),
                        ('environment_outcomes', pd.DataFrame(environments))):
        table.to_csv(output/f'{name}.csv', index=False, float_format='%.10f')
    print(summary[summary.policy == 'full_minus_three'].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
