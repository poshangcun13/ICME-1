"""Audit multiple frozen models from aligned single-window CSV predictions."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import OFFSET_PROBABILITIES, pairwise_auc
from frontier import Frontier


SCORES = ['score_early', 'score_center', 'score_late']
KEY = ['unit', 'trial']


def audit_scores(frame, offset, threshold, drop, anchors=None):
    expected = ['model', *KEY, 'label', *SCORES]
    if frame.empty or frame[expected].isna().any().any() or not np.isfinite(frame[SCORES].to_numpy()).all():
        raise ValueError('Provide nonempty, finite aligned scores, labels and IDs.')
    if not set(frame.label.unique()).issubset({0, 1}):
        raise ValueError('Label must be 0 or 1.')
    if not 0 <= threshold <= 1 or not 0 <= drop <= 1:
        raise ValueError('Threshold and allowable AUROC drop must be in [0, 1].')
    reference = None
    all_cells = {}
    for name, sub in frame.groupby('model', sort=False):
        aligned = sub.set_index(KEY, verify_integrity=True).sort_index()
        labels = aligned.label
        if reference is None:
            reference = labels
        elif not reference.equals(labels):
            raise ValueError('Every model must share the identical labeled trials and audit units.')
        blocks = list(aligned.groupby(level='unit', sort=True))
        if any(rows.label.nunique() != 2 for _, rows in blocks):
            raise ValueError('Both classes are required in every audit unit.')
        all_cells[name] = [pairwise_auc(rows.label.to_numpy(), rows[SCORES].to_numpy()) for _, rows in blocks]
    groups = reference.groupby(level='unit', sort=True)
    prior = groups.mean()
    base = None if anchors is None else [anchors[name] for name in prior.index]
    domain = Frontier(prior.to_numpy(), offset, base)
    objects = {name: domain.polynomial(cells) for name, cells in all_cells.items()}

    def finite(value):
        return float(value) if np.isfinite(value) else None

    def mass(point):
        return None if point is None else domain.positive_mass(point).tolist()

    models = []
    for name, p in objects.items():
        lower, worst = domain.bounded(p)
        reference_auc = float(p.constant.mean())
        r_drop, at_drop = domain.critical(p, reference_auc-drop)
        r_threshold, at_threshold = domain.critical(p, threshold)
        shared, z_shared = domain.bounded(p, common=True)
        models.append(dict(model=name, reference_auroc=reference_auc, worst=lower, shared_worst=shared,
                           shared_positive_mass=mass(z_shared), worst_positive_mass=mass(worst),
                           radius_drop=finite(r_drop), drop_positive_mass=mass(at_drop),
                           radius_threshold=finite(r_threshold), threshold_positive_mass=mass(at_threshold)))
    pairs = []
    order = sorted(objects, key=lambda name: objects[name].constant.mean(), reverse=True)
    for a, b in combinations(order, 2):
        poly = objects[a]-objects[b]
        gap, point = domain.bounded(poly)
        radius, tie = domain.critical(poly, 0.)
        pairs.append(dict(first=a, second=b, reference_gap=float(poly.constant.mean()), worst_shared_gap=gap,
                          radius_tie=finite(radius), pair_worst_positive_mass=mass(point),
                          tie_positive_mass=mass(tie)))
    return dict(units=list(prior.index), positive_prior=prior.tolist(), offset_mass=list(offset),
                reference_positive_mass=domain.origin.tolist(), threshold=threshold, drop=drop,
                models=models, pairs=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--offset-mass', nargs=3, type=float, default=OFFSET_PROBABILITIES)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--drop', type=float, default=.05)
    parser.add_argument('--reference', type=Path, help='JSON mapping unit IDs to feasible positive mass vectors.')
    params = parser.parse_args()
    source = pd.read_csv(params.scores, dtype={k: str for k in ('model', *KEY)})
    reference = None if params.reference is None else json.loads(params.reference.read_text(encoding='utf-8'))
    result = audit_scores(source, params.offset_mass, params.threshold, params.drop, reference)
    params.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
