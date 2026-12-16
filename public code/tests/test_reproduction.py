"""Regression tests for published aggregate quantities and a synthetic fixture."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'src'))
from reproduce import reproduce
from audit_frontier_scores import audit_scores
from association_followup import Trials, plans, run_fold


def test_published_p300_values():
    r = reproduce()
    assert round(r["radius"], 6) == 0.401463
    assert round(r["test_gap_at_independence"], 4) == 0.0457
    assert round(r["test_gap_at_witness"], 4) == -0.0533
    methods = r['source_methods']
    assert round(100 * methods['boundary21']['radius'], 2) == 42.39
    assert abs(methods['exact_bisection']['radius'] - r['radius']) < 1e-7


def test_matched_flash_counts():
    y = np.tile(np.repeat([1, 0], [30, 150]), 2)
    blocks = np.repeat([0, 1], 180)
    trials = Trials(np.empty((360, 3, 0, 0)), y, blocks, blocks)
    slots, _ = plans(trials, (1, 0, -1), 69103)
    for block in (0, 1):
        for assignment, target in zip(slots, ([22, 6, 2], [12, 6, 12], [2, 6, 22])):
            mask = blocks == block
            np.testing.assert_array_equal(np.bincount(assignment[mask]), [72, 36, 72])
            np.testing.assert_array_equal(np.bincount(assignment[mask & (y == 1)]), target)


def test_paired_synthetic_circular_control():
    rng = np.random.default_rng(3124)
    def sample(block):
        x = rng.normal(size=(40, 3, 15))
        views = np.stack([np.roll(x, lag, axis=-1) for lag in (-2, 0, 2)], axis=1)
        ids = np.full(40, block)
        return Trials(views, np.tile([0, 1], 20), ids, ids)
    auc, _, movement, audit = run_fold(sample(0), sample(1), 'logistic', 66103)
    assert len(auc.groupby(['train_policy', 'test_policy'])) == 9
    assert audit.max_relative_csd_error.max() < 1e-12
    assert movement.loc[movement.train_policy == 'covariance', 'max_paired_score_difference'].max() < 1e-10


def test_synthetic_scores():
    df = pd.read_csv(HERE / 'examples' / 'frozen_scores.csv')
    out = audit_scores(df, [.4, .2, .4], .5, .05)
    models = {m['model']: m for m in out['models']}
    assert models['timing']['worst'] < .5
    assert abs(models['stable']['worst'] - .75) < 1e-10
    assert len(out['pairs']) == 1
