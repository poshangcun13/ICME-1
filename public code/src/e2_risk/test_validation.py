"""Verify matched scoring and exclusion of held audit outcomes from risk fitting."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from build_cells import ScoreDistribution, law
import validate


class RiskTests(unittest.TestCase):
    def test_rank_matches_weighted_auc_with_ties(self):
        rng = np.random.default_rng(304)
        y = np.repeat([0, 1, 0, 1], [12, 8, 15, 5])
        groups = np.repeat([6, 7], 20)
        scores = rng.integers(-4, 3, size=(40, 3)).astype(float)
        for rho in (-.35, 0., .35):
            mass = law(y, groups, rho)
            np.testing.assert_allclose(mass.sum(axis=1), 1.)
            for group in (6, 7):
                np.testing.assert_allclose(mass[groups == group].sum(axis=0), [8, 4, 8])
            expected = roc_auc_score(np.repeat(y, 3), scores.ravel(), sample_weight=mass.ravel())
            exact, _, _ = ScoreDistribution(scores, y).measure(mass)
            self.assertAlmostEqual(exact, expected, places=14)

    def test_unseen_dataset_model_dose_and_strength_masks(self):
        frame = pd.DataFrame(
            [(d, a, x, r, s) for d in ("mcd", "physio", "p300", "ecg") for a in ("linear", "cnn")
             for x in (2., 10., 20.) for r in (.1, .2, .35) for s in (.1, .2, .35)],
            columns=["dataset", "architecture", "dose_ms", "rho_train", "rho_test"])
        for hold in validate.assign_splits(frame):
            train, test = frame.loc[hold.train], frame.loc[hold.test]
            self.assertTrue((train.dataset != "ecg").all())
            names = dict(dataset=("dataset",), architecture=("architecture",), dose=("dose_ms",),
                         association=("rho_test",), joint_dataset_architecture=("dataset", "architecture"),
                         eeg_to_ecg=("dataset",))
            for dim in names[hold.protocol]:
                self.assertFalse(set(train[dim]) & set(test[dim]))
            if hold.protocol == "association":
                self.assertFalse(set(train.rho_train) & set(test.rho_test))

    def test_training_loader_ignores_held_values(self):
        fitting = pd.DataFrame([["mcd", "mcd", 0, "wave", 10., .2, .2]], columns=validate.KEYS)
        held = fitting.assign(dose_ms=20.)
        rows = pd.concat([fitting.assign(observed_I=.12345), held.assign(observed_I="guard_held")])
        with tempfile.TemporaryDirectory() as folder:
            rows.to_csv(Path(folder) / "mcd_truth_units.csv", index=False)
            with patch.object(validate, "OUT", Path(folder)):
                self.assertEqual(validate.read_training_truth(fitting).item(), .12345)
                with self.assertRaises(ValueError):
                    validate.read_training_truth(held)

    def test_structural_anchor_zero(self):
        frame = pd.DataFrame(dict(rho_product=[0., .04, .04], dose_ms=[10., 0., 10.],
                                  response_width_ms=[80., 80., 80.]))
        gates = validate.anchor_gate(frame)
        np.testing.assert_array_equal(gates[:2], [0., 0.])
        self.assertGreater(gates[2], 0)


if __name__ == "__main__":
    unittest.main()
