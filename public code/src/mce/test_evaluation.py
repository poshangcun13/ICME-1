"""Regression checks for the exact coupled AUC and timing-risk solver."""

import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluation import CouplingDomain, RankReference, choose, evaluate_unit, pairwise_auc


class CouplingTests(unittest.TestCase):
    def test_optimum_inside_polygon(self):
        domain = CouplingDomain.make(.5)
        pair_auc = np.ones((3, 3)) - np.eye(3)
        low, _, x, _ = domain.auc_extrema(pair_auc)
        self.assertAlmostEqual(low, .64)
        np.testing.assert_allclose(x, domain.offset / 2, atol=1e-12)
        self.assertLess(low, np.min(domain.auc(pair_auc, domain.vertices)))

    def test_stationary_point_inside_edge(self):
        domain = CouplingDomain.make(.5, [1/3]*3)
        pair_auc = np.full((3, 3), .3) - .2*np.eye(3)
        pair_auc[0] += .4
        low, _, x, _ = domain.auc_extrema(pair_auc)
        np.testing.assert_allclose(x, [0, .25, .25], atol=1e-12)
        self.assertLess(low, np.min(domain.auc(pair_auc, domain.vertices)))

    def test_zero_offset_masses_and_constant_predictor(self):
        for q in ([0, 1, 0], [0, .1, .9], [.4, .2, .4]):
            y = np.array([0]*10 + [1]*5)
            s = np.full((len(y), 3), 1/3)
            data = evaluate_unit(y, s, s, s, CouplingDomain.make(1/3, q))
            self.assertAlmostEqual(data["worst_auroc"], .5)
            self.assertAlmostEqual(data["independence_auroc"], .5)
            self.assertAlmostEqual(data["coupling_gap"], 0.)
            self.assertAlmostEqual(data["sensitivity"], 0.)
            self.assertAlmostEqual(data["certified_brier"], 2/9)

    def test_pair_values_with_ties(self):
        rng = np.random.default_rng(971)
        y = np.array([0]*26 + [1]*11)
        s = rng.integers(-3, 3, size=(len(y), 3))
        table = pairwise_auc(y, s)
        for i in range(3):
            for j in range(3):
                trial = np.r_[s[y == 0, j], s[y == 1, i]]
                self.assertAlmostEqual(table[i, j], roc_auc_score(y, trial))

    def test_exact_counts_under_uniform_assignment(self):
        domain = CouplingDomain.make(.5)
        y = np.array([0]*10 + [1]*10)
        rng = np.random.default_rng(771)
        s = rng.integers(-4, 5, size=(20, 3))
        x = np.array([.35, .10, .05])
        counts = np.rint(20 * np.stack((domain.offset - x, x))).astype(int)
        lottery = [np.repeat(np.arange(3), row) for row in counts]
        value = domain.auc(pairwise_auc(y, s), x)
        simulated = []
        for _ in range(4000):
            slots = np.r_[rng.permutation(lottery[0]), rng.permutation(lottery[1])]
            score = s[np.arange(len(s)), slots]
            pos, neg = score[y == 1, None], score[None, y == 0]
            simulated.append(np.mean(pos > neg) + .5*np.mean(pos == neg))
        self.assertAlmostEqual(value, np.mean(simulated), delta=.004)

    def test_extrema_against_exhaustive_lattice(self):
        rng = np.random.default_rng(6987)
        n = 240
        for _ in range(10):
            q = rng.multinomial(n, [.23, .38, .39])
            p = rng.integers(n//3, 2*n//3)
            z = np.array([(i, j, p-i-j) for i in range(q[0]+1) for j in range(q[1]+1)
                          if 0 <= p-i-j <= q[2]]) / n
            d = CouplingDomain.make(p/n, q/n)
            b = rng.random((3, 3))
            values = d.auc(b, z)
            lo, hi, x_lo, x_hi = d.auc_extrema(b)
            self.assertLessEqual(lo, values.min() + 1e-12)
            self.assertGreaterEqual(hi, values.max() - 1e-12)
            self.assertLess(values.min() - lo, .01)
            self.assertLess(hi - values.max(), .01)
            for x in (x_lo, x_hi):
                self.assertAlmostEqual(x.sum(), d.positive)
                self.assertTrue(np.all(x >= -1e-12) and np.all(x <= d.offset + 1e-12))

    def test_sensitivity_invariant_to_common_monotone_map(self):
        source = np.array([[.2, .4, .1], [.7, .9, .6]])
        target = np.array([[.3, .9, .7], [.5, .1, .7]])
        a = RankReference.fit(source).percentile(target)
        b = RankReference.fit(np.exp(source)).percentile(np.exp(target))
        np.testing.assert_allclose(a, b)

    def test_selection_excludes_constant_and_dominated_models(self):
        metrics = [[.5, 0, .5, 0, .23], [.57, .09, .62, .24, .24], [.58, .07, .63, .2, .22]]
        chosen, eligible = choose(metrics, baseline_independence=.62)
        np.testing.assert_array_equal(eligible, [False, True, True])
        self.assertEqual(chosen, 2)


if __name__ == "__main__":
    unittest.main()
