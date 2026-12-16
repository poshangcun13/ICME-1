"""Checks for the theoretical threshold and empirical matched-margin calculations."""

import unittest

import numpy as np
from scipy.stats import norm

from linear_mechanism import Q, contrasts, gaussian_scores
from common import Trials
from margin_audit import assignment_probabilities, expected_auc


class MechanismTests(unittest.TestCase):
    def test_gaussian_sign_at_threshold_for_nonorthogonal_directions(self):
        u = np.array([.35, .75, -.12])
        g = np.array([.63, .13, .35])
        boundary = np.linalg.norm(u) / np.linalg.norm(g)
        for b, sign in ((.8 * boundary, 1), (boundary, 0), (1.2 * boundary, -1)):
            prediction = gaussian_scores(u, b*g, u + b*g)[2]
            if sign == 0:
                self.assertAlmostEqual(prediction, .5, places=14)
            else:
                self.assertGreater(sign * (prediction - .5), 0)

    def test_leading_quadratic_interaction(self):
        u, g = np.array([.8, .2]), np.array([.4, 1.3])
        a = np.linalg.norm(u)
        orth = g - (g @ u) * u / a**2
        coefficient = 2*np.sqrt(2)*norm.pdf(np.sqrt(2)*a)*np.dot(orth, orth)/a
        b = 1e-4
        assoc = gaussian_scores(u, b*g, u + b*g)
        ind = gaussian_scores(u, b*g, u)
        interaction = assoc[0] - assoc[2] - ind[0] + ind[2]
        self.assertAlmostEqual(interaction / b**2, coefficient, delta=1e-3)

    def test_expected_odd_shift_for_unequal_group_priors(self):
        rng = np.random.default_rng(2)
        y = np.array([0]*16 + [1]*4 + [0]*6 + [1]*14)
        block = np.repeat([0, 1], 20)
        wave = rng.standard_normal((len(y), 3, 2, 4))
        convention = Trials(wave, y, block, block)
        baseline, slope = contrasts(convention)
        strength = .35
        delta = strength*np.array([1, 0, -1])
        actual_weights = np.broadcast_to(np.array(Q), wave.shape[:2]).copy()
        for group in (0, 1):
            rows = block == group
            p = y[rows].mean()
            actual_weights[rows & (y == 1)] += delta*min(p, 1-p)/p
            actual_weights[rows & (y == 0)] -= delta*min(p, 1-p)/(1-p)
        expectation = np.einsum("nsct,ns->nct", wave, actual_weights).reshape(len(y), -1)
        hand = (expectation[y == 1].mean(0) - expectation[y == 0].mean(0))/2
        np.testing.assert_allclose(baseline + strength*slope, hand, atol=1e-12)

    def test_weighted_empirical_pair_auc_matches_explicit_comparisons(self):
        rng = np.random.default_rng(12)
        y = np.array([1]*13 + [0]*27)
        scores = rng.integers(-3, 4, (len(y), 3))
        probability = assignment_probabilities(y, np.zeros(len(y), dtype=int), -.35)
        np.testing.assert_allclose(probability.sum(axis=0), [16, 8, 16])
        np.testing.assert_allclose(probability.sum(axis=1), 1.)
        p, n = scores[y == 1].ravel(), scores[y == 0].ravel()
        pair_mass = np.outer(probability[y == 1].ravel(), probability[y == 0].ravel())
        pair_value = (p[:, None] > n).astype(float) + .5*(p[:, None] == n)
        self.assertAlmostEqual(expected_auc(y, scores, probability), np.sum(pair_mass*pair_value)/pair_mass.sum())


if __name__ == "__main__":
    unittest.main()
