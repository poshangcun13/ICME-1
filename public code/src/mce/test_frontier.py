import unittest

import numpy as np

from evaluation import CouplingDomain
from frontier import Frontier


class FrontierTests(unittest.TestCase):
    def test_affine_drop_and_chance_radii(self):
        domain = Frontier(.5)
        cells = np.array([[.8], [.6], [.4]]) * np.ones((1, 1, 3))
        objective = domain.polynomial(cells)
        self.assertAlmostEqual(domain.bounded(objective)[0], .44)
        for threshold, expected in ((.55, .125), (.50, .25)):
            radius, witness = domain.critical(objective, threshold)
            self.assertAlmostEqual(radius, expected, places=6)
            self.assertAlmostEqual(objective.evaluate(witness)[0], threshold, places=6)
        self.assertEqual(domain.critical(objective, .61)[0], 0.)
        self.assertTrue(np.isposinf(domain.critical(objective, .43)[0]))

    def test_ranking_uses_same_assignment(self):
        domain = Frontier(.5)
        a = domain.polynomial(np.array([[.9], [.6], [.5]]) * np.ones((1, 1, 3)))
        b = domain.polynomial(np.array([[.61], [.63], [.65]]) * np.ones((1, 1, 3)))
        value, witness = domain.bounded(a-b)
        self.assertAlmostEqual((a-b).constant[0], .05)
        self.assertAlmostEqual(value, -.126)
        self.assertAlmostEqual(domain.critical(a-b, 0.)[0], .05/.44, places=6)
        self.assertAlmostEqual(value, (a.evaluate(witness) - b.evaluate(witness))[0])
        self.assertNotAlmostEqual(value, domain.bounded(a)[0] - domain.bounded(b)[0])

    def test_matches_original_unrestricted_solver_and_clipped_polytopes(self):
        rng = np.random.default_rng(853)
        for offset in ((.4, .2, .4), (0, .5, .5), (0, 0, 1)):
            priors = np.array([.04, 1/6, .5, .63, .98])
            domain = Frontier(priors, offset)
            case = rng.random((len(priors), 3, 3))
            poly = domain.polynomial(case)
            for r in (0., .02, .2, .61, 1.):
                lo = domain.positive_mass(np.maximum(domain.lower, -r))
                hi = domain.positive_mass(np.minimum(domain.upper, r))
                values = []
                for n, prior in enumerate(priors):
                    active = (hi[n]-lo[n]).sum()
                    residual = prior-lo[n].sum()
                    if active < 1e-12 or min(residual, active-residual) < 1e-12:
                        x = lo[n] if residual < 1e-12 else hi[n]
                        val = CouplingDomain.make(prior, offset).auc(case[n], x)
                    else:
                        restricted = CouplingDomain.make(residual/active, (hi[n]-lo[n])/active)
                        vertices = lo[n] + active*restricted.vertices
                        wrapped = CouplingDomain(prior, np.asarray(offset), vertices)
                        val = wrapped.auc_extrema(case[n])[0]
                    values.append(val)
                observed, witness = domain.bounded(poly, r)
                np.testing.assert_allclose(poly.evaluate(witness), values, atol=1e-12)
                self.assertAlmostEqual(observed, np.mean(values))
                self.assertGreaterEqual(domain.bounded(poly, r, common=True)[0]+1e-12, observed)
