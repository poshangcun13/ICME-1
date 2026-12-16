import unittest

import numpy as np

from frontier import Frontier, Quadratic
from frontier_radius_paths import RadiusPaths


class RadiusPathTests(unittest.TestCase):
    def test_stationary_edge_below_non_grid_radius(self):
        domain = Frontier([.5])
        direction = np.array([.3, 1., 0.])
        poly = Quadratic(np.array([0.]), np.array([[-1., 0., 0.]]),
                         np.outer(direction, direction)[None])
        threshold = np.array([-.1234567])
        radius, witness = RadiusPaths(domain.lower[0],domain.upper[0],.20).critical(poly,threshold)
        np.testing.assert_allclose(radius, [0.1234567], atol=1e-10, rtol=0)
        np.testing.assert_allclose(witness[0], [.1234567,-.3*.1234567,-.7*.1234567],
                                   atol=1e-10,rtol=0)
        np.testing.assert_allclose(poly.evaluate(witness), threshold, atol=1e-10, rtol=0)

    def test_threshold_touches_quadratic_without_sign_change(self):
        domain = Frontier([.5])
        poly = Quadratic(np.array([.07**2+.03**2]), np.array([[-.14,.06,0.]]),
                         np.diag([1.,1.,0.])[None])
        radius, witness = RadiusPaths(domain.lower[0], domain.upper[0], .20).critical(poly, np.array([0.]))
        np.testing.assert_allclose(radius, [.07], atol=1e-8, rtol=0)
        np.testing.assert_allclose(poly.evaluate(witness), [0.], atol=1e-11, rtol=0)

    def test_already_failed_and_unreachable_on_a_degenerate_domain(self):
        domain = Frontier([1/6], offset=[.5,0.,.5])
        path = RadiusPaths(domain.lower[0], domain.upper[0], .20)
        poly = Quadratic(np.array([.6,.6]), np.zeros((2,3)), np.zeros((2,3,3)))
        result, witness = path.critical(poly, np.array([.61,.59]))
        self.assertEqual(result[0], 0.)
        self.assertTrue(np.isposinf(result[1]))
        np.testing.assert_allclose(witness[0], 0., atol=1e-12)


if __name__ == '__main__':
    unittest.main()
