"""Recompute the P300 A critical coupling from the two matrices in the paper."""

from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src" / "mce"))
from compare_coupling_baselines import solve, clipped
from frontier import Frontier
from frontier_radius_paths import RadiusPaths

# Published block averages for all-offset ridge minus associated ridge.
# Rows and columns are early, center, late. The two matrices use different splits.
SOURCE = np.array([[344, -3645, -7791], [11522, 6752, 2669], [21929, 17456, 12666]]) / 112000
TEST = np.array([[-4435, -10426, -17386], [13332, 6755, -1546], [33431, 26940, 18218]]) / 160000


def reproduce():
    q = np.array([.4, .2, .4])
    domain = Frontier([1 / 6], q)
    src = domain.polynomial(SOURCE[None])
    lo, hi = clipped(domain.lower[0], domain.upper[0], 1.)
    threshold = np.array([-.02])
    radius, witness = RadiusPaths(lo, hi, 1.).critical(src, threshold)
    z = witness[0]
    np.testing.assert_allclose(src.evaluate(witness), threshold, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.abs(z).sum() / 2, radius[0], atol=1e-10)
    pos = domain.positive_mass(witness)[0]
    joint = np.stack([pos, q - pos])
    assert joint.min() >= -1e-12
    np.testing.assert_allclose(joint.sum(axis=1), [1/6, 5/6], atol=1e-12)
    np.testing.assert_allclose(joint.sum(axis=0), q, atol=1e-12)
    estimates = {}
    for method in ('three', 'five', 'grid21', 'grid81', 'boundary21', 'exact_bisection', 'exact_paths'):
        floor, _, roots, _ = solve(src, threshold[None], lo, hi, 1., method)
        r = float(roots[0, 0])
        estimates[method] = dict(min_gap=float(floor[0]), radius=r if np.isfinite(r) else None)

    # Only the frozen witness is evaluated on test data. No test-time search.
    test = domain.polynomial(TEST[None])
    held = float(test.evaluate(witness)[0])
    np.testing.assert_allclose(held, (q+z) @ TEST @ (q-z/5), atol=1e-12)
    return dict(source_gap_at_independence=float(src.constant[0]),
                threshold=float(threshold[0]), radius=float(radius[0]), z=z.tolist(),
                joint_target_then_nontarget=np.maximum(joint, 0).tolist(),
                test_gap_at_independence=float(test.constant[0]), test_gap_at_witness=held,
                source_methods=estimates)


if __name__ == '__main__':
    print(json.dumps(reproduce(), indent=2, allow_nan=False))
