"""Exact performance and ranking frontiers for binary labels and three offsets."""

from dataclasses import dataclass

import numpy as np

from evaluation import OFFSET_PROBABILITIES


@dataclass(frozen=True)
class Quadratic:
    constant: np.ndarray
    linear: np.ndarray
    matrix: np.ndarray

    def __sub__(self, other):
        return Quadratic(self.constant - other.constant, self.linear - other.linear,
                         self.matrix - other.matrix)

    def __neg__(self):
        return Quadratic(-self.constant, -self.linear, -self.matrix)

    def mean(self):
        return Quadratic(self.constant.mean(0, keepdims=True), self.linear.mean(0, keepdims=True),
                         self.matrix.mean(0, keepdims=True))

    def evaluate(self, z):
        return (self.constant + np.einsum('...i,...i->...', self.linear, z)
                + np.einsum('...i,...ij,...j->...', z, self.matrix, z))


class Frontier:
    """One stratum per prior, with total variation measured in the minority class."""

    def __init__(self, positive, offset=OFFSET_PROBABILITIES, reference=None):
        p = np.atleast_1d(np.asarray(positive, dtype=float))[:, None]
        q = np.broadcast_to(np.asarray(offset, dtype=float), (len(p), 3))
        if (not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1))
            or not np.isfinite(q).all() or np.any(q < 0) or not np.allclose(q.sum(1), 1, atol=1e-12, rtol=0)):
            raise ValueError('Invalid class or offset margins')
        self.origin = p*q if reference is None else np.broadcast_to(np.asarray(reference, dtype=float), q.shape)
        if (not np.isfinite(self.origin).all() or np.any((self.origin < 0) | (self.origin > q))
            or not np.allclose(self.origin.sum(1), p[:, 0], atol=1e-12, rtol=0)):
            raise ValueError('Reference positive mass must be feasible for the supplied margins')
        self.minority = np.minimum(p, 1-p)
        self.normalizer = p*(1-p)
        self.offset = q
        self.lower = -self.origin / self.minority
        self.upper = (q - self.origin) / self.minority

    def polynomial(self, cells):
        b = np.asarray(cells, dtype=float)
        pos, neg = self.origin, self.offset - self.origin
        sym = b + b.swapaxes(-1, -2)
        constant = np.einsum('ui,uij,uj->u', pos, b, neg) / self.normalizer[:, 0]
        linear = ((b @ self.offset[..., None] - sym @ pos[..., None])[..., 0]
                  * self.minority / self.normalizer)
        matrix = -.5 * sym * (self.minority**2 / self.normalizer)[..., None]
        return Quadratic(constant, linear, matrix)

    def bounded(self, poly, radius=1., common=False):
        if not 0 <= radius <= 1:
            raise ValueError('Total-variation radius must be in [0, 1]')
        lower, upper = np.maximum(self.lower, -radius), np.minimum(self.upper, radius)
        if common:
            lower, upper = lower.max(axis=0, keepdims=True), upper.min(axis=0, keepdims=True)
            poly = poly.mean()
        values, witness = minimize_box(poly, lower, upper)
        return float(values.mean()), witness

    def positive_mass(self, witness):
        return self.origin + self.minority*witness

    def critical(self, poly, threshold, common=False, precision=1e-7):
        """Return the first radius with min score <= threshold and its witness."""
        if not np.isfinite(threshold) or not 1e-12 <= precision <= 1.:
            raise ValueError('Specify a finite threshold and precision in [1e-12, 1]')
        if poly.constant.mean() <= threshold + 1e-12:
            return 0., np.zeros((1 if common else len(self.origin), 3))
        value, witness = self.bounded(poly, common=common)
        if value > threshold + 1e-12:
            return np.inf, None
        lo, hi = 0., 1.
        while hi - lo > precision:
            mid = (lo + hi) / 2
            value, point = self.bounded(poly, mid, common)
            if value <= threshold + 1e-12:
                hi, witness = mid, point
            else:
                lo = mid
        return hi, witness


def minimize_box(poly, lower, upper):
    """Minimize on the zero-sum plane intersected with a three-dimensional box."""
    count = len(poly.constant)
    best = poly.constant.copy()
    witness = np.zeros((count, 3))

    def consider(z, feasible):
        v = poly.evaluate(z)
        improved = feasible & (v < best)
        best[improved] = v[improved]
        witness[improved] = z[improved]

    for fixed in range(3):
        j, k = (fixed + 1) % 3, (fixed + 2) % 3
        for bound in (lower[:, fixed], upper[:, fixed]):
            left = np.maximum(lower[:, j], -bound - upper[:, k])
            right = np.minimum(upper[:, j], -bound - lower[:, k])
            possible = left <= right + 1e-12
            base = np.zeros_like(witness)
            base[:, fixed], base[:, k] = bound, -bound
            h = poly.matrix
            slope = poly.linear[:, j] - poly.linear[:, k] + 2*((h[:, j] - h[:, k])*base).sum(1)
            curvature = 2*(h[:, j, j] + h[:, k, k] - 2*h[:, j, k])
            stationary = np.divide(-slope, curvature, out=left.copy(), where=curvature > 0)
            for coord in (left, right, np.clip(stationary, left, right)):
                z = base.copy()
                z[:, j] = coord
                z[:, k] -= coord
                consider(z, possible)

    transform = np.array([[1., 0.], [0., 1.], [-1., -1.]])
    h = 2 * (transform.T @ poly.matrix @ transform)
    slope = poly.linear @ transform
    det = h[:, 0, 0]*h[:, 1, 1] - h[:, 0, 1]*h[:, 1, 0]
    exists = (det > 0) & (h[:, 0, 0] > 0)
    x = np.divide(h[:, 0, 1]*slope[:, 1] - h[:, 1, 1]*slope[:, 0], det,
                  out=np.zeros(count), where=exists)
    y = np.divide(h[:, 1, 0]*slope[:, 0] - h[:, 0, 0]*slope[:, 1], det,
                  out=np.zeros(count), where=exists)
    z = np.column_stack((x, y, -x-y))
    consider(z, exists & ((z >= lower-1e-12) & (z <= upper+1e-12)).all(axis=1))
    return best, witness
