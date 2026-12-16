"""Exact empirical coupling evaluation for two classes and three offsets."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.special import expit


METRICS = ("worst_auroc", "coupling_gap", "independence_auroc", "sensitivity", "certified_brier")
GOALS = np.array([1, -1, 1, -1, -1])
OFFSET_PROBABILITIES = np.array([.4, .2, .4])


@dataclass(frozen=True)
class CouplingDomain:
    positive: float
    offset: np.ndarray
    vertices: np.ndarray

    @classmethod
    def make(cls, positive, offset=OFFSET_PROBABILITIES):
        q = np.array(offset, dtype=float)
        if q.shape != (3,) or not np.isfinite(q).all() or np.any(q < 0) or abs(q.sum() - 1) > 1e-12:
            raise ValueError("Expected three nonnegative offset masses that sum to one.")
        if not 0 < positive < 1:
            raise ValueError("Both classes must have positive mass.")
        vertices = []
        for i, j in combinations(range(3), 2):
            k = 3 - i - j
            for a, b in product((0, 1), repeat=2):
                x = np.zeros(3)
                x[i], x[j] = a*q[i], b*q[j]
                x[k] = positive - x[i] - x[j]
                if -1e-14 <= x[k] <= q[k] + 1e-14:
                    x[k] = np.clip(x[k], 0, q[k])
                    if not any(np.max(abs(x - v)) <= 1e-14 for v in vertices):
                        vertices.append(x)
        return cls(float(positive), q, np.array(vertices))

    def auc(self, pair_auc, positive_mass):
        x = np.asarray(positive_mass)
        return np.sum((x @ pair_auc) * (self.offset - x), axis=-1) / (self.positive * (1 - self.positive))

    def auc_extrema(self, pair_auc):
        """Check vertices, 1D stationary points and the 2D stationary point."""
        first = pair_auc @ self.offset
        symmetric = pair_auc + pair_auc.T
        candidates = list(self.vertices)
        # Testing all vertex segments includes every polygon edge and also covers a line segment.
        for a, b in combinations(self.vertices, 2):
            direction = b - a
            linear = direction @ (first - symmetric @ a)
            curvature = direction @ symmetric @ direction
            if curvature != 0:
                t = linear / curvature
                if 0 < t < 1:
                    candidates.append(a + t*direction)
        basis = np.array([[1., 0.], [0., 1.], [-1., -1.]])
        origin = np.array([0., 0., self.positive])
        hessian = basis.T @ symmetric @ basis
        rhs = basis.T @ (first - symmetric @ origin)
        # A singular stationary set, if present, has an equivalent boundary point.
        try:
            x = origin + basis @ np.linalg.solve(hessian, rhs)
        except np.linalg.LinAlgError:
            x = None
        if x is not None and np.all((x >= 0) & (x <= self.offset)):
            candidates.append(x)
        points = np.asarray(candidates)
        values = self.auc(pair_auc, points)
        lo, hi = values.argmin(), values.argmax()
        return float(values[lo]), float(values[hi]), points[lo], points[hi]

    def worst_loss(self, conditional_loss):
        mass = np.stack((self.offset - self.vertices, self.vertices), axis=1)
        values = np.einsum("vyd,yd->v", mass, conditional_loss)
        worst = values.argmax()
        return float(values[worst]), self.vertices[worst]

    def directional(self, strength=.35):
        independent = self.positive * self.offset
        early_room = min(self.offset[0] - independent[0], independent[2])
        late_room = min(self.offset[2] - independent[2], independent[0])
        desired = strength * min(self.positive, 1 - self.positive)
        direction = np.array([1., 0., -1.])
        return np.array([independent + min(desired, early_room)*direction, independent,
                         independent - min(desired, late_room)*direction])


def pairwise_auc(y, scores):
    """AUC for each combination of positive and negative offsets, with half credit for ties."""
    n, p = scores[y == 0], scores[y == 1]
    b = np.empty((3, 3))
    for j, negative in enumerate(n.T):
        ordered = np.sort(negative)
        left = np.searchsorted(ordered, p, side="left")
        right = np.searchsorted(ordered, p, side="right")
        b[:, j] = (left + right).mean(axis=0) / (2*len(n))
    return b


@dataclass(frozen=True)
class RankReference:
    """A single shared CDF, fitted to development scores for all offsets."""

    scores: np.ndarray
    cumulative: np.ndarray

    @classmethod
    def fit(cls, scores, offset=OFFSET_PROBABILITIES):
        flat = scores.ravel()
        order = np.argsort(flat, kind="stable")
        weights = np.broadcast_to(offset / len(scores), scores.shape).reshape(-1)
        return cls(flat[order], np.r_[0., weights[order].cumsum()])

    def percentile(self, score):
        left = np.searchsorted(self.scores, score, side="left")
        right = np.searchsorted(self.scores, score, side="right")
        return .5 * (self.cumulative[left] + self.cumulative[right])


def evaluate_unit(y, scores, probability, percentile, domain=None):
    """The three arrays are paired N×3 outputs of the same frozen predictor."""
    if scores.shape != probability.shape or scores.shape != percentile.shape or scores.shape != (len(y), 3):
        raise ValueError("Expected three aligned N×3 score matrices.")
    if not all(np.isfinite(a).all() for a in (scores, probability, percentile)):
        raise ValueError("Nonfinite evaluation scores.")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Each test unit must contain both binary labels.")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Brier risk requires positive-class probabilities in [0, 1].")
    domain = CouplingDomain.make(y.mean()) if domain is None else domain
    b = pairwise_auc(y, scores)
    worst, best, x_worst, x_best = domain.auc_extrema(b)
    loss = np.stack([np.mean((probability[y == c] - c)**2, axis=0) for c in (0, 1)])
    risk, x_risk = domain.worst_loss(loss)
    same, independent, reverse = domain.auc(b, domain.directional())
    sensitivity = np.ptp(percentile[:, domain.offset > 0], axis=1).mean()
    return dict(zip(METRICS, (worst, best - worst, independent, sensitivity, risk)),
                best_auroc=best, same_auroc=same, reverse_auroc=reverse,
                extra_beyond_three=min(same, independent, reverse) - worst,
                positive_mass=domain.positive, auc_cells=b, loss_cells=loss,
                worst_positive=x_worst, best_positive=x_best, risk_positive=x_risk)


def calibrated(logits, parameters):
    slope, bias = parameters
    return expit(slope*logits + bias)


def pareto_mask(values, tolerance=1e-10):
    oriented = np.asarray(values) * GOALS
    return np.array([not np.any(np.all(oriented >= v - tolerance, axis=1)
                               & np.any(oriented > v + tolerance, axis=1)) for v in oriented])


def choose(values, baseline_independence, tolerance=.01):
    """Minimize maximum normalized regret among eligible Pareto candidates."""
    values = np.asarray(values)
    eligible = (values[:, 2] >= baseline_independence - tolerance) & (values[:, 2] > .5)
    if not eligible.any():
        eligible = values[:, 2] > .5
    if not eligible.any():
        raise ValueError("No candidate exceeds chance on development independence AUROC.")
    indices = np.flatnonzero(eligible)
    oriented = values[eligible] * GOALS
    ideal = oriented.max(axis=0)
    span = np.ptp(oriented, axis=0)
    regret = (ideal - oriented) / np.where(span > 1e-10, span, np.inf)
    front = pareto_mask(values[eligible])
    ranks = np.flatnonzero(front)
    order = np.lexsort((indices[ranks], -oriented[ranks, 0], regret[ranks].max(axis=1)))
    return indices[ranks[order[0]]], eligible
