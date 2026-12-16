"""Direct critical radii for a batch of quadratic objectives on one common coupling domain."""

from itertools import combinations, product

import numpy as np


EPS = 1e-12


def first_crossing(a, b, c, start, stop):
    """First point in each closed interval where a*t**2+b*t+c <= 0."""
    a, b, c, start, stop = np.broadcast_arrays(a, b, c, start, stop)
    valid = start <= stop+EPS
    initial = valid & ((a*start+b)*start+c <= EPS)
    best = np.where(initial, start, np.inf)
    linear = np.abs(a) <= EPS
    root = np.divide(-c, b, out=np.full_like(c, np.nan), where=linear & (np.abs(b)>EPS))
    disc = b*b-4*a*c
    quadratic = ~linear & (disc >= -EPS)
    half = -.5*(b+np.copysign(np.sqrt(np.maximum(disc, 0)), b))
    first = np.divide(half, a, out=np.full_like(a, np.nan), where=quadratic)
    other = np.divide(c, half, out=first.copy(), where=quadratic & (half != 0))
    for candidate in (root, first, other):
        usable = valid & (candidate >= start-EPS) & (candidate <= stop+EPS)
        point = np.where(usable, np.clip(candidate, start, stop), 0.)
        usable &= ((a*point+b)*point+c <= 4*EPS)
        best = np.minimum(best, np.where(usable, point, np.inf))
    return best


def feasible_intervals(intercept, direction, lower, upper, radius):
    """Intersect all linear inequalities along z(r)=intercept+r*direction."""
    offset = np.concatenate((intercept-upper, lower-intercept, intercept, -intercept), axis=-1)
    slope = np.concatenate((direction, -direction, direction-1, -direction-1), axis=-1)
    crossing = np.divide(-offset, slope, out=np.zeros_like(offset), where=np.abs(slope)>EPS)
    start = np.maximum(0., np.where(slope < -EPS, crossing, -np.inf).max(-1))
    stop = np.minimum(radius, np.where(slope > EPS, crossing, np.inf).min(-1))
    impossible = np.any((np.abs(slope) <= EPS) & (offset > EPS), axis=-1)
    return start, np.where(impossible, -1., stop)


class RadiusPaths:
    """Vertices and stationary points trace affine paths as a box is clipped by ±r."""

    def __init__(self, lower, upper, radius):
        self.lower, self.upper, self.radius = lower, upper, radius
        bounds = [[(lower[i], 0.), (upper[i], 0.), (0., -1.), (0., 1.)] for i in range(3)]
        starts, slopes = [], []
        for i, j in combinations(range(3), 2):
            k = 3-i-j
            for (x, dx), (y, dy) in product(bounds[i], bounds[j]):
                a, b = np.zeros(3), np.zeros(3)
                a[i], a[j], a[k] = x, y, -x-y
                b[i], b[j], b[k] = dx, dy, -dx-dy
                starts.append(a)
                slopes.append(b)
        a, b = np.array(starts), np.array(slopes)
        start, stop = feasible_intervals(a, b, lower, upper, radius)
        feasible = start <= stop+EPS
        self.vertex = a[feasible], b[feasible], start[feasible], stop[feasible]
        fixed = np.repeat(np.arange(3), 4)
        axis = np.eye(3)
        self.edge_offset, self.edge_speed = np.asarray(bounds).reshape(-1, 2).T
        self.edge_base = axis[fixed]-axis[(fixed+2)%3]
        self.edge_direction = axis[(fixed+1)%3]-axis[(fixed+2)%3]

    @staticmethod
    def path_cost(poly, a, b):
        curvature = np.einsum('opi,oij,opj->op', b, poly.matrix, b)
        slope = np.einsum('opi,oi->op', b, poly.linear)
        slope += 2*np.einsum('opi,oij,opj->op', a, poly.matrix, b)
        offset = poly.constant[:, None]+np.einsum('opi,oi->op', a, poly.linear)
        offset += np.einsum('opi,oij,opj->op', a, poly.matrix, a)
        return curvature, slope, offset

    def critical(self, poly, thresholds):
        """Solve one threshold per objective and return its normalized witness."""
        radius, witness = self.critical_thresholds(poly, thresholds[None, :])
        return radius[0], witness[0]

    def critical_thresholds(self, poly, thresholds):
        """Reuse the same paths for multiple thresholds for each objective."""
        base, direction = self.edge_base, self.edge_direction
        offset, speed = self.edge_offset, self.edge_speed
        bend = 2*np.einsum('pi,oij,pj->op', direction, poly.matrix, direction)
        mixed = 2*np.einsum('pi,oij,pj->op', direction, poly.matrix, base)
        gradient = poly.linear@direction.T
        location = np.divide(-gradient-mixed*offset, bend, out=np.zeros_like(bend), where=bend>EPS)
        velocity = np.divide(-mixed*speed, bend, out=np.zeros_like(bend), where=bend>EPS)
        edge_a = offset[:, None]*base+location[..., None]*direction
        edge_b = speed[:, None]*base+velocity[..., None]*direction
        edge_start, edge_stop = feasible_intervals(edge_a,edge_b,self.lower,self.upper,self.radius)
        edge_stop = np.where(bend>EPS, edge_stop, -1.)

        a, b, start, stop = self.vertex
        intercepts = np.concatenate((np.broadcast_to(a,(len(poly.constant),*a.shape)),edge_a),axis=1)
        slopes = np.concatenate((np.broadcast_to(b,(len(poly.constant),*b.shape)),edge_b),axis=1)
        start = np.column_stack((np.broadcast_to(start,(len(poly.constant),len(a))),edge_start))
        stop = np.column_stack((np.broadcast_to(stop,(len(poly.constant),len(a))),edge_stop))
        curve, slope, cost = self.path_cost(poly,intercepts,slopes)
        radii = first_crossing(curve,slope,cost-thresholds[..., None],start,stop)
        indices = np.arange(len(poly.constant))
        chosen = radii.argmin(axis=-1)
        best = np.take_along_axis(radii,chosen[...,None],axis=-1)[...,0]
        witness = intercepts[indices,chosen]+slopes[indices,chosen]*np.where(np.isfinite(best),best,0.)[...,None]

        # At any first positive radius a threshold witness touches at least
        # one moving face. A witness with all coordinates strictly inside ±r
        # would also be feasible at a smaller radius.
        satisfied = poly.constant <= thresholds+EPS
        best[satisfied] = 0.
        witness[satisfied] = 0.
        return best, witness
