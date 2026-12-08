"""Quadratic interface pairing and small-motion decomposition.

Adapted, with explicit provenance, from user-supplied Subbu files:
``interface_metrics.py`` (tri6 surface geometry / projection) and
``metric_math.py`` (paired-interface normal and tangent decomposition).

Only these micromotion-related routines are included; no unrelated Subbu
postprocessing is imported or executed. All spatial coordinates are in mm.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def tri6_shape(rs):
    """Return six quadratic shape functions and their in-plane derivatives."""
    r, s = np.asarray(rs, dtype=float)
    L = np.array([1 - r - s, r, s])
    dL = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    N = np.empty(6)
    D = np.empty((6, 2))
    N[:3] = L * (2 * L - 1)
    D[:3] = (4 * L - 1)[:, None] * dL
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        N[k] = 4 * L[a] * L[b]
        D[k] = 4 * (L[a] * dL[b] + L[b] * dL[a])
    return N, D


def canonical_tri6(connectivity):
    """Decode the triangular degeneration used for CONTA174 in this model.

    ANSYS contact connectivity is (a,b,c,c,ab,bc,c,ca) for a tri6 face.
    The output is (a,b,c,ab,bc,ca). Reject unexpected topologies.
    """
    a = np.asarray(connectivity, dtype=np.int64)
    if len(a) < 8 or not (a[2] == a[3] == a[6]):
        raise ValueError('Unexpected CONTA174 connectivity; expected degenerate 8-node tri6')
    a = a[[0, 1, 2, 4, 5, 7]]
    if len(np.unique(a)) != 6 or np.any(a <= 0):
        raise ValueError('Invalid six-node contact-triangle connectivity')
    return a


def plane_fit(points, direction):
    """Fit common interface plane, oriented from host to graft."""
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError('At least 3 XYZ points required to fit interface plane')
    center = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - center, full_matrices=False)
    normal = vt[-1]
    direction = np.asarray(direction, dtype=float)
    if np.linalg.norm(direction) <= 1e-12:
        raise ValueError('Host-to-graft orientation is not defined')
    if np.dot(normal, direction) < 0:
        normal = -normal
    u = vt[0] - normal * np.dot(vt[0], normal)
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    residual = (x - center) @ normal
    return center, normal, np.column_stack([u, v]), {
        'plane_rms_mm': float(np.sqrt(np.mean(residual ** 2))),
        'plane_max_abs_mm': float(np.max(np.abs(residual))),
    }


def invert_tri6(projected_nodes, query, *, tolerance=1e-7):
    """Invert projected curved quadratic triangle; reject outside points."""
    x = np.asarray(projected_nodes, dtype=float)
    q = np.asarray(query, dtype=float)
    try:
        rs = np.linalg.solve(np.column_stack([x[1]-x[0], x[2]-x[0]]), q-x[0])
    except np.linalg.LinAlgError:
        return None
    if min(1-rs.sum(), rs[0], rs[1]) < -.5:
        return None
    for _ in range(20):
        N, D = tri6_shape(rs)
        res = N @ x - q
        if np.linalg.norm(res) <= tolerance:
            break
        try:
            step = np.linalg.solve(x.T @ D, res)
        except np.linalg.LinAlgError:
            return None
        rs -= step
        if np.linalg.norm(rs) > 10:
            return None
    N, _ = tri6_shape(rs)
    error = float(np.linalg.norm(N @ x - q))
    bary = np.array([1-rs.sum(), rs[0], rs[1]])
    if error > tolerance or bary.min() < -1e-8 or bary.max() > 1+1e-8:
        return None
    return N, error


class OpposingSurface:
    """Projection + isoparametric interpolation on a nonmatching target mesh.

    Uses KD-tree broad-phase candidates for speed. Actual acceptance is always
    by quadratic isoparametric inversion, NOT by nearest-node displacement.
    """
    def __init__(self, tri_coordinates, element_ids, plane_center, basis):
        self.coordinates = np.asarray(tri_coordinates, dtype=float)
        self.element_ids = np.asarray(element_ids, dtype=np.int64)
        self.center = np.asarray(plane_center, dtype=float)
        self.basis = np.asarray(basis, dtype=float)
        self.xy = (self.coordinates-self.center) @ self.basis
        extent = np.ptp(self.xy, axis=1)
        self.low = self.xy.min(axis=1) - .2 * extent - 1e-7
        self.high = self.xy.max(axis=1) + .2 * extent + 1e-7
        self.midpoint = .5 * (self.low+self.high)
        self.broad_radius = float(np.max(np.linalg.norm(.5 * (self.high-self.low), axis=1)) + 1e-7)
        self.tree = cKDTree(self.midpoint)

    def pair(self, queries):
        targets = np.full(len(queries), -1, dtype=np.int64)
        shape = np.zeros((len(queries), 6))
        residual = np.full(len(queries), np.nan)
        for i, x in enumerate(queries):
            q = (np.asarray(x) - self.center) @ self.basis
            possible = self.tree.query_ball_point(q, r=self.broad_radius)
            possible = [j for j in possible if np.all(q >= self.low[j]) and np.all(q <= self.high[j])]
            possible.sort(key=lambda j: self.element_ids[j])
            for k in possible:
                result = invert_tri6(self.xy[k], q)
                if result is not None:
                    N, error = result
                    targets[i] = k
                    shape[i] = N
                    residual[i] = error
                    break
        return targets, shape, residual


def paired_increment(xa, xb, ua_pre, ub_pre, ua_end, ub_end, normal):
    """Relative motion between preload and final states, at paired material points.

    n points from host to graft. Positive signed opening is separation;
    negative signed opening is closure. Tangential is a nonnegative magnitude.
    This is a fixed-reference-normal small-motion decomposition, not the
    solver's accumulated frictional sliding or contact GAP variable.
    """
    xa, xb, ua_pre, ub_pre, ua_end, ub_end = map(np.asarray, (xa, xb, ua_pre, ub_pre, ua_end, ub_end))
    if any(a.shape != xa.shape for a in (xb, ua_pre, ub_pre, ua_end, ub_end)) or xa.ndim != 2 or xa.shape[1] != 3:
        raise ValueError('Expected matching Nx3 geometry and displacement arrays')
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    delta = (ub_end-ub_pre) - (ua_end-ua_pre)
    signed = delta @ n
    tang = delta - signed[:, None] * n
    dx = xb-xa
    gap = dx @ n
    mismatch = np.linalg.norm(dx - gap[:, None]*n, axis=1)
    if not np.all(np.isfinite(signed)) or not np.all(np.isfinite(tang)):
        raise ValueError('Nonfinite relative micromotion')
    return {
        'normal_increment_mm': signed,
        'tangential_increment_mm': np.linalg.norm(tang, axis=1),
        'tangential_increment_vector_mm': tang,
        'reference_gap_mm': gap,
        'reference_projected_mismatch_mm': mismatch,
    }
