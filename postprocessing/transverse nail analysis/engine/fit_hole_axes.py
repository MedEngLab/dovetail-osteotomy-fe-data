"""Fit common axes to the two coaxial cylindrical portions of screw-hole surfaces.

Uses actual plate-side CONTA174/TARGE170 surface nodes, NEVER stress to select holes.
The surface can include a fillet and planar shoulder; a two-radius approximation
is only accepted when residuals and both populated cylindrical bands support it.
Python: NumPy + SciPy. Pure geometry fit; testable independently of ANSYS.
"""
import numpy as np
from scipy.optimize import least_squares


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12: raise ValueError('Zero axis vector')
    return v / n


def basis(axis):
    w = normalize(axis)
    helper = np.eye(3)[np.argmin(abs(w))]
    u = normalize(np.cross(w, helper))
    return u, normalize(np.cross(w, u)), w


def principal_axis_candidates(xyz, normals=None):
    """Unoriented geometric candidates, independent of stress values."""
    x = np.asarray(xyz)
    candidates = [np.eye(3)[i] for i in range(3)]
    if normals is not None and len(normals) >= 10:
        n = np.asarray(normals)
        n = n[np.all(np.isfinite(n), axis=1)]
        n = n[np.linalg.norm(n, axis=1) > 1e-12]
        if len(n) >= 10:
            e, v = np.linalg.eigh((normalize_rows(n).T @ normalize_rows(n))/len(n))
            candidates += [v[:, i] for i in range(3)]
    _, _, vt = np.linalg.svd(x - np.mean(x, axis=0), full_matrices=False)
    candidates += [v for v in vt]
    result = []
    for cand in candidates:
        a = normalize(cand)
        if not any(abs(np.dot(a, b)) > 0.995 for b in result): result.append(a)
    return result


def normalize_rows(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def fit_start(points, anchor, initial_axis):
    u, v, w = basis(initial_axis)
    P = np.asarray(points) - anchor
    # Parameters: two lateral center offsets, two axis tilts, two radii (mm).
    def geometry(params):
        d0, d1, t0, t1, r0, r1 = params
        axis = normalize(w + t0*u + t1*v)
        center = anchor + d0*u + d1*v
        q = P - (center-anchor)
        radial = np.linalg.norm(q - np.outer(q@axis, axis), axis=1)
        return radial, axis, center
    radial0, _, _ = geometry([0,0,0,0,1,1])
    a, b = np.quantile(radial0, [0.23, 0.82])
    if b-a < 0.15: b = a+0.15
    def residual(params):
        rad, _, _ = geometry(params)
        # Assign each point to the nearer of the two coaxial radii.
        return np.where(abs(rad-params[4]) <= abs(rad-params[5]), rad-params[4], rad-params[5])
    x0 = [0.,0.,0.,0.,max(.1,a),max(.25,b)]
    # Bounds prevent unconstrained axis flip and vanishing/nonphysical radii.
    upper_radius = max(20., 2*np.max(radial0))
    result = least_squares(residual, x0, loss='soft_l1', f_scale=.12,
                           bounds=([-5,-5,-.6,-.6,.05,.05],
                                   [5,5,.6,.6,upper_radius,upper_radius]), max_nfev=250)
    rad, axis, center = geometry(result.x)
    r = np.sort(result.x[4:6]); residuals = np.minimum(abs(rad-r[0]), abs(rad-r[1]))
    count = [int(np.sum(abs(rad-r[j]) < abs(rad-r[1-j]))) for j in range(2)]
    return {'center': center, 'axis': axis, 'radii': r, 'residuals': residuals,
            'counts': count, 'cost': float(np.median(residuals)),
            'success': bool(result.success)}


def fit_two_coaxial_cylinders(points_mm, face_normals=None, anchor_mm=None):
    """Return geometry fit and explicit diagnostic status for one screw hole.

    center_mm is near contact-region midpoint, not necessarily the plate midplane.
    axis direction has arbitrary sign. No inferred dimension is silently trusted.
    """
    points = np.unique(np.asarray(points_mm, dtype=float), axis=0)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 24:
        raise ValueError('Need >=24 actual 3D contact-surface nodes')
    anchor = np.asarray(anchor_mm if anchor_mm is not None else
                        (np.min(points,axis=0)+np.max(points,axis=0))/2, dtype=float)
    trial = [fit_start(points, anchor, a) for a in principal_axis_candidates(points, face_normals)]
    # Favor low residual, while discouraging fits that allocate almost no data to one radius.
    trial.sort(key=lambda x: x['cost'] + 0.3 * (min(x['counts']) < 0.08*len(points)))
    best = trial[0]
    r0, r1 = best['radii']
    separation = float(r1-r0)
    # Diagnostics are conservative heuristics, not proof of ideal concentricity.
    sufficient_two_radii = bool(separation >= .3 and min(best['counts']) >= .08*len(points))
    accurate = bool(np.median(best['residuals']) <= .25 and
                    np.quantile(best['residuals'],.9) <= .65)
    status = 'review_required' if not (sufficient_two_radii and accurate) else 'candidate_pass_review_visual'
    return {'center_mm': best['center'].tolist(),
            'axis': best['axis'].tolist(),
            'inner_radius_mm': float(r0), 'outer_radius_mm': float(r1),
            'median_radial_residual_mm': float(np.median(best['residuals'])),
            'p90_radial_residual_mm': float(np.quantile(best['residuals'],.90)),
            'radius_separation_mm': separation, 'assigned_points_per_radius': best['counts'],
            'contact_nodes': int(len(points)), 'two_radii_resolved': sufficient_two_radii,
            'fit_status': status, 'geometry_fit_only': True}
