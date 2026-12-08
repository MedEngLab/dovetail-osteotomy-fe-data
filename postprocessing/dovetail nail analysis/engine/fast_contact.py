"""Seven-point contact quadrature with reusable reference-element constants.

Same six-node geometry, three corner pressures, quadrature rule, orientation,
units and ordered accumulation as loadshare_math.contact_quad_tri6. Only the
reference shape tables and independent point operations are consolidated.
No mesh, displacement or result data persist between calls or runs.
"""
import numpy as np
from loadshare_surface import tri6_shape, quadrature_tri6


_Q, _W = quadrature_tri6()
_N = tuple(tri6_shape(uv)[0] for uv in _Q)
_D = tuple(tri6_shape(uv)[1] for uv in _Q)
_L = tuple(np.asarray([1-uv.sum(), uv[0], uv[1]]) for uv in _Q)
for _array in (_Q, _W, *_N, *_D, *_L):
    _array.setflags(write=False)


def contact_quad_tri6(nodes_mm, pressure_MPa, orientation, origin_mm):
    """Return the original force, moment, area and all seven pressure samples."""
    x = np.asarray(nodes_mm, float)
    pressure = np.asarray(pressure_MPa, float)
    n = np.asarray(orientation, float)
    n = n / np.linalg.norm(n)
    if x.shape != (6, 3) or pressure.shape != (3,) or not np.all(np.isfinite(pressure)) or (pressure < 0).any():
        raise ValueError('Six-node face and three nonnegative corner pressures required')
    # Keep each small matrix product and norm in its original evaluation order.
    jacobians = np.asarray([x.T @ deriv for deriv in _D])
    vectors = np.cross(jacobians[:, :, 0], jacobians[:, :, 1])
    scales = np.asarray([np.linalg.norm(vector) for vector in vectors])
    if (scales < 1e-12).any():
        raise ValueError('Degenerate contact face')
    vectors *= np.asarray([np.sign(np.dot(vector, n)) for vector in vectors])[:, None]
    pressures = np.asarray([float(np.dot(bary, pressure)) for bary in _L])
    xyz = np.asarray([shape @ x for shape in _N])
    forces = _W[:, None] * pressures[:, None] * vectors
    moments = np.cross(xyz - np.asarray(origin_mm), forces) / 1000.0
    areas = _W * scales
    f_total = np.zeros(3)
    m_total = np.zeros(3)
    area = 0.0
    # Sequential additions retain the original seven-point reduction order.
    for force, moment, part in zip(forces, moments, areas):
        f_total += force
        m_total += moment
        area += part
    samples = [(point, float(p), dA) for point, p, dA in zip(xyz, pressures, areas)]
    return f_total, m_total, area, samples
