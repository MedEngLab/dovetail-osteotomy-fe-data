"""Unit-explicit, solver-independent load sharing formulas; copied nowhere from RST.

All positions in mm, stresses in MPa=N/mm², forces in N, moments in N·m.
Only signed forces and moments are meaningful for equilibrium; report the absolute
nonnegative percentage chart only when a verified, aligned equilibrium closes.
"""
from __future__ import annotations
import numpy as np


def resultant(points_mm, forces_N, origin_mm):
    """Integrate discrete spatial forces, M=sum((x-x0) cross F)/1000 in N·m."""
    x=np.asarray(points_mm,float);f=np.asarray(forces_N,float);o=np.asarray(origin_mm,float)
    if x.ndim!=2 or x.shape[1]!=3 or x.shape!=f.shape or o.shape!=(3,):
        raise ValueError('Expected Nx3 positions/forces and an XYZ origin')
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(f)):
        raise ValueError('Nonfinite force/point data')
    return f.sum(axis=0), np.cross(x-o,f).sum(axis=0)/1000.0


def projection(force, moment, axis):
    """Signed axial force and torque, using the SAME oriented axis for all bodies."""
    a=np.asarray(axis,float);a=a/np.linalg.norm(a)
    return float(np.dot(force,a)),float(np.dot(moment,a))


def signed_fraction(value, applied):
    """Percent of independently identified applied incremental load; undefined if zero."""
    return None if applied is None or abs(applied)<1e-12 else 100*float(value)/float(applied)


def balance_percent(recovered, applied):
    return None if applied is None or abs(applied)<1e-12 else 100*abs(recovered-applied)/abs(applied)


def split_contact_force(total_N, tangential_N):
    """ANSYS CNF total = pressure contribution + tangential contribution."""
    return np.asarray(total_N,float)-np.asarray(tangential_N,float)


def contact_quad_tri6(nodes_mm, pressure_MPa, orientation, origin_mm):
    """Quadratic triangle + reconstructed *linear* corner pressure quadrature.

    This is an independent reconstructed approximation to the ANSYS contact
    traction integral, NOT an integration of saved contact Gauss point forces.
    Orientation selects the receiving body's pressure-force direction.
    Returns normal force [N], moment [N.m], geometric face area [mm²], and 7
    pressure/area/normal samples for optional contact maps.
    """
    from loadshare_surface import tri6_shape, quadrature_tri6
    x=np.asarray(nodes_mm,float);pressure=np.asarray(pressure_MPa,float)
    n=np.asarray(orientation,float);n=n/np.linalg.norm(n)
    if x.shape!=(6,3) or pressure.shape!=(3,) or not np.all(np.isfinite(pressure)) or (pressure<0).any():
        raise ValueError('Six-node face and three nonnegative corner pressures required')
    q,w=quadrature_tri6()
    f_total=np.zeros(3);m_total=np.zeros(3);area=0.0;samples=[]
    for uv,weight in zip(q,w):
        N,D=tri6_shape(uv)
        J=x.T@D
        area_vector=np.cross(J[:,0],J[:,1]);area_scale=np.linalg.norm(area_vector)
        if area_scale<1e-12:raise ValueError('Degenerate contact face')
        area_vector*=np.sign(np.dot(area_vector,n))
        p=float(np.dot([1-uv.sum(), uv[0],uv[1]],pressure))
        # Shape geometry uses 6 nodes, but contact pressure is only saved at 3 corners.
        xyz=N@x
        dF=weight*p*area_vector
        f_total+=dF;m_total+=np.cross(xyz-np.asarray(origin_mm),dF)/1000.0
        dA=weight*area_scale
        area+=dA;samples.append((xyz,p,dA))
    return f_total,m_total,area,samples
