"""Optional, independently exported contact integration-point force contributions.

No ANSYS source file is edited. This accepts a USER-PROVIDED validated CSV of
NONOVERLAPPING spatial force contributions, NOT CNFX/CNTX contact-element
summary vectors (which include neighboring contact elements in ANSYS).
The explicit contribution-type field prevents confusing centroid resultants with
original integration-point forces.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from loadshare_math import resultant

COLS=('time','junction','sample_id','contribution_type','x_mm','y_mm','z_mm',
      'normal_fx_N','normal_fy_N','normal_fz_N',
      'tangential_fx_N','tangential_fy_N','tangential_fz_N')

def integrate_native(path,junction,time,origin_mm,axis):
    """Return direct force and moments iff supplied force samples are independent.

    Reject generic force-at-element-centroid approximations: ANSYS CNFX/CNTX
    are overlapping neighborhood-influenced element forces, not a partition
    of the original integration-point force distribution.
    """
    path=Path(path)
    if not path.is_file():return None,'NO_INDEPENDENT_SPATIAL_FORCE_EXPORT'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if not set(COLS).issubset(set(reader.fieldnames or [])):
            return None,'SPATIAL_FORCE_CSV_SCHEMA_INCOMPLETE'
        rows=[r for r in reader if r['junction'].strip().lower()==junction and
              abs(float(r['time'])-time)<1e-6]
    if not rows:return None,'NO_MATCHING_SPATIAL_FORCE_SAMPLES'
    if any(r['contribution_type'].strip()!='independent_integration_point_force' for r in rows):
        return None,'NOT_INDEPENDENT_FORCE_CONTRIBUTIONS'
    unique=[r['sample_id'] for r in rows]
    if len(unique)!=len(set(unique)):return None,'DUPLICATE_SPATIAL_FORCE_SAMPLES'
    try:
        x=np.array([[float(r[k]) for k in ('x_mm','y_mm','z_mm')] for r in rows])
        fN=np.array([[float(r[k]) for k in ('normal_fx_N','normal_fy_N','normal_fz_N')] for r in rows])
        fT=np.array([[float(r[k]) for k in ('tangential_fx_N','tangential_fy_N','tangential_fz_N')] for r in rows])
        Fn,Mn=resultant(x,fN,origin_mm);Ft,Mt=resultant(x,fT,origin_mm)
        a=np.asarray(axis,float);a=a/np.linalg.norm(a)
        return {'sample_count':len(rows),'normal_force_xyz_N':Fn,'tangential_force_xyz_N':Ft,
                'normal_moment_xyz_Nm':Mn,'tangential_moment_xyz_Nm':Mt,
                'total_moment_xyz_Nm':Mn+Mt,
                'normal_torque_axis_Nm':float(np.dot(Mn,a)),
                'tangential_torque_axis_Nm':float(np.dot(Mt,a)),
                'total_torque_axis_Nm':float(np.dot(Mn+Mt,a)),
                'status':'SPATIAL_FORCE_CONTRIBUTIONS_UNVALIDATED_UNTIL_SOLVER_EXPORT_AUDIT'},'OK'
    except (ValueError,TypeError) as exc:
        return None,'INVALID_SPATIAL_FORCE_EXPORT: '+str(exc)
