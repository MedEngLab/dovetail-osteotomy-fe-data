"""Keep native selected-side results and report a consistent receiving body.

The solver may activate opposite symmetric passes on different meshes. Raw ECT
and CND validation stay on that original pass. Summary resultants represent the
action on the host at the selected quadrature coordinates and fixed origin;
this is an explicit action/reaction conversion, not a fit to CND or equilibrium.
"""
import csv
from pathlib import Path
import numpy as np


def host_reporting_states(states, selected_body_ref, host_body_ref):
    sign=1 if int(selected_body_ref)==int(host_body_ref) else -1
    converted=[]
    for state in states:
        row=dict(state,selected_to_reporting_sign=sign,
                 reporting_receiver_body_ref=int(host_body_ref))
        for key in ('normal_force_xyz_N','normal_moment_xyz_Nm',
                    'normal_force_axis_N','normal_torque_axis_Nm'):
            row[key]=None if state.get(key) is None else sign*np.asarray(state[key])
        converted.append(row)
    return converted


def integrate_native_on_host(path,junction,time,origin,axis,host_body_ref):
    """Require explicit receiver metadata before mixing an optional force CSV."""
    from loadshare_native_vectors import integrate_native
    if not Path(path).is_file():return None,'NO_INDEPENDENT_SPATIAL_FORCE_EXPORT'
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if 'receiving_body_ref' not in (reader.fieldnames or []):
            return None,'SPATIAL_FORCE_RECEIVING_BODY_UNSPECIFIED'
        try:
            rows=[r for r in reader if r['junction'].strip().lower()==junction and abs(float(r['time'])-time)<1e-6]
            if any(int(r['receiving_body_ref'])!=int(host_body_ref) for r in rows):
                return None,'SPATIAL_FORCE_RECEIVING_BODY_IS_NOT_HOST'
        except (KeyError,TypeError,ValueError):return None,'INVALID_SPATIAL_FORCE_RECEIVER_METADATA'
    return integrate_native(path,junction,time,origin,axis)
