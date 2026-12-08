"""Direct-interface contact integration using ONLY one physical CONTA174 side.

Reads solver-saved ECT corner contact pressure and friction magnitude. Normal
pressure moment is reconstructed with 7-point triangular quadrature on
current quadratic geometry (Subbu method). Friction torque is NOT inferred
from friction magnitude alone. It is unavailable unless independent spatial
traction vectors can be verified; this prevents fictitious "direct" torque.

If present, file.cnd supplies independent pair force and area diagnostics.
Its global resultants cannot define spatial torque by themselves.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from fast_contact import contact_quad_tri6


def cnd_read(path, target_times, real_ids, area_factor):
    """Parse saved CND contact-pair rows using Subbu's observed 42-column layout.

    Fail-open only for optional validation: if layout/rows differ, return missing
    diagnostics rather than interpreting unidentified columns as force results.
    """
    path=Path(path)
    if not path.is_file():return {},'NO_CND_FILE'
    result={};time=None;active=False
    for line in path.open(encoding='latin-1',errors='replace'):
        if '<COLDATA ' in line:
            attrs=dict(re.findall(r'(\w+)="([^"]+)"',line))
            try:time=float(attrs['TIME']);active=any(abs(time-t)<1e-6 for t in target_times)
            except (KeyError,ValueError):active=False
            continue
        if '</COLDATA>' in line:
            active=False;continue
        if not active:continue
        fields=line.replace('D','E').split()
        if len(fields)!=42:continue
        try:a=[float(x) for x in fields]
        except ValueError:continue
        pair=int(a[0])
        if pair not in real_ids:continue
        # Columns follow the validated original Subbu SYS-8 pilot (1-based).
        result[(float(time),pair)]={
            'area_mm2':float(a[18])*area_factor**2,
            'normal_force_N':np.asarray(a[30:33],float),
            'tangential_force_N':np.asarray(a[33:36],float),
            'active_count':float(a[1]),
        }
    return result, 'PARSED_CND_42_COLUMN_LAYOUT' if result else 'CND_LAYOUT_OR_TIMES_UNVERIFIED'


def read_ect(rst, k, element_index, header=None):
    """Read stored CONTA174 ECT record in the observed 4x10+1 layout.

    Rows 1-3 correspond to three unique triangle corners, row 4 repeats corner3.
    Column 3 (0-based 2) is pressure, column 4 (0-based 3) is friction magnitude.
    These offsets MUST be confirmed against a saved ANSYS ETABLE export for the
    user's model before publication-quality force interpretation.
    """
    ix,_,base=header if header is not None else rst._element_solution_header(k)
    if ix[element_index]<=0:return None
    addr=int(base)+int(ix[element_index]);pointers=rst.read_record(addr)
    idx=rst.ELEMENT_INDEX_TABLE_KEYS.index('ECT')
    p=int(pointers[idx]) if idx<len(pointers) else -1
    if p<=0:return None
    values=np.asarray(rst.read_record(addr+p),float)
    if len(values)!=41 or not np.all(np.isfinite(values)):
        raise ValueError('Unexpected ECT record. Requires validated 41-value CONTA174 layout')
    tab=values[:40].reshape(4,10)
    if not np.all(np.isin(tab[:3,0],[0,1,2,3])):
        raise ValueError('Unexpected CONTA174 contact status in ECT')
    return {'pressure_native':tab[:3,2].copy(),
            'friction_native':tab[:3,3].copy(),
            'status':tab[:3,0].copy(), 'trailer':float(values[-1])}



def cnd_confirms_inactive(ref, force_tol_N=1e-6, area_tol_mm2=1e-6):
    """Require *explicit* matching CND zeros (normal, tangential, area).

    No row, missing values, NaN, or missing contact area means UNVERIFIED,
    never silently zero. This guards against an unavailable result being
    mislabeled as zero contact transmission.
    """
    if (not isinstance(ref, dict) or 'normal_force_N' not in ref
            or 'tangential_force_N' not in ref or 'area_mm2' not in ref):
        return False
    try:
        force=np.asarray(ref['normal_force_N'], dtype=float)
        tangential=np.asarray(ref['tangential_force_N'],dtype=float)
        area=float(ref['area_mm2'])
    except (ValueError, TypeError):
        return False
    return bool(force.shape==(3,) and tangential.shape==(3,)
                and np.isfinite(force).all() and np.isfinite(tangential).all()
                and np.isfinite(area) and 0 <= area <= area_tol_mm2
                and np.linalg.norm(force) <= force_tol_N
                and np.linalg.norm(tangential) <= force_tol_N)


def cnd_force_comparison(ect_force, cnd_force):
    """Compare magnitudes with action–reaction sign alignment, without flipping data.

    Normal-force integration on the contact side can be opposite to the CND
    reporting side. Return the smaller of same-direction / opposite-direction
    residuals and identify which convention matched best.
    """
    a=np.asarray(ect_force,float);b=np.asarray(cnd_force,float)
    diff_same=float(np.linalg.norm(a-b));diff_opposite=float(np.linalg.norm(a+b))
    if diff_same <= diff_opposite:return diff_same,'SAME_SIGN'
    return diff_opposite,'OPPOSITE_SIGN'

def compute_contact(rst, mesh, offsets, model, name, side, k0,k1, factor, stress_factor,
                    displacements, origin_mm, axis, cnd, inactive_force_tol_N=1e-6, inactive_area_tol_mm2=1e-6, *, single_state=False):
    """Return two-state normal moment, provisional active-area proxy, and map data.

    CND active area is preferred over the full positive-pressure-face proxy.
    Orientation on physical contact side is set from its outward normal and
    checked against CND force direction when CND is available.
    """
    from interface_pairing import canonical_tri6
    from interface_micromotion import lookup
    tri_nodes=np.asarray(side['tri_nodes'],np.int64)
    # Identify element IDs from the already validated contact surface.
    ids=np.flatnonzero((np.asarray(mesh.etype)==174) &
                       (np.asarray(mesh.elem_real_constant)==side['real_id']))
    if len(ids)!=len(tri_nodes):raise ValueError(f'{model} {name}: contact-face count mismatch')
    # Build a node-ID-indexed displacement map containing only necessary nodes.
    disp0_ids,disp0=displacements[k0];disp1_ids,disp1=displacements[k1]
    reference_coords=lookup(mesh.nnum,mesh.nodes,tri_nodes)*factor
    outcomes=[];maps=[]
    # Cache the saved element-offset pointer tables for each state once.
    headers={k:rst._element_solution_header(k) for k in dict.fromkeys((k0,k1))}
    work=((k0,disp0_ids,disp0),(k1,disp1_ids,disp1))
    if single_state:
        if k0!=k1:raise ValueError('Single contact state requires identical state indexes')
        work=work[:1]
    for k,disp_ids,disp in work:
        current_coords=reference_coords+lookup(disp_ids,disp,tri_nodes)
        F=np.zeros(3);M=np.zeros(3);Ageom=0.;Apositive=0.;samples=[]
        missing_geometry_samples=[]
        faces_total=0;positive_faces=0;missing=0;friction_nonzero=0
        for local_index,elem in enumerate(ids):
            # Always integrate the geometric area of the complete selected
            # interface, including faces with no saved ECT pressure record.
            # ANSYS often omits far-field contact results; a geometry-derived
            # nominal area must not shrink merely because a result is absent.
            x=current_coords[local_index]
            surface_normal=np.cross(x[1]-x[0],x[2]-x[0]);ln=np.linalg.norm(surface_normal)
            if ln<1e-12:raise ValueError('Degenerate CONTA174 face')
            orientation=surface_normal/ln
            e=read_ect(rst,k,int(elem),header=headers[k])
            if e is None:
                # Far-field face: integrate its area only, without assuming
                # any pressure value and without double-quadraturing active faces.
                _,_,a,geometry_samples=contact_quad_tri6(x,np.zeros(3),orientation,origin_mm)
                Ageom+=a;missing+=1
                # Display geometry only if the complete state is independently
                # confirmed inactive below. These are NOT recovered ECT values.
                missing_geometry_samples.extend((xyz,p,dA,int(elem)) for xyz,p,dA in geometry_samples)
                continue
            pressure=e['pressure_native']*stress_factor
            friction=e['friction_native']*stress_factor
            if np.any(pressure< -1e-8):raise ValueError('Negative recorded contact pressure; ECT convention invalid')
            if np.any(friction< -1e-8):raise ValueError('Negative recorded friction stress; ECT convention invalid')
            if (friction>0).any():friction_nonzero+=1
            # Reuse the full-face current geometry and orientation already
            # evaluated for the nominal area (no double counting of area).
            f,m,a,qsamples=contact_quad_tri6(x,np.maximum(pressure,0),orientation,origin_mm)
            F+=f;M+=m;Ageom+=a;faces_total+=1
            if pressure.max()>0 or (e['status']>=2).any():
                Apositive+=a;positive_faces+=1
            for xyz,p,dA in qsamples:samples.append((xyz,p,dA,int(elem)))
        if not faces_total:
            ref=cnd.get((float(rst.time_values[k]),int(side['real_id'])))
            ref_force=None if ref is None else np.asarray(ref.get('normal_force_N',None),float)
            ref_area=None if ref is None else ref.get('area_mm2',None)
            # Missing CND is NOT proof of zero contact: require matching
            # contact-pair AND state with near-zero normal force, tangential force, and area.
            inactive=cnd_confirms_inactive(ref,inactive_force_tol_N,inactive_area_tol_mm2)
            if inactive:
                out={'state_index':int(k),'time':float(rst.time_values[k]),
                     'normal_force_xyz_N':np.zeros(3),'normal_moment_xyz_Nm':np.zeros(3),
                     'normal_force_axis_N':0.0,'normal_torque_axis_Nm':0.0,
                     'contact_side_real_id':int(side['real_id']),
                     'nominal_quadrature_area_mm2':float(Ageom),
                     'positive_pressure_face_area_proxy_mm2':0.0,
                     'cnd_contact_area_mm2':None if ref is None else ref_area,
                     'cnd_normal_force_N':ref_force,
                     'cnd_tangential_force_N':None if ref is None else ref.get('tangential_force_N'),
                     'cnd_normal_force_error_N':0.0 if ref_force is None else float(np.linalg.norm(ref_force)),
                     'cnd_normal_force_relative_error_percent':0.0 if (ref_force is None or float(np.linalg.norm(ref_force))<=inactive_force_tol_N) else 100.0,
                     'contacted_faces_proxy':0,'total_faces':0,
                     'missing_ect_faces':missing,'friction_nonzero_faces':0,
                     'orientation_method':'ECT unavailable; CND explicitly reports zero normal/tangential force and zero area for matching pair/time',
                     'status':'CND_CONFIRMED_INACTIVE_ECT_MISSING',
                     'tangential_friction_torque_Nm':0.0,
                     'total_interface_torque_Nm':0.0,
                     'limitations':['ECT records unavailable; zero force and moment supported by matching CND active area and force all negligible within configured tolerances.']}
                outcomes.append(out);maps.append(missing_geometry_samples)
                continue
            raise ValueError(f'{model} {name}: no readable CONTA174 ECT records at set {k}; CND does not independently confirm zero normal/tangential force AND zero active area')
        # Outward normal in ANSYS contact element points toward target surface.
        # Pressure force on the contact side is opposite that direction; its
        # action-reaction sign must be audited versus CND before numerical use.
        F=-F;M=-M
        ref=cnd.get((float(rst.time_values[k]),int(side['real_id'])))
        reference_force=None;force_error=None;orientation_method='contact-side pressure force convention; unverified'
        if ref is not None:
            reference_force=np.asarray(ref['normal_force_N'],float)
            # Compare BOTH directions because CND and physical contact-face
            # integration can refer to action–reaction sides. Preserve raw F.
            force_error, sign_relation = cnd_force_comparison(F,reference_force)
            orientation_method=f'best CND relation {sign_relation}; no force sign flipped'
        out={'state_index':int(k),'time':float(rst.time_values[k]),
             'normal_force_xyz_N':F,'normal_moment_xyz_Nm':M,
             'normal_force_axis_N':float(np.dot(F,axis)),
             'normal_torque_axis_Nm':float(np.dot(M,axis)),
             'contact_side_real_id':int(side['real_id']),
             'nominal_quadrature_area_mm2':float(Ageom),
             'positive_pressure_face_area_proxy_mm2':float(Apositive),
             'cnd_contact_area_mm2':None if ref is None else ref['area_mm2'],
             'cnd_normal_force_N':reference_force,
             'cnd_tangential_force_N':None if ref is None else ref['tangential_force_N'],
             'cnd_normal_force_error_N':force_error,
             'cnd_normal_force_relative_error_percent':None if ref is None or np.linalg.norm(reference_force)<1e-8 else 100*force_error/np.linalg.norm(reference_force),
             'contacted_faces_proxy':positive_faces,'total_faces':faces_total,
             'missing_ect_faces':missing,'friction_nonzero_faces':friction_nonzero,
             'orientation_method':orientation_method,
             'cnd_force_sign_relation':None if ref is None else sign_relation,
             'status':'RECONSTRUCTED_NORMAL_PRESSURE_ONLY',
             'tangential_friction_torque_Nm':None,
             'total_interface_torque_Nm':None,
             'limitations':['ECT pressure is reconstructed from corner scalars, not native solver Gauss-point force vectors',
                            'ECT friction magnitude contains no spatial traction direction; friction torque not calculated',
                            'Positive-pressure whole-face area is an upper-bound proxy, NOT actual contact area',
                            'CND gives total pair forces and area but does not supply distributed 3D torque']}
        outcomes.append(out);maps.append(samples)
    return outcomes,maps
