"""Explicit user-authorized unloaded initial state, never a missing saved result.

Only initial_unloaded profiles may use sentinel -1. Native RST readers never
receive this index: the baseline has zero displacement, stress and reaction by
the stated no-preload assumption. Every actual loaded state is read unchanged.
"""
import numpy as np
from model_runtime import SETTINGS
from interface_nsl import load_translations as native_translations
from loadshare_contact import compute_contact as native_contact


def require_initial():
    if SETTINGS.get('reference_state')!='initial_unloaded':
        raise ValueError('An unloaded initial reference was not authorized for this profile')


def load_translations(rst,index,factor,required_nodes=None):
    if index>=0:return native_translations(rst,index,factor,required_nodes=required_nodes)
    require_initial()
    if index!=-1:raise ValueError('Invalid initial reference sentinel')
    ids=np.asarray(rst.mesh.nnum,dtype=np.int64) if required_nodes is None else np.unique(required_nodes)
    if not np.isin(ids,rst.mesh.nnum).all():raise ValueError('Initial-reference node absent from the native mesh')
    return ids,np.zeros((len(ids),3)),'USER_DEFINED_UNLOADED_INITIAL_CONFIGURATION_NOT_SAVED_NSL'


def initial_reaction():
    require_initial()
    return {'force_xyz_N':np.zeros(3),'moment_xyz_Nm':np.zeros(3),
            'force_axis_N':0.,'torque_axis_Nm':0.,'reaction_nodes':0,
            'geometry':'user-defined unloaded initial state; no saved RF read'},'USER_DEFINED_UNLOADED_INITIAL_NOT_SAVED_RF'


def compute_contact(rst,mesh,offsets,model,name,side,k0,k1,factor,stress_factor,displacements,origin_mm,axis,cnd):
    if k0>=0:return native_contact(rst,mesh,offsets,model,name,side,k0,k1,factor,stress_factor,displacements,origin_mm,axis,cnd)
    require_initial()
    if k0!=-1 or k1<0:raise ValueError('Invalid initial/final contact state')
    # Reuse the established loaded-state kernel. No missing ECT is made zero.
    states,maps=native_contact(rst,mesh,offsets,model,name,side,k1,k1,factor,stress_factor,displacements,origin_mm,axis,cnd,single_state=True)
    final=states[-1]
    from interface_micromotion import lookup
    from fast_contact import contact_quad_tri6
    area=0.;samples=[]
    reference_coords=lookup(mesh.nnum,mesh.nodes,side['tri_nodes'])*factor
    for x in reference_coords:
        normal=np.cross(x[1]-x[0],x[2]-x[0]);normal/=np.linalg.norm(normal)
        _,_,a,qs=contact_quad_tri6(x,np.zeros(3),normal,origin_mm)
        area+=a;samples.extend((xyz,p,dA,-1) for xyz,p,dA in qs)
    pre={**final,'state_index':-1,'time':0.,'status':'USER_DEFINED_UNLOADED_INITIAL_NOT_SAVED_ECT',
         'normal_force_xyz_N':np.zeros(3),'normal_moment_xyz_Nm':np.zeros(3),
         'normal_force_axis_N':0.,'normal_torque_axis_Nm':0.,
         'nominal_quadrature_area_mm2':area,'positive_pressure_face_area_proxy_mm2':0.,
         'cnd_contact_area_mm2':None,'cnd_normal_force_N':None,'cnd_tangential_force_N':None,
         'cnd_normal_force_error_N':None,'cnd_normal_force_relative_error_percent':None,
         'contacted_faces_proxy':0,'total_faces':0,'missing_ect_faces':0,'friction_nonzero_faces':0,
         'cnd_force_sign_relation':None,'orientation_method':'unloaded initial state explicitly confirmed by user',
         'tangential_friction_torque_Nm':0.,'total_interface_torque_Nm':0.,
         'limitations':['Initial zero stress/traction/reaction is the user-confirmed no-preload reference, not a solver measurement.']}
    return [pre,final],[samples,maps[-1]]
