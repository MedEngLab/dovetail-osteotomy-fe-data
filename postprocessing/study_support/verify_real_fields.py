import sys,os,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]/sys.argv[1]
state=root/'run_state/torsion';runtime=state/'runtime.json'
os.environ['FEMUR_MODEL_RUNTIME']=str(runtime);sys.path.insert(0,str(root/'engine'))
from model_runtime import SETTINGS,selected_contact_ids
from ansys.mapdl import reader
from interface_micromotion import body_node_lists,contact_surface,DEFAULT_INTERFACE_PAIRS,select_time,scatter_data
from initial_reference import load_translations,compute_contact
from loadshare_contact import cnd_read
from contact_reporting import host_reporting_states
folder=root/SETTINGS['load_cases']['torsion']['studies']/'A';rst=reader.read_binary(folder/'file.rst',read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
mesh=rst.mesh;off=mesh._elem_off[:-1];units=SETTINGS['unit_checks']['A']
fac=1000. if units['length']=='m' else 1.;sf=1e-6 if units['stress']=='Pa' else 1.
k0=select_time(rst,SETTINGS['preload_time'],'A');k1=select_time(rst,SETTINGS['final_time'],'A')
bodies=body_node_lists(mesh,off);surfaces={}
for name,pair in DEFAULT_INTERFACE_PAIRS.items():
    found=[contact_surface(mesh,off,real,bodies,fac) for real in pair['real_constant_ids']]
    host=next(s for s in found if s['body_ref']==pair['host_body_ref'])
    graft=next(s for s in found if s['body_ref']==pair['graft_body_ref'])
    chosen=next(s for s in found if s['real_id']==selected_contact_ids('A')[name])
    surfaces[name]={'host':host,'graft':graft,'selected':chosen}
needed=np.unique(np.concatenate([s[key]['node_ids'] for s in surfaces.values() for key in ('host','graft')]))
displacements={k:load_translations(rst,k,fac,required_nodes=needed)[:2] for k in (k0,k1)}
if k0==-1:assert np.all(displacements[k0][1]==0)
origin=np.mean([s['host']['coords_mm'].mean(axis=0) for s in surfaces.values()],axis=0)
cnd,_=cnd_read(folder/'file.cnd',(SETTINGS['preload_time'],SETTINGS['final_time']),tuple(selected_contact_ids('A').values()),fac)
report={'scope':'Actual Model A displacement/contact smoke check; not full analysis or independent Mechanical validation',
        'reference_state':SETTINGS.get('reference_state','saved_preload'),'reference_time':SETTINGS['preload_time'],
        'final_time':SETTINGS['final_time'],'junctions':{}}
for name,s in surfaces.items():
    print(SETTINGS['name'],name,'checking actual displacement pairing ...',flush=True)
    motion=scatter_data('A',name,s['host'],s['graft'],bodies,*displacements[k0],*displacements[k1])
    print(SETTINGS['name'],name,'checking actual pressure integration ...',flush=True)
    states,maps=compute_contact(rst,mesh,off,'A',name,s['selected'],k0,k1,fac,sf,displacements,origin,np.array([0.,0.,1.]),cnd)
    converted=host_reporting_states(states,s['selected']['body_ref'],s['host']['body_ref'])
    final=converted[-1]
    assert np.isfinite(motion['normal_mm']).all() and np.isfinite(motion['tangent_mm']).all()
    assert np.isfinite(final['normal_force_xyz_N']).all() and final['nominal_quadrature_area_mm2']>0
    report['junctions'][name]={'contact_real_id':s['selected']['real_id'],'selected_body_ref':s['selected']['body_ref'],
        'host_body_ref':s['host']['body_ref'],'selected_to_host_sign':final['selected_to_reporting_sign'],
        'coverage':float(motion['coverage']),'max_opening_mm':float(motion['max_normal_opening_mm']),
        'max_tangential_mm':float(motion['max_tangential_increment_mm']),
        'normal_force_host_xyz_N':final['normal_force_xyz_N'].tolist(),
        'normal_torque_host_z_Nm':float(final['normal_torque_axis_Nm']),
        'cnd_force_error_percent':final.get('cnd_normal_force_relative_error_percent'),
        'initial_status':states[0]['status'],'final_status':states[-1]['status'],
        'micromotion_quality_flags':motion['quality_flags']}
report['quality_flags']=[f'{j.upper()}_CND_NORMAL_FORCE_DISCREPANCY_OVER_5_PERCENT' for j,v in report['junctions'].items() if v.get('cnd_force_error_percent') is not None and v['cnd_force_error_percent']>5.]
report['diagnostic_status']='REVIEW_REQUIRED' if report['quality_flags'] else 'FIELD_EXTRACTION_COMPLETED_REVIEW_SCIENTIFIC_LIMITS'
(state/'field_verification_A.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
