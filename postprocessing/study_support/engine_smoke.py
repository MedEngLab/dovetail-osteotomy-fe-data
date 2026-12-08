"""Synthetic data exercises of configured model engines (no ANSYS result files)."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if __package__:
    from .study_profile import profile_for_load
else:
    from study_profile import profile_for_load

CHILD=r'''
import os,sys
sys.path.insert(0,os.environ['FEMUR_ENGINE_PATH'])
import csv,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pyvista as pv
import run_all,analyze_plate,mesh_convergence,interface_micromotion,loadshare_sections,loadshare_run,solver_validation_v10,report_v11
from model_runtime import SETTINGS,CASES,BODY_REFS,BONE_REFS,EXPECTED_HOLE_IDS
from model_runtime import selected_contact_ids
root=Path(SETTINGS['synthetic_output'])
assert run_all.STUDIES==CASES
assert len(CASES)==len(SETTINGS['mesh_sizes_mm'])
assert tuple(solver_validation_v10.KINDS)==CASES
assert len(BODY_REFS)==6 and BODY_REFS[0]==10
assert selected_contact_ids('A')['proximal']==102
assert selected_contact_ids('B')['proximal']==101

x4=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
edges=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
tet=np.vstack([x4,[(x4[a]+x4[b])/2 for a,b in edges]])
points=np.vstack([tet+[i*30,0,0] for i in range(len(EXPECTED_HOLE_IDS))])
cells=np.column_stack([np.full(len(EXPECTED_HOLE_IDS),10),np.arange(len(points)).reshape(-1,10)]).ravel()
mesh=pv.UnstructuredGrid(cells,np.full(len(EXPECTED_HOLE_IDS),pv.CellType.QUADRATIC_TETRA,dtype=np.uint8),points)
def reference_selection(grid,center,axis,diameter,height):
    center=np.asarray(center,float);basis=analyze_plate.cylinder_basis(axis);radius=diameter/2;half=height/2
    extent=np.array([half*abs(basis[i,2])+radius*np.linalg.norm(basis[i,:2]) for i in range(3)])
    selected=[]
    for i in range(grid.n_cells):
        bounds=grid.get_cell(i).bounds
        if any(bounds[2*k]>center[k]+extent[k] or bounds[2*k+1]<center[k]-extent[k] for k in range(3)):continue
        if analyze_plate.cylinder_intersects_cell(grid.get_cell(i).points,center,basis,radius,half):selected.append(i)
    return np.asarray(selected,dtype=int)
linear=pv.UnstructuredGrid(np.array([4,0,1,2,3]),np.array([pv.CellType.TETRA],dtype=np.uint8),x4)
curved=mesh.copy();curved.points[4]+=[0,0,2]
for grid in (mesh,linear,curved):
    for center,axis,diameter,height in (([.25,.25,.25],[0,0,1],.4,.5),([0,0,2],[0,0,1],1.,.1),([20,20,20],[1,2,3],1.,2.),([.5,.5,.5],[1,2,3],2.,1.)):
        np.testing.assert_array_equal(analyze_plate.select_region(grid,center,axis,diameter,height),reference_selection(grid,center,axis,diameter,height))
from fast_regions import candidate_cells
mutable=mesh.copy();before=candidate_cells(mutable,np.zeros(3),np.ones(3))[0]
mutable.points+=1000
assert len(before)>0 and len(candidate_cells(mutable,np.zeros(3),np.ones(3))[0])==0
holes=[{'id':hid,'center_mm':[i*30+.25,.25,.25],'axis':[0,0,1],'diameter_mm':5.5,'height_mm':SETTINGS['roi']['height_mm']} for i,hid in enumerate(EXPECTED_HOLE_IDS)]
config={'holes':holes,'default_diameter_mm':5.5,'default_height_mm':SETTINGS['roi']['height_mm'],'default_axis':[0,0,1],'review_approved':True}
cfg=root/'holes.json';cfg.write_text(json.dumps(config),encoding='utf-8')
for i,case in enumerate(CASES):
    folder=root/case;folder.mkdir()
    mesh.cell_data['von_mises_MPa']=np.arange(1,len(holes)+1)*10.*(1+i*.05)
    mesh.save(folder/'plate_results.vtu')
analyze_plate.analyze_study(root/'A',cfg,make_plots=False)
rows=list(csv.DictReader((root/'A/output/hole_stress_summary.csv').open(encoding='utf-8-sig')))
assert [int(row['hole_id']) for row in rows]==list(EXPECTED_HOLE_IDS)
for i,row in enumerate(rows):assert abs(float(row['volume_weighted_mean_MPa'])-(i+1)*10)<1e-10
mesh_convergence.run(root,cfg,hole_id=SETTINGS['convergence_hole_id'])
convergence=list(csv.DictReader((root/'convergence'/f"hole_{SETTINGS['convergence_hole_id']:02d}_mesh_convergence.csv").open(encoding='utf-8-sig')))
assert len(convergence)==len(CASES)
assert convergence[-1]['study']==CASES[-1]
assert float(convergence[-1]['contact_mesh_size_mm'])==SETTINGS['mesh_sizes_mm'][CASES[-1]]
if SETTINGS['implant_kind']=='nail':
    import sensitivity
    actual_select=sensitivity.select_region
    def some_empty(mesh,center,axis,diameter,height):
        return np.array([],dtype=int) if diameter==5.5 else actual_select(mesh,center,axis,diameter,height)
    with patch.object(sensitivity,'select_region',side_effect=some_empty),patch.object(sensitivity,'save_split_plot'):
        sensitivity.run(root/'A',cfg)
    sensitivity_rows=list(csv.DictReader((root/'A/output/sensitivity/diameter_sensitivity.csv').open(encoding='utf-8-sig')))
    empty=[r for r in sensitivity_rows if float(r['diameter_mm'])==5.5]
    assert len(sensitivity_rows)==8 and len(empty)==2
    assert all(r['volume_weighted_mean_MPa']=='' and r['selected_element_count']=='0' and r['selection_status']=='EMPTY_ROI_NO_MATERIAL_STRESS_UNAVAILABLE' for r in empty)
    changes=list(csv.DictReader((root/'A/output/sensitivity/hole_02_percent_change_weighted_mean_vs_diameter.csv').open(encoding='utf-8-sig')))
    assert changes[0]['percent_change_in_volume_weighted_mean_MPa']==''
    assert all(float(r['volume_weighted_mean_MPa'])>0 for r in sensitivity_rows if float(r['diameter_mm'])>5.5)

# Exercise recovered-section routing with arbitrary references and six solids,
# retaining the actual quadratic integration kernel and its refinement levels.
records=[];allpoints=[]
for i,ref in enumerate(BODY_REFS):
    record=np.zeros(20,dtype=np.int64);record[1]=ref;record[8]=i+1
    record[10:20]=np.arange(i*10+1,i*10+11);records.append(record);allpoints.extend(tet)
fake=SimpleNamespace(_elem=np.concatenate(records),_elem_off=np.arange(len(records)+1)*20,
                     etype=np.full(len(records),187),nnum=np.arange(1,len(allpoints)+1),nodes=np.array(allpoints))
rst=SimpleNamespace(time_values=[2.,3.],_element_solution_header=lambda k:None)
def translations(r,k,factor,required_nodes):return fake.nnum,np.zeros((len(fake.nnum),3)),'synthetic'
def stress(r,k,index,factor,header=None):return np.tile([0.,0.,12.*k,0.,0.,0.],(4,1))
cuts=[{'name':'graft_midshaft','z_mm':.25}]
with patch.object(loadshare_sections,'load_translations',side_effect=translations),patch.object(loadshare_sections,'get_stress4',side_effect=stress):
    recovered,_=loadshare_sections.recover_sections(rst,fake,fake._elem_off[:-1],cuts,0,1,1.,1.,[0,0,0])
body,totals=loadshare_run.section_table(recovered,cuts,0,1,20.25,0.,5.)
assert len(body)==6
assert abs(totals[0]['increment_axial_force_N']-20.25)<1e-8
assert {row['body_ref'] for row in body}==set(BODY_REFS)
assert sum(row['group']=='bone_or_graft' for row in body)==3
# Reader reuse must avoid a second native read and preserve recovered stresses.
import export_plate_and_axes as exporter
record=np.zeros(20,dtype=np.int64);record[1]=40;record[8]=1;record[10:20]=np.arange(1,11)
small=SimpleNamespace(_elem=record,_elem_off=np.array([0,20]),etype=np.array([187]),nnum=np.arange(1,11),nodes=tet)
solution=SimpleNamespace(mesh=small,grid=None,nsets=1,time_values=np.array([2.]),ELEMENT_INDEX_TABLE_KEYS=['ENS'],
    _element_solution_header=lambda k:(np.array([1]),None,0),
    read_record=lambda address:np.array([1]) if address==1 else np.tile([12.,0,0,0,0,0],4))
kwargs=dict(config_output=cfg,reference_file=root/'unused_reference.json',fit_geometry=False,plate_ref=40,length_unit='mm',stress_unit='MPa',result_set=0)
with patch.object(exporter.reader,'read_binary',side_effect=AssertionError('Duplicate RST read')):
    exporter.extract(root/'fake.rst',root/'provided.vtu',reader_result=solution,**kwargs)
with patch.object(exporter.reader,'read_binary',return_value=solution) as opened:
    exporter.extract(root/'fake.rst',root/'opened.vtu',**kwargs)
    assert opened.call_count==1
np.testing.assert_array_equal(pv.read(root/'provided.vtu').cell_data['von_mises_MPa'],pv.read(root/'opened.vtu').cell_data['von_mises_MPa'])
assert float(pv.read(root/'provided.vtu').cell_data['von_mises_MPa'][0])==12.
from stage_timing import timed
assert timed('synthetic return-value check',lambda:7)==7
try:timed('synthetic error check',lambda:(_ for _ in ()).throw(ValueError('expected')))
except ValueError:pass
timings=json.loads((Path(os.environ['FEMUR_MODEL_RUNTIME']).parent/'analysis_timings.json').read_text())['timings']
assert [row['status'] for row in timings]==['COMPLETED','FAILED']
if SETTINGS.get('reference_state')=='initial_unloaded':
    from initial_reference import load_translations as initial_translations
    rst.mesh=fake
    rst._element_solution_header=lambda k: (_ for _ in ()).throw(AssertionError('Native header called with virtual index')) if k<0 else None
    assert interface_micromotion.select_time(rst,0.,'A')==-1
    ids,u,why=initial_translations(rst,-1,1.,required_nodes=[1,2])
    assert np.all(u==0) and 'NOT_SAVED_NSL' in why
    assert np.all(loadshare_sections.get_stress4(rst,-1,0,1.)==0)
    reference_reaction,status=loadshare_run.reac_state(rst,fake,-1,1.,[0,0,0])
    assert np.all(reference_reaction['force_xyz_N']==0) and 'NOT_SAVED_RF' in status
    original_stress=loadshare_sections.get_stress4
    def initial_stress(r,k,index,factor,header=None):
        return original_stress(r,k,index,factor,header) if k==-1 else stress(r,k,index,factor,header)
    def initial_displacements(r,k,factor,required_nodes):
        return initial_translations(r,k,factor,required_nodes) if k==-1 else translations(r,k,factor,required_nodes)
    with patch.object(loadshare_sections,'load_translations',side_effect=initial_displacements),patch.object(loadshare_sections,'get_stress4',side_effect=initial_stress):
        initial_rows,_=loadshare_sections.recover_sections(rst,fake,fake._elem_off[:-1],cuts,-1,1,1.,1.,[0,0,0])
    assert all(r['state_time']==0. and np.all(r['F_N']==0) for r in initial_rows if r['state_index']==-1)
    _,initial_total=loadshare_run.section_table(initial_rows,cuts,-1,1,20.25,0.,5.)
    assert abs(initial_total[0]['increment_axial_force_N']-20.25)<1e-8
    import initial_reference
    tri=np.array([[0,0,0],[1,0,0],[0,1,0],[.5,0,0],[.5,.5,0],[0,.5,0]])
    side={'tri_nodes':np.arange(1,7)[None,:]}
    loaded={'normal_force_xyz_N':np.array([0,0,-5]),'normal_moment_xyz_Nm':np.zeros(3),
            'normal_force_axis_N':-5.,'normal_torque_axis_Nm':0.,'status':'LOADED'}
    tiny=SimpleNamespace(nnum=np.arange(1,7),nodes=tri)
    with patch.object(initial_reference,'native_contact',return_value=([loaded,loaded],[[],[]])) as read:
        states,maps=initial_reference.compute_contact(rst,tiny,None,'A','distal',side,-1,1,1.,1.,{},[0,0,0],[0,0,1],{})
    assert read.call_args.args[6:8]==(1,1)
    assert read.call_args.kwargs['single_state'] is True
    assert states[0]['time']==0. and states[0]['status']=='USER_DEFINED_UNLOADED_INITIAL_NOT_SAVED_ECT'
    assert abs(states[0]['nominal_quadrature_area_mm2']-.5)<1e-10
    assert states[0]['cnd_contact_area_mm2'] is None and states[1]['normal_force_axis_N']==-5.
# Both saved states still integrate independently; single-state mode is explicit.
import loadshare_contact as contact
tri=np.array([[0,0,0],[1,0,0],[0,1,0],[.5,0,0],[.5,.5,0],[0,.5,0]])
tiny=SimpleNamespace(nnum=np.arange(1,7,dtype=np.int32),nodes=tri,etype=np.array([174]),elem_real_constant=np.array([101]))
saved=SimpleNamespace(time_values=np.array([1.,2.]))
headers=[]
def header(k):headers.append(k);return ('unused',k)
saved._element_solution_header=header
side={'tri_nodes':np.arange(1,7)[None,:],'real_id':101}
displacements={k:(tiny.nnum,np.zeros((6,3))) for k in (0,1)}
record={'pressure_native':np.array([1.,2.,3.]),'friction_native':np.zeros(3),'status':np.ones(3)}
with patch.object(contact,'read_ect',return_value=record) as read:
    states,maps=contact.compute_contact(saved,tiny,None,'A','proximal',side,0,1,1.,1.,displacements,[0,0,0],[0,0,1],{})
    assert len(states)==len(maps)==2 and read.call_count==2 and headers==[0,1]
    headers.clear()
    one,one_map=contact.compute_contact(saved,tiny,None,'A','proximal',side,1,1,1.,1.,displacements,[0,0,0],[0,0,1],{},single_state=True)
    assert len(one)==len(one_map)==1 and read.call_count==3 and headers==[1]
    np.testing.assert_array_equal(one[0]['normal_force_xyz_N'],states[1]['normal_force_xyz_N'])
    np.testing.assert_array_equal(one[0]['normal_moment_xyz_Nm'],states[1]['normal_moment_xyz_Nm'])
with patch.object(contact,'read_ect',return_value=None):
    try:contact.compute_contact(saved,tiny,None,'A','proximal',side,1,1,1.,1.,displacements,[0,0,0],[0,0,1],{},single_state=True)
    except ValueError as exc:assert 'CND does not independently confirm' in str(exc)
    else:raise AssertionError('Missing ECT/CND must not become zero')
    inactive={(2.,101):{'normal_force_N':np.zeros(3),'tangential_force_N':np.zeros(3),'area_mm2':0.}}
    zero,_=contact.compute_contact(saved,tiny,None,'A','proximal',side,1,1,1.,1.,displacements,[0,0,0],[0,0,1],inactive,single_state=True)
    assert zero[0]['status']=='CND_CONFIRMED_INACTIVE_ECT_MISSING'
    inactive[(2.,101)]['tangential_force_N'][0]=1.
    try:contact.compute_contact(saved,tiny,None,'A','proximal',side,1,1,1.,1.,displacements,[0,0,0],[0,0,1],inactive,single_state=True)
    except ValueError:pass
    else:raise AssertionError('Nonzero CND tangential force must reject inactivity')
missing=SimpleNamespace(nnum=np.arange(1,6,dtype=np.int32),nodes=tri[:5],etype=np.array([174]),elem_real_constant=np.array([101]))
try:contact.compute_contact(saved,missing,None,'A','proximal',side,1,1,1.,1.,displacements,[0,0,0],[0,0,1],{},single_state=True)
except ValueError as exc:assert 'absent from RST' in str(exc)
else:raise AssertionError('Batch lookup must reject an absent contact node')

# Exercise the all-refinement diagnostics/report routing without duplicating
# previously tested matplotlib rendering or generating case-specific claims.
for case in CASES:
    out=root/case/'output/load_sharing';out.mkdir(parents=True,exist_ok=True)
    loadshare_run.savecsv(out/'section_increment_by_body.csv',[dict(row,model=case) for row in body])
    loadshare_run.savecsv(out/'section_equilibrium.csv',[dict(row,model=case) for row in totals])
with patch.object(solver_validation_v10,'plot_validation_summary'):
    validation=solver_validation_v10.run(root,applied_torque_Nm=0.,applied_axial_force_N=20.25)
assert {row['model'] for row in validation['quality']}==set(CASES)
with patch.object(report_v11,'pair_bar_chart') as charts:
    report=report_v11.run(root,applied_torque_Nm=0.,applied_axial_force_N=20.25)
assert {row['model'] for row in report}==set(CASES)
assert any(call.args[0]==list(CASES) for call in charts.call_args_list)
assert (root/'load_sharing/validation_v10'/f'solver_quality_A_to_{CASES[-1]}.csv').is_file()
assert any('A–'+CASES[-1] in str(call.args) for call in charts.call_args_list)
print('PASS configured '+SETTINGS['name']+': '+str(len(holes))+' holes, '+str(len(CASES))+' refinements, all six arbitrary body IDs in section integration')
'''


def main(root,load_cases=('torsion','compression')):
    root=Path(root).resolve();results=[]
    models=['transverse plate analysis','dovetail plate analysis','transverse nail analysis','dovetail nail analysis']
    for name in models:
        folder=root/name;profile=json.loads((folder/'analysis_config.json').read_text(encoding='utf-8'))
        for load_case in load_cases:
            active=profile_for_load(profile,load_case)
            # Unknown real compression sizes stay null in the project. Supply
            # explicitly synthetic values only inside this disposable fixture.
            previous=3.
            for case,size in active['mesh_sizes_mm'].items():
                if size is None:active['mesh_sizes_mm'][case]=previous/2
                previous=active['mesh_sizes_mm'][case]
            results.append(run_model(folder,active,load_case))
    return results


def run_model(folder,profile,load_case):
    with tempfile.TemporaryDirectory(prefix='femur_engine_test_') as td:
        settings={**profile,'body_refs':{'proximal_host':10,'distal_host':20,'graft':30,'implant':40,'screws':[50,60]},
                  'interfaces':{'proximal':{'host_real_id':101,'graft_real_id':102,'selected_real_id':102},
                                'distal':{'host_real_id':201,'graft_real_id':202,'selected_real_id':201}},
                  'synthetic_output':td,'load_description':load_case,
                  'applied_torque_Nm':profile['load_cases'][load_case]['torque_Nm'],
                  'applied_axial_force_N':profile['load_cases'][load_case]['axial_force_N']}
        settings['case_interfaces']={case:{j:dict(row) for j,row in settings['interfaces'].items()} for case in settings['mesh_sizes_mm']}
        settings['case_interfaces']['B']['proximal']['selected_real_id']=101
        runtime=Path(td)/'runtime.json';runtime.write_text(json.dumps(settings),encoding='utf-8')
        env={**os.environ,'PYTHONIOENCODING':'utf-8','FEMUR_MODEL_RUNTIME':str(runtime),'PYTHONPATH':str(folder/'engine'),
             'FEMUR_ENGINE_PATH':str(folder/'engine')}
        process=subprocess.run([sys.executable,'-c',CHILD],env=env,cwd=folder,capture_output=True,text=True,encoding='utf-8')
        print(process.stdout,flush=True)
        if process.returncode:print(process.stderr,file=sys.stderr)
        return {'reconstruction':profile['reconstruction_id'],'load_case':load_case,'returncode':process.returncode}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();results=main(args.root)
    print(json.dumps(results,indent=2));sys.exit(1 if any(r['returncode'] for r in results) else 0)
