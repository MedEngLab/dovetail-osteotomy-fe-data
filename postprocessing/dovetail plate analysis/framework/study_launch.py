"""Fresh-folder runner: preflight, model-specific geometry, then every v13 stage."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def units(dat,mesh,override=None):
    import numpy as np
    length=float(np.ptp(np.asarray(mesh.nodes,float),axis=0).max())
    if .05<length<1.5:lu='m'
    elif 50<length<1500:lu='mm'
    else:raise ValueError(f'Unexpected whole-model coordinate span {length}; provide verified units')
    declared=None
    import re
    with Path(dat).open(encoding='latin-1',errors='replace') as stream:
        for line in stream:
            hit=re.match(r'\s*/UNITS\s*,\s*(\w+)',line,re.I)
            if hit:declared=hit.group(1).upper()
    pair={'MPA':('mm','MPa'),'MKS':('m','Pa'),'SI':('m','Pa')}.get(declared)
    su=override.get('stress') if override else None
    if su is None and pair:su=pair[1]
    if su not in ('Pa','MPa'):raise ValueError('Stress units are unknown; configure a verified case_units override')
    if override and override.get('length') and override['length']!=lu:raise ValueError('Length override conflicts with femur coordinate scale')
    warning=None if not pair or pair[0]==lu else f'/UNITS,{declared} conflicts with coordinate scale; verify units in Mechanical'
    return lu,su,warning


def prepare(root,profile,load_case,engine):
    """Verify geometry and retain the actual active pass of each refinement."""
    import numpy as np
    from ansys.mapdl import reader
    from .study_setup import write_json,mesh_inventory,resolve_roles,resolve_interfaces,prepare_holes,geometry_input
    from loadshare_contact import cnd_read
    studies=root/profile['load_cases'][load_case]['studies'];state=root/'run_state'/load_case
    common=None;unit_checks={};sources=[];inventories={};warnings=[];case_interfaces={}
    for case in profile['mesh_sizes_mm']:
        folder=studies/case;rstpath=folder/'file.rst'
        print(f'{profile["name"]}: validating {case} original geometry and saved states ...',flush=True)
        rst=reader.read_binary(rstpath,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
        geometry_dat=geometry_input(folder)
        lu,su,warning=units(geometry_dat,rst.mesh,profile.get('case_units',{}).get(case))
        if warning:warnings.append(case+': '+warning)
        factor=1000. if lu=='m' else 1.
        for time in (profile['preload_time'],profile['final_time']):
            if time==0 and profile.get('reference_state')=='initial_unloaded':continue
            if not np.any(np.isclose(rst.time_values,time,atol=1e-6,rtol=0)):raise ValueError(f'{case}: saved time {time} absent; actual {rst.time_values.tolist()}')
        bodies,contacts,inventory=mesh_inventory(rst.mesh,geometry_dat,factor)
        inventory['geometry_input']=str(geometry_dat)
        inventories[case]=inventory;write_json(state/f'inventory_{case}.json',inventory)
        if set(inventory['element_types']).intersection((185,186,285)):
            raise ValueError('Unsupported solid topology: established quadrature requires SOLID187 for every physical solid')
        roles=resolve_roles(bodies,profile.get('body_refs'),profile['implant_kind'])
        cnd,_=cnd_read(folder/'file.cnd',(profile['preload_time'],profile['final_time']),tuple(contacts),factor)
        interfaces=resolve_interfaces(contacts,roles,profile.get('interfaces'),cnd)
        case_interfaces[case]=interfaces
        assignments={'body_refs':roles,'interfaces':interfaces}
        if common is None:
            common=assignments
            if profile.get('holes'):
                holes=profile['holes'];ids=[h['id'] for h in holes]
                if sorted(ids)!=sorted(profile['hole_ids']) or len(ids)!=len(set(ids)):raise ValueError('Explicit hole IDs do not match this reconstruction')
                for h in holes:
                    if np.asarray(h['center_mm']).shape!=(3,) or np.asarray(h['axis']).shape!=(3,) or not np.isfinite(h['center_mm']).all() or not np.isfinite(h['axis']).all() or np.linalg.norm(h['axis'])<1e-12:raise ValueError('Invalid explicit hole geometry')
                hole_config={'holes':holes,'default_diameter_mm':profile['roi']['diameter_mm'],
                             'default_height_mm':profile['roi']['height_mm'],'default_axis':[0,0,1],
                             'review_approved':True,'approval_mode':'USER_SPECIFIED_GEOMETRY_NOT_AUTOMATICALLY_VERIFIED'}
            else:
                seed=root/'config'/'shared_plate_holes_v13.json'
                if not seed.is_file() and profile['engine']=='v13_original':seed=root/'config'/'holes_fitted.json'
                hole_config=prepare_holes(rst.mesh,contacts,roles,profile,factor,seed,state/'hole_fit_diagnostics.json')
            implant_bounds=np.r_[bodies[roles['implant']]['min_mm'],bodies[roles['implant']]['max_mm']]
        else:
            # Program-controlled asymmetric contact can change the active pass
            # after remeshing. Check anatomical membership, not active-side equality.
            if roles!=common['body_refs'] or any(
                any(interfaces[j][key]!=common['interfaces'][j][key]
                    for key in ('host_real_id','graft_real_id')) for j in interfaces):
                raise ValueError(f'{case}: body/contact region IDs differ from A; explicit per-case anatomical mapping is required')
            bounds=np.r_[bodies[roles['implant']]['min_mm'],bodies[roles['implant']]['max_mm']]
            if not np.allclose(bounds,implant_bounds,atol=.25,rtol=0):raise ValueError(f'{case}: implant geometry differs from A; fixed-ROI convergence requires matching geometry')
        unit_checks[case]={'length':lu,'stress':su}
        sources.append({'mesh':case,'path':str(rstpath),'size':rstpath.stat().st_size,'mtime_ns':rstpath.stat().st_mtime_ns,
                        'times':list(map(float,rst.time_values)), 'geometry_input':str(geometry_dat),
                        'reference_state':profile.get('reference_state','saved_preload')})
        del rst,bodies,contacts,inventory,cnd
    runtime={**profile,**common,'case_interfaces':case_interfaces,'active_load_case':load_case,'active_studies':profile['load_cases'][load_case]['studies'],
             'unit_checks':unit_checks,'sources':sources,'warnings':warnings}
    load=profile['load_cases'][load_case]
    runtime.update(applied_torque_Nm=load['torque_Nm'],applied_axial_force_N=load['axial_force_N'],
                   load_description=f"{load['torque_Nm']:g} Nm torsion" if load['torque_Nm'] else f"{load['axial_force_N']:g} N axial force")
    write_json(state/'runtime.json',runtime)
    hole_path=state/'holes_fitted.json';write_json(hole_path,hole_config)
    for warning in warnings:print('WARNING:',warning,flush=True)
    print('Original IDs, units and fitted reference ROIs recorded in',state,flush=True)
    return state/'runtime.json',hole_path


def archive_outputs(root,studies,cases,load_case):
    """Retire old generated outputs only; original solver files are never moved."""
    if root.resolve() not in studies.resolve().parents:raise ValueError('Study output directory must remain inside this analysis folder')
    history=root/'run_history'/load_case/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    targets=[studies/name for name in ('convergence','interface_micromotion','load_sharing')]
    targets += [studies/case/name for case in cases for name in ('output','geometry_review','geometry_review_v11')]
    for target in targets:
        if not target.exists():continue
        resolved=target.resolve()
        if studies.resolve() not in resolved.parents:raise ValueError('Generated-output archive target escaped the study directory')
        destination=history/target.relative_to(studies)
        if root.resolve() not in destination.resolve().parents:raise ValueError('Archive destination escaped this analysis')
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(target),str(destination))


def main(root=None,argv=None):
    root=Path(root or Path(__file__).resolve().parents[1]).resolve()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-case',choices=('torsion','compression'),default='torsion')
    parser.add_argument('--check-inputs',action='store_true',help='Check required files for every refinement; do not read multi-GB RSTs')
    parser.add_argument('--check-loads',action='store_true',help='Check input load-case evidence without opening RSTs')
    parser.add_argument('--prepare-only',action='store_true',help='Validate geometry/units and write inventories; do not run stress analysis')
    parser.add_argument('--strict',action='store_true',help='Stop on scientific review flags after diagnostics have been written')
    parser.add_argument('--torque-Nm',type=float)
    parser.add_argument('--axial-force-N',type=float)
    parser.add_argument('--preload-time',type=float)
    parser.add_argument('--final-time',type=float)
    args=parser.parse_args(argv)
    profile=json.loads((root/'analysis_config.json').read_text(encoding='utf-8'))
    from .study_setup import input_check,write_json,validate_profile,load_case_check
    from .study_profile import profile_for_load
    validate_profile(profile)
    state=root/'run_state'/args.load_case;state.mkdir(parents=True,exist_ok=True)
    check=input_check(root,profile,args.load_case);write_json(state/'input_check.json',check)
    for missing in check['missing_required']:print('MISSING REQUIRED:',missing,flush=True)
    for case in check['unconfirmed_mesh_sizes']:
        print(f'UNCONFIRMED MESH SIZE: {args.load_case} {case}; set the verified refinement size (mm) in analysis_config.json -> load_cases -> {args.load_case} -> mesh_sizes_mm',flush=True)
    for missing in check['missing_diagnostics']:print('WARNING optional diagnostic missing:',missing,flush=True)
    for case in check['unconfigured_case_directories']:
        print(f'INFO: {case} is outside the configured refinement sequence; its files are preserved and excluded from this analysis',flush=True)
    if args.check_inputs:return 2 if check['missing_required'] or check['unconfirmed_mesh_sizes'] else 0
    if args.check_loads:
        if check['missing_required'] or check['unconfirmed_mesh_sizes']:return 2
        load_check=load_case_check(root,profile,args.load_case);write_json(state/'load_case_check.json',load_check)
        for error in load_check['errors']:print('INPUT LOAD ERROR:',error,flush=True)
        # A read-only preflight must not erase the previous analysis status.
        return 2 if load_check['errors'] else 0
    status={'reconstruction':profile['name'],'load_case':args.load_case,'status':'STARTED','current_outputs_valid':False}
    write_json(state/'run_status.json',status)
    if check['missing_required']:
        status.update(status='MISSING_REQUIRED_INPUTS',error='Place file.rst and ds.dat in each prescribed refinement; see input_check.json')
        write_json(state/'run_status.json',status);return 2
    if check['unconfirmed_mesh_sizes']:
        status.update(status='MESH_SIZES_UNCONFIRMED',error='Confirm compression mesh_sizes_mm in analysis_config.json before analysis')
        write_json(state/'run_status.json',status);return 2
    load_check=load_case_check(root,profile,args.load_case);write_json(state/'load_case_check.json',load_check)
    if load_check['errors']:
        for error in load_check['errors']:print('INPUT LOAD ERROR:',error,flush=True)
        status.update(status='LOAD_CASE_CONFLICT',error='See load_case_check.json',current_outputs_valid=False)
        write_json(state/'run_status.json',status);return 2
    for attr,key in [('preload_time','preload_time'),('final_time','final_time')]:
        if getattr(args,attr) is not None:profile[key]=getattr(args,attr)
    if profile['preload_time']>=profile['final_time']:parser.error('preload time must precede final time')
    load=profile['load_cases'][args.load_case]
    if args.torque_Nm is not None:load['torque_Nm']=args.torque_Nm
    if args.axial_force_N is not None:load['axial_force_N']=args.axial_force_N
    validate_profile(profile)
    profile=profile_for_load(profile,args.load_case,require_sizes=True)
    # Preserve the established torsion source exactly. Compression uses the
    # configured copy so captions and load-reference metadata cannot say 10 Nm.
    original_torsion=profile['engine']=='v13_original' and args.load_case=='torsion'
    engine=root if original_torsion else root/'engine'
    sys.path.insert(0,str(engine))
    try:
        if original_torsion:
            if args.prepare_only:
                # The original reference's geometry is deliberately preserved.
                runtime,holes=prepare(root,profile,args.load_case,engine)
                status.update(status='PREPARED_NOT_ANALYZED');write_json(state/'run_status.json',status);return 0
            # Preserve frozen plot sources; enforce export DPI in the child process.
            command=[sys.executable,str(root.parent/'study_support'/'figure_resolution.py'),
                     '--script',str(root/'run_all.py'),'--studies',str(root/load['studies']),
                     '--config',str(root/'config'/'holes_fitted.json'),'--reference',str(root/'config'/'reference_screw_regions.json'),
                     '--v11-geometry-config',str(state/'load_sharing_geometry.json')]
        else:
            runtime,holes=prepare(root,profile,args.load_case,engine)
            if args.prepare_only:
                status.update(status='PREPARED_NOT_ANALYZED');write_json(state/'run_status.json',status);return 0
            command=[sys.executable,str(root/'framework'/'configured_entry.py'),'--runtime',str(runtime),'--holes',str(holes),'--root',str(root)]
        command += ['--time',str(profile['final_time']),'--interface-preload-time',str(profile['preload_time']),
                    '--v11-distance-mm',str(profile['host_plane_distance_mm']),
                    '--v9-applied-torque-Nm',str(load['torque_Nm']),'--v9-applied-axial-force-N',str(load['axial_force_N'])]
        verified_units=profile.get('case_units',{}) if original_torsion else json.loads(runtime.read_text(encoding='utf-8'))['unit_checks']
        if verified_units:
            overrides=','.join(f'{case}={v["stress"]}' for case,v in verified_units.items() if v.get('stress'))
            if overrides:command+=['--stress-units',overrides]
        if args.strict:command+=['--v9-strict','--v10-strict-validation']
        archive_outputs(root,root/load['studies'],profile['mesh_sizes_mm'],args.load_case)
        code=subprocess.run(command,cwd=root).returncode
        if code==0:
            # Apply the same presentation to all reconstructions/load cases.
            # This explicit pass reads native data; analysis never consumes its
            # display artifacts or substitutes zero ECT in numerical recovery.
            for figure_case in profile['mesh_sizes_mm']:
                code=subprocess.run([sys.executable,str(root/'framework'/'refresh_views.py'),
                    '--model-root',str(root),'--case',figure_case,'--load-case',args.load_case],cwd=root).returncode
                if code:break

        status.update(status='COMPLETED_REVIEW_QUALITY_FLAGS' if code==0 else 'FAILED',returncode=code,current_outputs_valid=code==0,
                      scientific_validation='Execution success is not independent Mechanical force/moment validation',
                      command=command)
        write_json(state/'run_status.json',status)
        return code
    except Exception as exc:
        status.update(status='FAILED',error=f'{type(exc).__name__}: {exc}',current_outputs_valid=False)
        write_json(state/'run_status.json',status)
        traceback.print_exc();return 1
