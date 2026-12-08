"""Explicit refresh of nail ROI reports from verified current stress exports.

This is a user-requested reporting revision, never a normal-run cache/resume.
Normal run_analysis still opens original solver files and runs every stage.
"""
from pathlib import Path
import argparse,datetime,json,os,shutil,sys
import numpy as np
from .study_profile import profile_for_load


def verify_export(folder,runtime,case):
    folder=Path(folder);rst=folder/'file.rst';vtu=folder/'plate_results.vtu'
    meta=json.loads((folder/'plate_results.metadata.json').read_text(encoding='utf-8'))
    if not vtu.is_file() or not rst.is_file():raise FileNotFoundError(f'{case}: saved stress export or original RST missing')
    evidence=next((s for s in runtime.get('sources',[]) if s['mesh']==case),None)
    if evidence and (rst.stat().st_size!=evidence['size'] or rst.stat().st_mtime_ns!=evidence['mtime_ns']):
        raise ValueError(f'{case}: native RST changed since the completed extraction; rerun the analysis')
    if vtu.stat().st_mtime_ns<rst.stat().st_mtime_ns:raise ValueError(f'{case}: stress export predates the current solver result')
    if meta['export_stress_unit']!='MPa' or meta['export_length_unit']!='mm':raise ValueError('Verified export units required')
    if abs(meta['time_value']-runtime['final_time'])>1e-6:raise ValueError('Exported state differs from configured final time')
    return meta


def _archive(root,paths):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    history=root/'run_history'/('nail_roi_12mm_'+stamp)
    for path in paths:
        if not path.exists():continue
        resolved=path.resolve()
        if root.resolve() not in resolved.parents:raise ValueError('Generated ROI archive escaped model folder')
        target=history/path.relative_to(root)
        if root.resolve() not in target.resolve().parents:raise ValueError('Archive destination escaped model folder')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(path),str(target))
    return history


def refresh(root,load_case='torsion'):
    root=Path(root).resolve();profile=profile_for_load(json.loads((root/'analysis_config.json').read_text(encoding='utf-8')),load_case,require_sizes=True)
    if profile['implant_kind']!='nail':raise ValueError('ROI refresh is restricted to nail models')
    state=root/'run_state'/load_case;runtime=json.loads((state/'runtime.json').read_text(encoding='utf-8'))
    studies=root/profile['load_cases'][load_case]['studies']
    evidence={case:verify_export(studies/case,runtime,case) for case in profile['mesh_sizes_mm']}
    config=json.loads((state/'holes_fitted.json').read_text(encoding='utf-8'))
    for h in config['holes']:
        if h['id']==1:h['id']=2
        h['diameter_mm']=5.5;h['height_mm']=12.
    if sorted(h['id'] for h in config['holes'])!=[2,3]:raise ValueError('Expected round nail holes 2 and 3 only')
    for fit in config.get('fit_diagnostics',[]):
        if fit.get('id')==1:fit['id']=2
    config['default_diameter_mm']=5.5;config['default_height_mm']=12.
    from .study_setup import label_nail_holes
    diagnostics=json.loads((state/'hole_fit_diagnostics.json').read_text(encoding='utf-8'))
    config['hole_labels']=label_nail_holes(config['holes'],diagnostics)
    config['warning']='Round holes 2 and 3 averaged; oval holes 1 and 4 labelled only. User confirmed H=12 mm.'
    archive=[]
    for case in profile['mesh_sizes_mm']:
        folder=studies/case
        archive.extend([folder/'output/figures',folder/'output/hole_stress_summary.csv',folder/'geometry_review'])
        archive.extend((folder/'output').glob('hole_*_selected.vtu'))
    archive.extend([studies/'A/output/sensitivity',studies/'convergence',studies/'convergence_height_8mm'])
    history=_archive(root,archive)
    shutil.copy2(state/'holes_fitted.json',history/'holes_fitted_before.json')
    config_path=state/'holes_fitted.json';config_path.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    runtime.update(hole_ids=[2,3],roi=profile['roi'],sensitivity_diameters_mm=profile['sensitivity_diameters_mm'])
    runtime['roi_revision']='User-requested D=5.5 mm H=12 mm and round-hole IDs 2/3; stress export unchanged'
    (state/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n',encoding='utf-8')
    os.environ['FEMUR_MODEL_RUNTIME']=str(state/'runtime.json');sys.path.insert(0,str(root/'engine'))
    from analyze_plate import analyze_study
    from preview_fit import main as geometry_review
    from sensitivity import run as sensitivity
    from mesh_convergence import run as convergence
    import pyvista as pv
    span_checks=[]
    for case in profile['mesh_sizes_mm']:
        folder=studies/case;mesh=pv.read(folder/'plate_results.vtu')
        for hole in config['holes']:
            delta=np.asarray(mesh.points)-hole['center_mm'];axis=np.asarray(hole['axis']);axis=axis/np.linalg.norm(axis)
            axial=delta@axis;radial=np.linalg.norm(delta-axial[:,None]*axis,axis=1)
            mask=radial<=hole['diameter_mm']/2+1e-8
            maximum=float(np.abs(axial[mask]).max()) if mask.any() else None
            if maximum is None or maximum>6.+1e-6:raise ValueError(f'{case} hole {hole["id"]}: 12 mm cylinder does not cover the full local nail node span; inspect axis/centering')
            span_checks.append({'case':case,'hole_id':hole['id'],'local_material_node_axial_min_mm':float(axial[mask].min()),
                'local_material_node_axial_max_mm':float(axial[mask].max()),'cylinder_half_height_mm':6.,
                'status':'ALL_LOCAL_NAIL_MESH_NODES_WITHIN_CYLINDER_HEIGHT','check_scope':'mesh nodes within the infinite 5.5 mm diameter cylinder; visual geometry review still required'})
        del mesh
        print('Refreshing nail ROIs',profile['name'],case,flush=True)
        geometry_review(folder/'plate_results.vtu',config_path,folder/'geometry_review')
        analyze_study(folder,config_path,make_plots=True)
    sensitivity(studies/'A',config_path,diameters=(5.5,6.,6.5,7.),height=12.)
    convergence(studies,config_path,hole_id=3,diameter=5.5,height=12.)
    convergence(studies,config_path,hole_id=3,diameter=5.5,height=8.,output_folder=studies/'convergence_height_8mm')
    report={'profile':profile['reconstruction_id'],'load_case':load_case,'baseline_diameter_mm':5.5,'baseline_height_mm':12.,
        'round_hole_ids':[2,3],'sensitivity_diameters_mm':[5.5,6.,6.5,7.],'supplementary_volume_series_height_mm':8.,
        'previous_outputs_archived':str(history),'source_export_checks':evidence,'span_checks':span_checks,
        'scope':'ROI reports regenerated from verified saved element stress exports; contact/micromotion/section calculations untouched'}
    manifest=studies/'v6_run_manifest.json'
    if manifest.is_file():
        shutil.copy2(manifest,history/'v6_run_manifest_before.json')
        previous=json.loads(manifest.read_text(encoding='utf-8'))
        previous.update(roi_diameter_mm=5.5,roi_height_mm=12.,roi_revision=str(state/'roi_revision_12mm.json'))
        manifest.write_text(json.dumps(previous,indent=2)+'\n',encoding='utf-8')
    (state/'roi_revision_12mm.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Completed ROI revision',profile['name'],flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-root',required=True);parser.add_argument('--load-case',default='torsion')
    args=parser.parse_args();refresh(args.model_root,args.load_case)
