"""Single entrypoint for reproducible ANSYS plate post-processing.

Run from the project directory: .\\.venv\\Scripts\\python.exe run_all.py
V12: geometry reviews are generated on every full run; manual acceptance is
not required. Numerical geometry safety checks remain active.
All downstream outputs are overwritten/recreated on each successful rerun.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)
import argparse, json, re, sys, traceback
from pathlib import Path
from ansys.mapdl import reader
import numpy as np
import pyvista as pv
from export_plate_and_axes import extract
from stage_timing import timed
from preview_fit import main as geometry_review
from analyze_plate import analyze_study
from sensitivity import run as sensitivity
from mesh_convergence import run as convergence

STUDIES = CASES
# ANSYS /UNITS names. The unit command is a declaration, not proof of actual load setup.
ANSYS_UNITS={'MPA':('mm','MPa'),'MKS':('m','Pa'),'SI':('m','Pa'),'CGS':None,'BFT':None,'BIN':None,'MKS':('m','Pa')}

def study_units(datfile, rst, overrides):
    """Choose length from actual RST coordinate scale, stress from verified DS /UNITS.

    Dimension checking protects against the 1000x scaling problem found in D.
    When /UNITS is absent, a manual stress-unit override is required; coordinate
    magnitude alone cannot establish stress units safely.
    """
    raw=np.asarray(rst.mesh.nodes,dtype=float)
    span=np.ptp(raw,axis=0)
    length=float(max(span))
    if 0.05 < length < 1.5:lu='m'
    elif 50 < length < 1500:lu='mm'
    else:raise ValueError(f'Raw mesh extent {span} has an unexpected size. Check ANSYS coordinates/units.')
    su=None;declared=None
    if datfile.exists():
        data=datfile.read_text(encoding='latin-1',errors='replace')
        matches=re.findall(r'(?im)^\s*/UNITS\s*,\s*([A-Z]+)',data)
        if matches:
            declared=matches[-1].upper()
            pair=ANSYS_UNITS.get(declared)
            if pair:
                expected_lu, su=pair
                if expected_lu!=lu:
                    print(f'WARNING: /UNITS,{declared} declares {expected_lu}, but actual coordinates look like {lu}. '
                          'Using measured coordinate scale; verify ANSYS project units.',flush=True)
            else:print(f'WARNING: Unsupported /UNITS,{declared}; supply stress override.',flush=True)
    if overrides is not None:su=overrides
    if su is None:
        raise ValueError(f'Cannot establish stress units for {datfile.parent}. '
                         'Provide ds.dat containing /UNITS,MPA or /UNITS,MKS; '
                         'or pass --stress-units A=Pa,B=Pa,C=Pa,D=MPa AFTER verification.')
    return lu,su,declared,span

def parse_stress(text):
    if not text:return {}
    d={}
    for part in text.split(','):
        k,sep,v=part.partition('=')
        if not sep or k not in STUDIES or v not in ('Pa','MPa'):
            raise ValueError('Override format: A=Pa,B=Pa,C=Pa,D=MPa')
        d[k]=v
    return d

def main(args):
    root=Path(args.studies);cfg=Path(args.config)
    overrides=parse_stress(args.stress_units)
    print('v6: checking original ANSYS inputs and available results ...',flush=True)
    missing=[str(root/s/'file.rst') for s in STUDIES if not (root/s/'file.rst').is_file()]
    if missing:raise FileNotFoundError('Missing RST file(s): '+', '.join(missing))
    if not cfg.is_file():raise FileNotFoundError('Model-specific hole preparation is required before analysis')
    # Reference fitting is done once. Re-running with an approved config does not refit axes.
    approved=cfg.exists() and bool(json.loads(cfg.read_text(encoding='utf-8')).get('review_approved'))
    if cfg.exists() and not approved:
        print('Reference config is not approved. Its original fitted axes will be retained/reviewed.',flush=True)
    logs=[];baseline_bounds=None
    for name in STUDIES:
        folder=root/name;raw=folder/'file.rst';ds=folder/'ds.dat'
        rst=reader.read_binary(raw,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
        tt=np.asarray(rst.time_values,float)
        matches=np.flatnonzero(np.isclose(tt,args.time,rtol=0,atol=1e-6))
        if not len(matches):raise ValueError(f'{name}: expected result time {args.time:g} absent. Available times {tt.tolist()}')
        k=int(matches[-1])
        lu,su,unit,rawspan=study_units(ds,rst,overrides.get(name))
        print(f'{name}: selected RST set {k} at t={tt[k]:g}; length={lu}, stress={su}, /UNITS={unit or "unknown"}',flush=True)
        # Prevent stale outputs: regenerate the VTU and metadata from the current RST every run.
        timed(f'{name}: stress export', extract, raw,folder/'plate_results.vtu',cfg,Path(args.reference),
                fit_geometry=(name=='A' and not cfg.exists()),
                plate_ref=args.plate_ref,length_unit=lu,stress_unit=su,result_set=k,reader_result=rst)
        mesh=pv.read(folder/'plate_results.vtu')
        b=np.array(mesh.bounds,float)
        if baseline_bounds is None:baseline_bounds=b
        elif not np.allclose(b,baseline_bounds,rtol=0,atol=.25):
            raise ValueError(f'{name}: plate bounds differ from A by {np.max(abs(b-baseline_bounds)):.3f} mm. '
                             'Do not compare dissimilar geometry.')
        ss=np.asarray(mesh.cell_data['von_mises_MPa'],float)
        if np.any(~np.isfinite(ss)) or ss.min()<0:raise ValueError(f'{name}: nonphysical/nonfinite von Mises array')
        if np.percentile(ss,99)>3000 or np.max(ss)<.001:
            print(f'WARNING {name}: unusual stress magnitudes, verify /UNITS and ANSYS Mechanical stress values.',flush=True)
        logs.append({'model':name,'file':str(raw),'rst_time':float(tt[k]),'rst_set_zero_based':k,
                     'input_length_unit':lu,'input_stress_unit':su,'declared_units':unit,
                     'plate_elements':mesh.n_cells,'plate_bounds_mm':b.tolist(),
                     'max_stress_MPa':float(ss.max())})
        del rst
        if name=='A' and not approved:
            # V12: Preserve geometry-review figures, but do not require the
            # manual approval/edit/relaunch cycle. The historical v6 processing
            # modules still require the boolean flag to execute, so enable it
            # operationally and record explicitly that human review was bypassed.
            timed(f'{name}: geometry figures', geometry_review, folder/'plate_results.vtu',cfg,folder/'geometry_review')
            Path('v6_preflight.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
            shared=json.loads(cfg.read_text(encoding='utf-8'))
            shared['review_approved']=True
            shared['approval_mode_v12']='AUTOMATIC_CONTINUATION_NOT_HUMAN_APPROVAL'
            cfg.write_text(json.dumps(shared,indent=2)+'\n',encoding='utf-8')
            approved=True
            print('V12: hole-cylinder geometry preview generated; proceeding automatically. '
                  'Review the images before scientific interpretation.',flush=True)
    # Enforce the chosen baseline ROI dimensions throughout A–D even when an old
    # approved v3 config still contains the historical 12 mm default.
    shared=json.loads(cfg.read_text(encoding='utf-8'))
    changed=False
    for h in shared['holes']:
        if float(h.get('diameter_mm', shared.get('default_diameter_mm',args.diameter)))!=args.diameter or float(h.get('height_mm',shared.get('default_height_mm',args.height)))!=args.height:
            changed=True
        h['diameter_mm']=float(args.diameter);h['height_mm']=float(args.height)
    shared['default_diameter_mm']=float(args.diameter)
    shared['default_height_mm']=float(args.height)
    if changed:print(f'INFO: overriding historical ROI sizes with fixed D={args.diameter:g} mm, H={args.height:g} mm; centers and axes unchanged.',flush=True)
    cfg.write_text(json.dumps(shared,indent=2),encoding='utf-8')
    # Refresh all outputs; remove old PNGs to prevent stale figures after changing settings.
    for name in STUDIES:
        folder=root/name
        # Reports always reflect the approved common geometry, including both YZ directions.
        timed(f'{name}: geometry figures', geometry_review, folder/'plate_results.vtu',cfg,folder/'geometry_review')
        figdir=folder/'output'/'figures'
        if figdir.exists():
            for image in figdir.glob('*.png'):image.unlink()
        timed(f'{name}: ROI statistics and figures', analyze_study, folder,cfg,make_plots=True)
    sens=root/'A'/'output'/'sensitivity'
    if sens.exists():
        for image in sens.glob('*.png'):image.unlink()
    timed('ROI diameter sensitivity', sensitivity, root/'A',cfg,height=args.height)
    conv=root/'convergence'
    if conv.exists():
        for image in conv.glob('*.png'):image.unlink()
    timed('Mesh convergence', convergence, root,cfg,hole_id=args.hole,diameter=args.diameter,height=args.height)
    timed('Supplementary 8 mm volume convergence', convergence, root,cfg,hole_id=args.hole,diameter=args.diameter,height=8.0,output_folder=root/'convergence_height_8mm')
    (root/'v6_run_manifest.json').write_text(json.dumps({'inputs_and_unit_checks':logs,'hole':args.hole,
                'roi_diameter_mm':args.diameter,'roi_height_mm':args.height,
                'interpretation_warning':'Whole intersecting FE elements; selection volume varies with mesh.'},indent=2),encoding='utf-8')
    print(refinement_text('\nSUCCESS: A–D figures, selection VTUs, sensitivity and convergence refreshed.'),flush=True)
    # NEW IN V8, after all unchanged v6/v7 processing and outputs have finished:
    # Lazily import micromotion code here so its plotting settings do NOT affect
    # any historical v6 figures or calculations. All additional files are
    # written in dedicated interface_micromotion folders.
    if not args.v9_skip_v8_micromotion:
        from interface_micromotion import run as run_interface_micromotion
        timed('Interface micromotion', run_interface_micromotion, root, preload_time=args.interface_preload_time,
                                 final_time=args.time,
                                 min_coverage=args.interface_min_coverage)
        print(refinement_text('SUCCESS v8: proximal/distal micromotion maps, full-model interface overview figures, and A–D summary refreshed.'), flush=True)
    else:
        # Compression-only ANSYS cases need not produce v8 plots originally
        # labelled as 10 Nm torsion. This is explicit opt-in; defaults unchanged.
        print('INFO: v8 micromotion stage skipped by explicit v9 compression-mode option.',flush=True)
    # V12 AUTOMATIC geometry preview (manual approval removed).
    # Actual screw/body and cross-sectional validity checks remain mandatory.
    # The two contact pairs and symmetric sections are visually verified on A.
    # They are NEVER picked independently by mesh refinement after approval.
    from geometry_approval_v11 import preview as preview_load_geometry
    approved_load_geom,cuts_v11,geom_v11=timed('Section/contact geometry figures', preview_load_geometry,
        root,args.v11_geometry_config,distance_mm=args.v11_distance_mm,
        clearance_mm=args.v9_screw_clearance_mm)
    if not approved_load_geom:
        raise ValueError('V12: section/contact geometry validation failed. '
                         'Manual approval has been bypassed, but unsafe section '
                         'locations must be corrected. Review '
                         'load_cases/torsion/studies/A/geometry_review_v11/cross_section_positions.csv '
                         'and config/load_sharing_geometry_v11.json.')
    # ADDITIVE V9 STAGE ONLY: neither the v6 stress workflow nor any v7/v8
    # micromotion routine is modified. The new stage writes to load_sharing/.
    from loadshare_run import run as run_v9_load_sharing
    timed('Contact and section load sharing', run_v9_load_sharing, root, preload_time=args.interface_preload_time,
                       final_time=args.time,
                       applied_torque_Nm=args.v9_applied_torque_Nm,
                       applied_axial_force_N=args.v9_applied_axial_force_N,
                       screw_clearance_mm=args.v9_screw_clearance_mm,
                       max_move_mm=args.v9_max_move_mm,
                       section_tolerance_percent=args.v9_section_tolerance_percent,
                       strict=args.v9_strict,approved_cuts=cuts_v11,approved_geometry=geom_v11)
    print(refinement_text('SUCCESS v9: load sharing attempted for A-D; read warnings.csv and quality flags before interpreting.'), flush=True)
    # ADDITIVE V10 VALIDATION: this imports no v6-v9 numerical kernels and
    # neither changes earlier figures nor edits ANSYS sources. It reads the
    # text logs, optional monitor history, and freshly regenerated v9 CSVs.
    from solver_validation_v10 import run as run_v10_validation
    timed('Solver validation', run_v10_validation, root, preload_time=args.interface_preload_time, final_time=args.time,
                       applied_torque_Nm=args.v9_applied_torque_Nm,
                       applied_axial_force_N=args.v9_applied_axial_force_N,
                       tolerance_percent=args.v10_validation_tolerance_percent,
                       strict=args.v10_strict_validation)
    print('SUCCESS v10: solver-log, monitor, equilibrium and CND validation tables refreshed.', flush=True)
    # V11 reporting runs last: new charts and readable flattened CSV tables.
    # Important: flatten CSVs only AFTER v10 reads original v9 vector fields.
    from report_v11 import run as run_v11_reports
    timed('Final reports', run_v11_reports, root,applied_torque_Nm=args.v9_applied_torque_Nm,
                    applied_axial_force_N=args.v9_applied_axial_force_N)
    print('SUCCESS v13: geometry previews, fixed cross-sections, contact and section integration charts, and flat CSV tables refreshed.',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies',default='load_cases/torsion/studies');p.add_argument('--config',default='config/holes_fitted.json')
    p.add_argument('--reference',default='config/reference_screw_regions.json')
    p.add_argument('--time',type=float,default=3.0);p.add_argument('--plate-ref',type=int,default=4)
    p.add_argument('--hole',type=int,default=3);p.add_argument('--diameter',type=float,default=5.5)
    p.add_argument('--height',type=float,default=12.0)
    p.add_argument('--stress-units',default=None,help='Verified overrides, e.g. A=Pa,B=Pa,C=Pa,D=MPa')
    # v9 options affect only the additive load-sharing stage; supplied loads
    # are references for percentages, NOT automatically verified solver loads.
    p.add_argument('--v9-applied-torque-Nm',type=float,default=10.0)
    p.add_argument('--v9-applied-axial-force-N',type=float,default=0.0)
    p.add_argument('--v9-screw-clearance-mm',type=float,default=3.0)
    p.add_argument('--v9-max-move-mm',type=float,default=3.0)
    p.add_argument('--v9-section-tolerance-percent',type=float,default=5.0)
    p.add_argument('--v9-strict',action='store_true')
    p.add_argument('--v9-skip-v8-micromotion',action='store_true',help='For compression-only studies; leaves original v8 source unchanged')
    # v10-only options affect only the NEW textual validation layer.
    p.add_argument('--v10-validation-tolerance-percent',type=float,default=5.0)
    p.add_argument('--v10-strict-validation',action='store_true',
                   help='Return nonzero if any v10 review flag is raised, after writing audit files')
    # V11 geometry approval: omit --v11-distance-mm on reruns to keep the
    # currently proposed/saved symmetric distance; changing it resets approval.
    p.add_argument('--v11-distance-mm',type=float,default=120.0,
                   help='Symmetric spacing from fixed graft_midshaft plane to host planes, in mm')
    p.add_argument('--v11-geometry-config',default='config/load_sharing_geometry_v11.json')
    # v8-only parameters do not modify any v6 calculation or figure.
    p.add_argument('--interface-preload-time',type=float,default=2.0)
    p.add_argument('--interface-min-coverage',type=float,default=0.90)
    a=p.parse_args()
    try:sys.exit(main(a))
    except Exception as e:
        print(f'\nERROR: {e}\nCorrect the source/units/configuration and rerun the SAME command.',file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
