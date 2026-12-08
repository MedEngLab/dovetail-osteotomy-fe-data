"""Native RST processing in an isolated process with the existing v13 engine.

The three cases are coefficients, never mesh-refinement stages. Consequently
mesh convergence/diameter-sensitivity entry points are deliberately not called.
Reference geometry, ROIs, section planes and torque origin come from mu=0.4.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from .friction_sensitivity import (CASES, REFERENCE, STUDY_NAME, empty_case, finite,
                                  host_twist, qualified_section_split, read_csv,
                                  save_csv, save_json, set_metric)
from .friction_inputs import apdl_evidence, compare_evidence, verify_interface_friction
from .friction_mesh import physical_mesh, compare_physical_mesh


def array_hash(*arrays):
    result = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        result.update(str(a.shape).encode()); result.update(str(a.dtype).encode())
        result.update(memoryview(a).cast('B'))
    return result.hexdigest()


def geometry_and_friction_checks(study, runtime, evidences):
    from ansys.mapdl import reader
    from .study_setup import mesh_inventory
    checks, reference_mesh, reference_other_friction = {}, None, None
    # Reference always comes first, independent of display/x-axis order.
    ordered = [(.4, REFERENCE)]+[(mu, c) for mu, c in CASES if c != REFERENCE]
    for mu, case in ordered:
        result = reader.read_binary(study/case/'file.rst', read_mesh=True, parse_vtk=False, flag_vtk_parse=False)
        mesh = result.mesh; offsets = mesh._elem_off[:-1]
        factor = 1000. if runtime['unit_checks'][case]['length'] == 'm' else 1.
        _, contacts, _ = mesh_inventory(mesh, study/case/'ds.dat', factor)
        roles = runtime['body_refs']; bones = {roles[k] for k in ('proximal_host', 'graft', 'distal_host')}
        groups = {'osteotomy': set(), 'plate_bone': set()}
        real_ids = {'osteotomy': set(), 'plate_bone': set()}
        for real, row in contacts.items():
            pairs = [(a,b) for a in row['contact'] for b in row['target']]
            if any({a,b} in ({roles['graft'],roles['proximal_host']}, {roles['graft'],roles['distal_host']}) for a,b in pairs):
                real_ids['osteotomy'].add(real)
            if any((a == roles['implant'] and b in bones) or (b == roles['implant'] and a in bones) for a,b in pairs):
                real_ids['plate_bone'].add(real)
        for name, ids in real_ids.items():
            selected = (np.asarray(mesh.etype) == 174) & np.isin(mesh.elem_real_constant, list(ids))
            groups[name] = sorted(map(int, np.unique(mesh._elem[offsets[selected]])))
        errors = verify_interface_friction(evidences[case]['friction_by_material'], groups, mu)
        if evidences[case]['warnings']:
            errors += evidences[case]['warnings']
        signature = array_hash(np.asarray(mesh.nnum), np.asarray(mesh.nodes, dtype=np.float64)*factor,
                               np.asarray(mesh._elem), np.asarray(mesh._elem_off), np.asarray(mesh.etype))
        snapshot = physical_mesh(mesh,factor)
        if reference_mesh is None:
            reference_mesh = snapshot
        mesh_comparison = compare_physical_mesh(reference_mesh,snapshot)
        errors.extend(mesh_comparison['errors'])
        varied = set(groups['osteotomy']) | set(groups['plate_bone'])
        other = {k:v for k,v in evidences[case]['friction_by_material'].items() if int(k) not in varied}
        if reference_other_friction is None:
            reference_other_friction = other
        elif other != reference_other_friction:
            errors.append('Friction changed outside the osteotomy and plate-bone groups')
        checks[case] = {'mu': mu, 'mesh_signature_sha256': signature, 'contact_material_groups': groups,
                        'physical_mesh_comparison':mesh_comparison,
                        'contact_real_ids': {k:sorted(v) for k,v in real_ids.items()},
                        'saved_times': list(map(float, result.time_values)), 'errors': errors}
        del result, mesh, snapshot
    save_json(study/'results/geometry_and_friction_checks.json', checks)
    errors = [case+': '+error for case,row in checks.items() for error in row['errors']]
    if errors:
        raise ValueError('\n'.join(errors))
    return checks


def common_geometry(study, runtime):
    """Reuse the established geometric section planner on mu=0.4 only."""
    from ansys.mapdl import reader
    from interface_micromotion import body_node_lists, contact_surface, lookup
    from loadshare_sections import screw_intervals
    from geometry_approval_v11 import section_plan
    reference = reader.read_binary(study/REFERENCE/'file.rst', read_mesh=True, parse_vtk=False, flag_vtk_parse=False)
    mesh = reference.mesh; offsets = mesh._elem_off[:-1]
    fac = 1000. if runtime['unit_checks'][REFERENCE]['length'] == 'm' else 1.
    bodies = body_node_lists(mesh, offsets); surfaces = {}
    for junction, pair in runtime['interfaces'].items():
        sides = [contact_surface(mesh, offsets, pair[side+'_real_id'], bodies, fac) for side in ('host','graft')]
        surfaces[junction] = dict(zip(('host','graft'), sides))
    for role in ('proximal_host','distal_host','graft'):
        body = bodies[runtime['body_refs'][role]]
        body['nodes_xyz_mm'] = lookup(mesh.nnum, mesh.nodes, body['nodes'])*fac
    screws = screw_intervals(mesh, offsets, fac)
    cuts, flags, info = section_plan(surfaces, bodies, screws, length_factor=fac,
                                    clearance=3., distance_mm=runtime['host_plane_distance_mm'])
    origin = np.mean([surfaces[j]['host']['coords_mm'].mean(axis=0) for j in surfaces], axis=0)
    geometry = {'cuts': cuts, 'quality_flags': flags, **info, 'origin_global_mm': origin.tolist(),
                'signature_sources': {'origin_global_mm': origin.tolist(),
                    'interface_z_ranges_mm': {j:[float(surfaces[j]['host']['coords_mm'][:,2].min()),
                                                float(surfaces[j]['host']['coords_mm'][:,2].max())] for j in surfaces}},
                'reference_case': REFERENCE, 'reference_coefficient': .4}
    save_json(study/'run_state/torsion/load_sharing_geometry.json', geometry)
    return geometry


def collect_rois_and_motion(study, cases, holes, settings):
    detailed = []
    for case in cases:
        folder = study/case['case']
        rows = read_csv(folder/'output/hole_stress_summary.csv')
        locations = {int(h['id']):h['center_mm'] for h in holes['holes']}
        valid = []
        for row in rows:
            hole = int(row['hole_id']); value = finite(row['volume_weighted_mean_MPa'])
            detailed.append({'mu':case['mu'], 'case':case['case'], **row,
                             'center_xyz_mm':json.dumps(locations[hole])})
            set_metric(case, f'hole_{hole}_volume_weighted_mean_MPa', value, 'output/hole_stress_summary.csv; fixed D=5.5 mm/H=8 mm cylinder')
            if value is not None:
                valid.append((value,hole))
        if len(valid) == 8:
            value, hole = max(valid)
            set_metric(case, 'highest_regional_mean_MPa', value, 'Maximum of eight fixed-ROI volume-weighted means')
            case.update(highest_regional_hole_id=hole, highest_regional_center_xyz_mm=locations[hole])
        for junction in ('proximal','distal'):
            path = folder/'output/interface_micromotion'/f'{junction}_host_projection_micromotion.csv'
            rows = read_csv(path)
            quality = json.loads((folder/'output/interface_micromotion/micromotion_quality_and_methods.json').read_text())
            cov = quality['interfaces'][junction]['coverage_fraction']
            set_metric(case, junction+'_micromotion_coverage_percent', 100*cov, 'Accepted host nodes / requested host nodes')
            if cov < settings['minimum_pairing_coverage'] or not rows:
                case['quality_flags'].append(junction+': inadequate pairing coverage'); continue
            normal = np.array([finite(r.get('signed_normal_increment_mm')) for r in rows], float)
            tangent = np.array([finite(r.get('tangential_increment_magnitude_mm')) for r in rows], float)
            # Read the established exporter names rather than guessing column offsets.
            if not np.isfinite(normal).all() or not np.isfinite(tangent).all():
                raise ValueError('Micromotion sample schema/values not recognized: '+str(path))
            set_metric(case, junction+'_tangential_max_mm', np.max(tangent), str(path.relative_to(study)))
            set_metric(case, junction+'_tangential_p95_mm', np.percentile(tangent,95), 'Unweighted 95th percentile across accepted host nodes')
            set_metric(case, junction+'_normal_opening_max_mm', max(0.,float(normal.max())), 'Maximum positive signed normal increment across accepted host nodes')
            case['quality_flags'] += [junction+': '+str(x) for x in quality['interfaces'][junction]['flags']]
    save_csv(study/'results/screw_hole_stress_details.csv', detailed)


def pressure_descriptors(result, mesh, surface, k, fac, sf, nnum, displacement):
    """Recorded pressure descriptors and approximate status areas on current tri6.

    Missing ECT contributes to nominal area, never zero numerical pressure/open
    status. Status is categorical nearest-corner quadrature, not interpolation.
    Whole-interface status fractions require complete ECT; partial recorded-area
    fractions and unknown area are retained separately for auditing.
    """
    from interface_micromotion import lookup
    from loadshare_contact import read_ect
    from fast_contact import contact_quad_tri6, _L
    coordinates = surface['tri_coords_mm']+lookup(nnum, displacement, surface['tri_nodes'])
    indexes = np.asarray(surface['element_indices']) if 'element_indices' in surface else np.flatnonzero(
        (np.asarray(mesh.etype)==174) & (np.asarray(mesh.elem_real_constant)==surface['real_id']))
    header = result._element_solution_header(k)
    nominal, recorded, integral, peak, missing = 0., 0., 0., None, 0
    areas = {0:0.,1:0.,2:0.,3:0.}
    for index, xyz in zip(indexes,coordinates):
        ect = read_ect(result,k,int(index),header=header)
        normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
        if np.linalg.norm(normal) < 1e-12:
            raise ValueError('Degenerate contact geometry')
        pressure = np.zeros(3) if ect is None else np.asarray(ect['pressure_native'])*sf
        if (pressure < -1e-8).any():
            raise ValueError('Negative contact pressure')
        _, _, area, samples = contact_quad_tri6(xyz,np.maximum(pressure,0),normal,np.zeros(3))
        nominal += area
        if ect is None:
            missing += 1; continue
        recorded += area
        integral += sum(p*da for _,p,da in samples)
        peak = max(float(pressure.max()),peak if peak is not None else 0.)
        for barycentric, (_,_,da) in zip(_L,samples):
            status = int(ect['status'][int(np.argmax(barycentric))])
            areas[status] += float(da)
    complete = missing == 0 and recorded > 0
    return {'nominal_area_mm2':nominal,'recorded_area_mm2':recorded,'missing_ect_faces':missing,
            'pressure_corner_peak_MPa':peak,
            'pressure_recorded_area_mean_MPa':None if recorded <= 0 else integral/recorded,
            'pressure_nominal_area_mean_MPa':integral/nominal if complete else None,
            'pressure_recorded_area_fraction_percent':100*recorded/nominal if nominal > 0 else None,
            'open_area_fraction_percent':100*(areas[0]+areas[1])/nominal if complete else None,
            'sliding_area_fraction_percent':100*areas[2]/nominal if complete else None,
            'sticking_area_fraction_percent':100*areas[3]/nominal if complete else None,
            'recorded_status_areas_mm2':areas,
            'status_method':'Nearest recorded corner status at seven surface quadrature points; 0/1 open, 2 sliding, 3 sticking; approximate area partition',
            'pressure_method':'Corner peak and scalar pressure area integral on current quadratic geometry; missing ECT excluded numerically'}


def collect_native_metrics(study, case, runtime, geometry, settings):
    from ansys.mapdl import reader
    from interface_micromotion import body_node_lists, contact_surface, lookup, select_time
    from initial_reference import load_translations
    from loadshare_run import reac_state
    folder = study/case['case']; meta = json.loads((folder/'plate_results.metadata.json').read_text())
    fac = 1000. if meta['input_length_unit'] == 'm' else 1.
    sf = 1e-6 if meta['input_stress_unit'] == 'Pa' else 1.
    result = reader.read_binary(folder/'file.rst',read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
    mesh = result.mesh; offsets = mesh._elem_off[:-1]; bodies = body_node_lists(mesh,offsets)
    k0, k1 = [select_time(result,settings[key],case['case']) for key in ('preload_time','final_time')]
    surfaces = {junction:contact_surface(mesh,offsets,pair['selected_real_id'],bodies,fac)
                for junction,pair in runtime['case_interfaces'][case['case']].items()}
    # Fixed original host-section node bands; identical mesh guard ensures same membership.
    bands = {}; needed = [s['node_ids'] for s in surfaces.values()]
    for name in ('proximal_host','distal_host'):
        ids = bodies[runtime['body_refs'][name]]['nodes']
        xyz = lookup(mesh.nnum,mesh.nodes,ids)*fac
        z = next(c['z_mm'] for c in geometry['cuts'] if c['name']==name)
        mask = abs(xyz[:,2]-z) <= settings['stiffness_band_halfwidth_mm']
        bands[name] = (ids[mask],xyz[mask]); needed.append(ids[mask])
    needed = np.unique(np.concatenate(needed))
    n0,u0,_ = load_translations(result,k0,fac,required_nodes=needed)
    n1,u1,_ = load_translations(result,k1,fac,required_nodes=needed)
    details = []
    contacts = {r['junction']:r for r in read_csv(folder/'output/load_sharing/interface_contact_integrals.csv')}
    for junction,surface in surfaces.items():
        data = pressure_descriptors(result,mesh,surface,k1,fac,sf,n1,u1)
        details.append({'mu':case['mu'],'case':case['case'],'junction':junction,**data})
        for name in ('pressure_corner_peak_MPa','pressure_recorded_area_mean_MPa','pressure_nominal_area_mean_MPa',
                     'pressure_recorded_area_fraction_percent','open_area_fraction_percent','sticking_area_fraction_percent','sliding_area_fraction_percent'):
            set_metric(case,junction+'_'+name,data[name],
                       'Saved ECT on one physical selected pass; unknown faces excluded. '+data['status_method'],
                       'AVAILABLE_RECORDED_FIELD' if name.startswith('pressure') else 'AVAILABLE_APPROXIMATE_STATUS_AREA')
        row = contacts.get(junction,{})
        for target,source in (('active_area_mm2','cnd_active_contact_area_final_mm2'),
                              ('nominal_area_mm2','nominal_geometric_interface_area_mm2'),
                              ('active_area_fraction_percent','contact_area_fraction_percent')):
            set_metric(case,junction+'_'+target,row.get(source),'Validated CND actual active area / complete current nominal surface')
        force_error = finite(row.get('normal_force_cnd_validation_error_percent'))
        state_rows = read_csv(folder/'output/load_sharing'/f'{junction}_pressure_state_details.csv')
        all_states_complete = len(state_rows)==2 and all(
            finite(s.get('missing_ect_faces'))==0 and finite(s.get('cnd_normal_force_relative_error_percent')) is not None
            and float(s['cnd_normal_force_relative_error_percent']) <= settings['equilibrium_tolerance_percent'] for s in state_rows)
        for target,source in (('normal_pressure_torque_final_Nm','normal_torque_final_Nm'),
                              ('normal_pressure_torque_increment_Nm','normal_torque_increment_Nm')):
            complete = data['missing_ect_faces']==0 if target.endswith('final_Nm') else all_states_complete
            if force_error is not None and force_error <= settings['equilibrium_tolerance_percent'] and complete:
                set_metric(case,junction+'_'+target,row.get(source),'Established seven-point pressure integration on host; CND normal-force check passed')
            else:
                case['availability'][junction+'_'+target] = 'UNAVAILABLE: incomplete ECT or CND force validation absent/failed'
        case['availability'][junction+'_contact_sliding_distance_max_mm'] = 'UNAVAILABLE: no independently validated saved SLIDE decoder; tangential micromotion is not sliding distance'
        case['availability'][junction+'_frictional_torque_increment_Nm'] = 'UNAVAILABLE: saved scalar friction/CND resultant supplies no spatial tangential traction field'
    save_json(folder/'output/friction_pressure_details.json',details)
    # Independent saved RF is required to use the configured applied torque.
    origin = np.asarray(geometry['signature_sources']['origin_global_mm'])
    rf0,msg0 = reac_state(result,mesh,k0,fac,origin)
    rf1,msg1 = reac_state(result,mesh,k1,fac,origin)
    stiffness = {'reaction_reference_status':msg0,'reaction_final_status':msg1,
                 'host_band_halfwidth_mm':settings['stiffness_band_halfwidth_mm'],
                 'host_sample_node_ids':{k:list(map(int,v[0])) for k,v in bands.items()},
                 'section_planes':geometry['cuts']}
    try:
        if any('HOST' in flag for flag in geometry['quality_flags']):
            raise ValueError('Host section geometry safety checks failed')
        tuples = []
        for name in ('proximal_host','distal_host'):
            ids,xyz = bands[name]
            tuples.append((xyz,xyz+lookup(n0,u0,ids),xyz+lookup(n1,u1,ids)))
        twist,fit = host_twist(*tuples); stiffness.update(fit,relative_twist_rad=twist)
        set_metric(case,'relative_host_twist_rad',twist,'Kabsch relative host orientations on fixed section-node bands')
        if rf0 is None or rf1 is None:
            raise ValueError('Saved total support reaction unavailable; applied torque unverified')
        measured = -(rf1['moment_xyz_Nm'][2]-rf0['moment_xyz_Nm'][2])
        error = 100*abs(measured-settings['applied_torque_Nm'])/abs(settings['applied_torque_Nm'])
        stiffness.update(applied_torque_from_support_Nm=float(measured),applied_torque_error_percent=float(error))
        if error > settings['equilibrium_tolerance_percent']:
            raise ValueError('Saved support torque disagrees with configured applied increment')
        if abs(twist) < 1e-12 or twist*settings['applied_torque_Nm'] <= 0:
            raise ValueError('Zero twist or twist inconsistent with applied torque sign')
        k = abs(settings['applied_torque_Nm']/twist)
        set_metric(case,'torsional_stiffness_Nm_per_rad',k,'Applied incremental torque / relative fitted host twist; saved support-RF checked')
        intact = settings.get('intact_reference')
        if intact:
            set_metric(case,'relative_stiffness_percent_intact',100*k/intact['stiffness_Nm_per_rad'],intact['applicability_evidence'])
        else:
            case['availability']['relative_stiffness_percent_intact'] = 'UNAVAILABLE: no applicable intact stiffness reference supplied'
    except ValueError as exc:
        stiffness['error'] = str(exc); case['quality_flags'].append('STIFFNESS: '+str(exc))
    save_json(folder/'output/friction_stiffness_details.json',stiffness)
    return details


def run_native(project):
    project = Path(project).resolve(); study = project/STUDY_NAME
    settings = json.loads((study/'sensitivity_config.json').read_text(encoding='utf-8-sig'))
    from .friction_sensitivity import DEFAULTS
    settings = {**DEFAULTS,**settings}
    engine = project/'dovetail plate analysis/engine'
    sys.path.insert(0,str(engine))
    os.environ['FEMUR_FIGURE_STYLE'] = str(study/'figure_style.json')
    cases = [empty_case(mu,case,'NOT_EXTRACTED') for mu,case in CASES]
    validation = {'errors':[], 'stages':{},'source_engine':str(engine),
                  'method':'Existing configured v13 numerical modules; independent friction-study orchestration'}
    try:
        evidences = {case:apdl_evidence(study/case/'ds.dat') for _,case in CASES}
        save_json(study/'results/input_material_load_evidence.json',evidences)
        differences = [case+': '+error for _,case in CASES for error in compare_evidence(evidences[REFERENCE],evidences[case])]
        for case,evidence in evidences.items():
            title = evidence['title'].replace('_',' ').lower()
            if 'compression' in title and 'torsion' not in title:
                differences.append(case+': native input title identifies compression; supply the torsion results')
        if differences:
            raise ValueError('\n'.join(differences))
        profile = json.loads((project/'dovetail plate analysis/analysis_config.json').read_text())
        profile.update(name='Dovetail plate friction sensitivity', engine='configured_v13',
                       mesh_sizes_mm={REFERENCE:None,**{c:None for _,c in CASES if c!=REFERENCE}},
                       load_cases={'torsion':{'studies':'.','torque_Nm':settings['applied_torque_Nm'],
                                              'axial_force_N':settings['applied_axial_force_N']}},
                       **{key:settings[key] for key in ('preload_time','final_time','reference_state','case_units',
                                                        'body_refs','interfaces','holes','host_plane_distance_mm')})
        # Names are coefficient cases; None explicitly means no refinement size.
        save_json(study/'analysis_config.json',profile)
        from .study_launch import prepare
        runtime_path,holes_path = prepare(study,profile,'torsion',engine)
        runtime = json.loads(runtime_path.read_text()); os.environ['FEMUR_MODEL_RUNTIME'] = str(runtime_path)
        validation['geometry_and_friction'] = geometry_and_friction_checks(study,runtime,evidences)
        validation['stages']['native_preparation'] = 'COMPLETED'
        holes = json.loads(holes_path.read_text())
        # Identical eight fixed cylinders for every coefficient, fitted on mu=.4.
        holes.update(default_diameter_mm=5.5,default_height_mm=8.)
        for hole in holes['holes']:
            hole.update(diameter_mm=5.5,height_mm=8.)
        save_json(holes_path,holes)
        from ansys.mapdl import reader
        from export_plate_and_axes import extract
        from analyze_plate import analyze_study
        from interface_micromotion import select_time,run as micromotion
        for case in cases:
            folder = study/case['case']; units = runtime['unit_checks'][case['case']]
            result = reader.read_binary(folder/'file.rst',read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
            k = select_time(result,settings['final_time'],case['case'])
            extract(folder/'file.rst',folder/'plate_results.vtu',holes_path,study/'unused_reference.json',False,
                    runtime['body_refs']['implant'],units['length'],units['stress'],k,reader_result=result)
            del result
            analyze_study(folder,holes_path,make_plots=False)
        validation['stages']['stress_and_rois'] = 'COMPLETED'
        micromotion(study,preload_time=settings['preload_time'],final_time=settings['final_time'],
                    min_coverage=settings['minimum_pairing_coverage'])
        validation['stages']['micromotion'] = 'COMPLETED'
        geometry = common_geometry(study,runtime)
        from loadshare_run import run as load_sharing
        load_sharing(study,preload_time=settings['preload_time'],final_time=settings['final_time'],
                     applied_torque_Nm=settings['applied_torque_Nm'],applied_axial_force_N=settings['applied_axial_force_N'],
                     section_tolerance_percent=settings['equilibrium_tolerance_percent'],
                     approved_cuts=geometry['cuts'],approved_geometry=geometry)
        validation['stages']['contact_and_sections'] = 'COMPLETED_REVIEW_FLAGS'
        from solver_validation_v10 import run as solver_validation
        solver_validation(study,preload_time=settings['preload_time'],final_time=settings['final_time'],
                          applied_torque_Nm=settings['applied_torque_Nm'],applied_axial_force_N=settings['applied_axial_force_N'],
                          tolerance_percent=settings['equilibrium_tolerance_percent'])
        collect_rois_and_motion(study,cases,holes,settings)
        pressure_details = []
        for case in cases:
            case['quality_flags'] = [x for x in case['quality_flags'] if x!='NOT_EXTRACTED']
            pressure_details += collect_native_metrics(study,case,runtime,geometry,settings)
            folder = study/case['case']
            solver = json.loads((folder/'output/load_sharing/validation_v10/solver_validation_v10.json').read_text())
            case['quality_flags'] += solver['quality_flags']+geometry['quality_flags']
            totals = read_csv(folder/'output/load_sharing/section_equilibrium.csv')
            row = next((r for r in totals if r.get('section')=='graft_midshaft'),{})
            if row and row.get('model') != case['case']:
                case['quality_flags'].append('Section table case ID mismatch; load sharing withheld')
                row = {}
            split = qualified_section_split(row,settings['equilibrium_tolerance_percent'])
            for key,value in zip(('midshaft_graft_increment_torque_Nm','midshaft_implant_increment_torque_Nm'),split or (None,None)):
                set_metric(case,key,value,'Graft-midshaft integration; valid section, refinement and independent RF gates required')
            case['status'] = 'EXTRACTED_REVIEW_QUALITY_FLAGS' if case['quality_flags'] else 'EXTRACTED'
        save_json(study/'results/pressure_details.json',pressure_details)
        save_csv(study/'results/contact_pressure_details.csv',[
            {key:(json.dumps(value,sort_keys=True) if isinstance(value,dict) else value)
             for key,value in row.items()} for row in pressure_details])
        # Generate fresh four-receiver spatial fields using the established
        # figure-only reverse-pairing layer; scales are local to this study.
        from .figure_presentation import prepare_case,update_shared_style,render_case
        prepared = []
        for case in cases:
            location = prepare_case(study,case['case'],'torsion')
            report_path = location/'surface_fields.json'
            report = json.loads(report_path.read_text())
            report['model'] = f'Dovetail plate | μ = {case["mu"]:.1f}'
            save_json(report_path,report)
            prepared.append(location)
        update_shared_style(study,prepared)
        for case in cases:
            render_case(study,case['case'],'torsion',surfaces_only=True)
        validation['stages']['spatial_figures'] = 'COMPLETED'
        validation['status'] = 'COMPLETED_REVIEW_QUALITY_FLAGS'
        code = 0
    except Exception as exc:
        validation['errors'].append(f'{type(exc).__name__}: {exc}')
        validation['status'] = 'FAILED_OR_INCOMPLETE'; code = 1
        for case in cases:
            case['quality_flags'].append('NATIVE_RUN_INCOMPLETE: '+str(exc))
            case['status'] = 'PARTIAL_EXTRACTION' if any(v is not None for v in case['metrics'].values()) else 'UNAVAILABLE'
        traceback.print_exc()
    save_json(study/'results/native_results.json',cases)
    save_json(study/'results/native_validation.json',validation)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',required=True,type=Path)
    raise SystemExit(run_native(parser.parse_args().project_root))
