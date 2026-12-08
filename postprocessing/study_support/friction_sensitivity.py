"""Independent friction study orchestration and auditable metric definitions.

No legacy model configuration, engine, native input or output is overwritten.
Unknown values are None in JSON and empty fields in CSV, never numerical zero.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

STUDY_NAME = 'friction-coefficient sensitivity study'
CASES = ((.2, 'sys-10_mu0p2'), (.4, 'sys-9_mu0p4'), (.6, 'sys-11_mu0p6'))
REFERENCE = 'sys-9_mu0p4'
INPUTS = ('ds.dat', 'file.cnd', 'file.mntr', 'file.rst', 'file0.err')
OPTIONAL_INPUTS = ('solve.out',)
DEFAULTS = {
    'preload_time': 2., 'final_time': 3., 'reference_state': 'saved_preload',
    'applied_torque_Nm': 10., 'applied_axial_force_N': 0.,
    'intact_reference': None,
    'host_plane_distance_mm': 120., 'stiffness_band_halfwidth_mm': 1.,
    'equilibrium_tolerance_percent': 5., 'minimum_pairing_coverage': .9,
    'case_units': {}, 'body_refs': None, 'interfaces': None, 'holes': None,
    'notes': 'Times and loads inherit the dovetail plate torsion protocol and must pass native checks. '
             'intact_reference must include stiffness_Nm_per_rad and applicability_evidence.',
}


def finite(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def percentage_change(value, reference):
    """Signed change, using abs(reference); undefined at zero or missing reference."""
    value, reference = finite(value), finite(reference)
    return None if value is None or reference is None or reference == 0 else finite(100 * (value-reference)/abs(reference))


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def read_csv(path):
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def metrics():
    """Stable comprehensive-summary schema, including deliberately optional fields."""
    result = {
        'torsional_stiffness_Nm_per_rad': 'Torsional stiffness (Nm/rad)',
        'relative_stiffness_percent_intact': 'Relative stiffness (% of intact)',
        'relative_host_twist_rad': 'Relative host rotation increment (rad)',
        'highest_regional_mean_MPa': 'Highest screw-hole volume-weighted mean stress (MPa)',
        'midshaft_graft_increment_torque_Nm': 'Graft-midshaft torque: bone/graft (Nm)',
        'midshaft_implant_increment_torque_Nm': 'Graft-midshaft torque: implant (Nm)',
    }
    for hole in range(1, 9):
        result[f'hole_{hole}_volume_weighted_mean_MPa'] = f'Hole {hole}: volume-weighted mean stress (MPa)'
    for junction in ('proximal', 'distal'):
        for key, label in (
            ('tangential_max_mm', 'Maximum tangential micromotion (mm)'),
            ('tangential_p95_mm', '95th-percentile tangential micromotion (mm)'),
            ('normal_opening_max_mm', 'Maximum normal opening increment (mm)'),
            ('micromotion_coverage_percent', 'Accepted micromotion node coverage (%)'),
            ('active_area_mm2', 'Active contact area (mm²)'),
            ('nominal_area_mm2', 'Nominal interface area (mm²)'),
            ('active_area_fraction_percent', 'Active / nominal contact area (%)'),
            ('pressure_corner_peak_MPa', 'Peak recorded corner pressure (MPa)'),
            ('pressure_recorded_area_mean_MPa', 'Recorded-area mean pressure (MPa)'),
            ('pressure_nominal_area_mean_MPa', 'Nominal-area mean pressure (MPa)'),
            ('pressure_recorded_area_fraction_percent', 'Pressure-record coverage (%)'),
            ('open_area_fraction_percent', 'Open interface area fraction (%)'),
            ('sticking_area_fraction_percent', 'Sticking interface area fraction (%)'),
            ('sliding_area_fraction_percent', 'Sliding interface area fraction (%)'),
            ('contact_sliding_distance_max_mm', 'Maximum saved contact sliding distance (mm)'),
            ('normal_pressure_torque_final_Nm', 'Final normal-pressure torque on host (Nm)'),
            ('normal_pressure_torque_increment_Nm', 'Incremental normal-pressure torque on host (Nm)'),
            ('frictional_torque_increment_Nm', 'Incremental frictional contact torque (Nm)'),
        ):
            result[junction+'_'+key] = label
    return result


def empty_case(mu, case, reason):
    return {'mu': mu, 'case': case, 'status': 'UNAVAILABLE',
            'metrics': {key: None for key in metrics()},
            'availability': {key: reason for key in metrics()}, 'quality_flags': [reason],
            'highest_regional_hole_id': None, 'highest_regional_center_xyz_mm': None}


def set_metric(case, key, value, source, status='AVAILABLE'):
    value = finite(value)
    case['metrics'][key] = value
    case['availability'][key] = status if value is not None else 'UNAVAILABLE: '+source
    case.setdefault('metric_sources', {})[key] = source


def qualified_section_split(row, tolerance=5.):
    """Require established geometry, refinement, equilibrium AND independent RF gates."""
    if row.get('torque_fraction_status') != 'VALID_SECTION_SPLIT':
        return None
    if row.get('section_vs_support_status') != 'DERIVED_FROM_SAVED_RF':
        return None
    for key in ('torque_equilibrium_error_percent',
                'cut_geometry_refinement_torque_percent_of_applied',
                'section_vs_support_torque_error_percent'):
        value = finite(row.get(key))
        if value is None or value > tolerance:
            return None
    a, b, torque = (finite(row.get(key)) for key in
                    ('torque_bone_or_graft_Nm', 'torque_implant_Nm', 'applied_torque_z_Nm'))
    if None in (a, b, torque) or torque == 0:
        return None
    if a*torque < 0 or b*torque < 0 or 100*abs(a+b-torque)/abs(torque) > tolerance:
        return None
    return a, b


def fitted_rotation(reference_xyz, displaced_xyz):
    """Kabsch proper rotation; remove translation and reject collinear samples.

    Returns original-to-current rotation and RMS non-rigid residual in mm.
    Planar samples are sufficient; singular values must span at least a plane.
    """
    x, y = np.asarray(reference_xyz, float), np.asarray(displaced_xyz, float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError('At least three matched XYZ nodes required for stiffness')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite host-section coordinates')
    x, y = x-x.mean(axis=0), y-y.mean(axis=0)
    u, s, vt = np.linalg.svd(x.T@y)
    if s[1] <= max(s[0], 1.)*1e-12:
        raise ValueError('Collinear or degenerate host-section rotation samples')
    correction = np.diag([1., 1., np.linalg.det(vt.T@u.T)])
    rotation = vt.T@correction@u.T
    residual = float(np.sqrt(np.mean(np.sum((x@rotation.T-y)**2, axis=1))))
    return rotation, residual


def host_twist(proximal, distal):
    """Increment of relative fitted host orientation, projected on reference +Z.

    Each tuple is (original coordinates, preload coordinates, final coordinates).
    This is a specimen-level host-section stiffness, not a contact-slip metric.
    """
    from scipy.spatial.transform import Rotation
    p0, pr0 = fitted_rotation(proximal[0], proximal[1])
    p1, pr1 = fitted_rotation(proximal[0], proximal[2])
    d0, dr0 = fitted_rotation(distal[0], distal[1])
    d1, dr1 = fitted_rotation(distal[0], distal[2])
    relative0, relative1 = d0.T@p0, d1.T@p1
    vector = Rotation.from_matrix(relative1@relative0.T).as_rotvec()
    # Relative orientation is expressed in distal coordinates; project onto
    # global +Z represented in the distal preload frame.
    twist = float(vector @ (d0.T@np.array([0., 0., 1.])))
    return twist, {'proximal_preload_fit_rms_mm': pr0, 'proximal_final_fit_rms_mm': pr1,
                   'distal_preload_fit_rms_mm': dr0, 'distal_final_fit_rms_mm': dr1,
                   'relative_increment_rotation_vector_rad': vector.tolist()}


def protected_snapshot(project, study):
    """Hash existing source/text/numerical tables; stat multi-GB solver/VTU files.

    Excludes only this added study, bytecode and virtual environments. No legacy
    directories or inputs are created, archived or refreshed by this extension.
    """
    result = {}
    for folder, dirs, names in os.walk(project):
        base = Path(folder)
        dirs[:] = [d for d in dirs if d not in ('.git', '.venv', '__pycache__') and (base/d).resolve() != study.resolve()]
        for name in names:
            path = base/name
            stat = path.stat()
            item = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            if path.suffix.lower() in ('.py', '.json', '.csv', '.md'):
                item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            result[str(path.relative_to(project))] = item
    return result


def reset_generated(study):
    """Archive known generated targets inside this study; leave native files."""
    targets = [study/'results', study/'figures for supplementary materials', study/'run_state',
               study/'interface_micromotion', study/'load_sharing', study/'figure_style.json', study/'analysis_config.json']
    for _, case in CASES:
        targets += [study/case/name for name in ('output', 'plate_results.vtu', 'plate_results.metadata.json')]
    timestamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for path in targets:
        if not path.exists():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(study.resolve()):
            raise ValueError('Generated target escaped sensitivity study: '+str(path))
        destination = study/'run_history'/timestamp/path.relative_to(study)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    (study/'results').mkdir(exist_ok=True)
    (study/'figures for supplementary materials').mkdir(exist_ok=True)


def validate_settings(settings):
    for key in ('preload_time', 'final_time', 'applied_torque_Nm', 'applied_axial_force_N',
                'host_plane_distance_mm', 'stiffness_band_halfwidth_mm', 'equilibrium_tolerance_percent',
                'minimum_pairing_coverage'):
        if finite(settings.get(key)) is None:
            raise ValueError('Invalid setting: '+key)
    if settings['preload_time'] >= settings['final_time'] or settings['applied_torque_Nm'] == 0:
        raise ValueError('Ordered saved times and nonzero applied torsion required')
    if settings['reference_state'] != 'saved_preload':
        raise ValueError('Plate friction study requires a saved preload reference')
    if any(settings[k] <= 0 for k in ('host_plane_distance_mm', 'stiffness_band_halfwidth_mm', 'equilibrium_tolerance_percent')):
        raise ValueError('Geometry distances and tolerance must be positive')
    if not .9 <= settings['minimum_pairing_coverage'] <= 1:
        raise ValueError('Pairing coverage must be between 0.90 and 1.00')
    intact = settings.get('intact_reference')
    if intact is not None and (finite(intact.get('stiffness_Nm_per_rad')) is None or
                               intact['stiffness_Nm_per_rad'] <= 0 or not intact.get('applicability_evidence')):
        raise ValueError('Intact stiffness requires a positive value and matched-method/load applicability evidence')


def run(project, check_inputs=False):
    project = Path(project).resolve(); study = project/STUDY_NAME
    study.mkdir(exist_ok=True)
    for _, case in CASES:
        (study/case).mkdir(exist_ok=True)
    config = study/'sensitivity_config.json'
    if not config.exists():
        save_json(config, DEFAULTS)
    settings = {**DEFAULTS, **json.loads(config.read_text(encoding='utf-8-sig'))}
    # Exclusive live-process lock prevents simultaneous archiving/runs.
    lock = study/'.running.lock'
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('A sensitivity run lock exists. Check its PID and the active process before removing a stale lock: '+str(lock))
    with os.fdopen(descriptor, 'w') as stream:
        json.dump({'pid': os.getpid(), 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()}, stream)
    before = protected_snapshot(project, study)
    input_before = {}
    try:
        reset_generated(study)
        validate_settings(settings)
        inventory = []
        for mu, case in CASES:
            for name in INPUTS+OPTIONAL_INPUTS:
                path = study/case/name
                item = {'mu': mu, 'case': case, 'file': name, 'required':name in INPUTS,
                        'present_nonempty': path.is_file() and path.stat().st_size > 0}
                if item['present_nonempty']:
                    stat = path.stat(); item.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
                    input_before[str(path.relative_to(study))] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
                inventory.append(item)
        missing = [f"{r['case']}/{r['file']}" for r in inventory if r['required'] and not r['present_nonempty']]
        optional_missing = [f"{r['case']}/{r['file']}" for r in inventory if not r['required'] and not r['present_nonempty']]
        save_json(study/'results/input_inventory.json', inventory)
        save_json(study/'results/preservation_before.json', {'project': before, 'sensitivity_inputs': input_before})
        validation = {'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'missing_inputs': missing,
                      'optional_inputs_not_provided':optional_missing,
                      'solve_out_policy':'Optional diagnostics; absent log evidence is unavailable, not proof of convergence.',
                      'native_processing_completed': False, 'new_fe_solutions_required': False,
                      'settings': settings, 'errors': [], 'scientific_validation': 'Automated diagnostics; independent Mechanical validation remains required.'}
        code = 2 if missing else 0
        reason = 'MISSING_INPUTS' if missing else 'INPUT_CHECK_ONLY'
        cases = [empty_case(mu, case, reason) for mu, case in CASES]
        if not missing and not check_inputs:
            command = [sys.executable, '-u', '-m', 'study_support.friction_native', '--project-root', str(project)]
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            env['PYTHONPATH'] = str(project)+os.pathsep+env.get('PYTHONPATH', '')
            with (study/'results/native_processing.log').open('w', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=study, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding='utf-8', errors='replace')
                for line in process.stdout:
                    print(line, end='', flush=True); log.write(line); log.flush()
                code = process.wait()
            native = study/'results/native_results.json'
            if native.exists():
                cases = json.loads(native.read_text(encoding='utf-8'))
            validation['native_processing_completed'] = code == 0
            if code:
                validation['errors'].append('Native processing failed; inspect native_processing.log and native_validation.json')
        from .friction_reporting import write_reports
        write_reports(study, cases, settings)
        after = protected_snapshot(project, study)
        differences = [name for name in set(before)|set(after) if before.get(name) != after.get(name)]
        changed_inputs = []
        for name, expected in input_before.items():
            path = study/name
            if not path.exists() or {'size':path.stat().st_size, 'mtime_ns':path.stat().st_mtime_ns} != expected:
                changed_inputs.append(name)
        validation.update(existing_project_preserved=not differences, existing_project_differences=differences,
                          sensitivity_inputs_preserved=not changed_inputs, changed_inputs=changed_inputs)
        if differences or changed_inputs:
            code = 1; validation['errors'].append('Source/output preservation check failed')
        validation['status'] = ('MISSING_INPUTS' if missing else 'INPUT_CHECK_ONLY' if check_inputs else
                                'COMPLETED_REVIEW_QUALITY_FLAGS' if code == 0 else 'FAILED_OR_INCOMPLETE')
        validation['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        validation['returncode'] = code
        save_json(study/'results/validation_report.json', validation)
        lines = ['# Validation and quality control', '', 'Status: '+validation['status'], '',
                 f'Existing project preserved: {not differences}. Sensitivity native inputs preserved: {not changed_inputs}.', '',
                 'Missing required inputs: '+str(len(missing)), *['- '+name for name in missing], '',
                 'Optional solver logs not provided: '+str(len(optional_missing)), *['- '+name for name in optional_missing], '',
                 'Omitting solve.out does not change numerical calculations; full solver-output diagnostic evidence is unavailable.', '',
                 'See native_validation.json, metric_availability.csv and per-case solver reports for numerical limitations.',
                 'Missing values remain blank in CSV; they are not zero. Successful extraction is not independent Mechanical validation.']
        (study/'results/validation_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        print('Sensitivity status:', validation['status'])
        print('Results:', study/'results')
        return code
    except Exception as exc:
        save_json(study/'results/validation_report.json', {
            'status':'FAILED_OR_INCOMPLETE','native_processing_completed':False,
            'returncode':1,'errors':[f'{type(exc).__name__}: {exc}']})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main(project=None, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Fresh presence inventory and unavailable-results report; no RST read')
    args = parser.parse_args(argv)
    try:
        return run(project or Path(__file__).resolve().parents[1], args.check_inputs)
    except Exception:
        traceback.print_exc(); return 1
