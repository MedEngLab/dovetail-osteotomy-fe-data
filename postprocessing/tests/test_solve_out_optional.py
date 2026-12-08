"""Optional solver-log regressions; fixtures never claim to be solved FE models."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from study_support import friction_sensitivity as friction
from study_support.configure_engine import optional_solver_log_source

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('transverse plate analysis', 'dovetail plate analysis',
          'transverse nail analysis', 'dovetail nail analysis')
VALIDATORS = [ROOT / MODELS[0] / 'solver_validation_v10.py'] + [
    ROOT / model / 'engine/solver_validation_v10.py' for model in MODELS]


def load_module(path):
    import ast
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    names = [item.name for node in tree.body
             if isinstance(node, ast.ImportFrom) and node.module == 'model_runtime'
             for item in node.names]
    runtime = {name: None for name in names}
    runtime.update(CASES=('A',), SETTINGS={'reference_state': 'saved_preload'},
                   refinement_text=lambda text: text)
    spec = importlib.util.spec_from_file_location('_optional_log_' + str(id(path)), path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'model_runtime': SimpleNamespace(**runtime)}), \
            patch.object(sys, 'path', [str(ROOT / 'study_support'), *sys.path]):
        spec.loader.exec_module(module)
    return module


def validation_fixture(module, root):
    folder = root / 'A'
    folder.mkdir()
    for name, text in {
        'file.rst': 'Synthetic placeholder; no binary reads in these checks.',
        'ds.dat': '/UNITS,MPA\nMONITOR,3,114,FZ\nF,114,FZ,-2000\n',
        'file.cnd': 'Synthetic placeholder; resultants are in the saved CSV fixtures.',
        'file0.err': 'No error messages\n',
        'file.mntr': '1 1 1 2 2 1 2 0 0 -10 0\n2 1 1 2 4 1 3 0 0 -2010 0\n',
        'solve.out': 'THE SOLUTION IS DONE\n',
    }.items():
        (folder / name).write_text(text, encoding='utf-8')
    output = folder / 'output/load_sharing'
    module.write_csv(output / 'support_reaction_validation.csv', [
        {'model': 'A', 'increment': json.dumps({'force_z_N': 2000., 'torque_z_Nm': -10.})}])
    module.write_csv(output / 'section_equilibrium.csv', [
        {'section': 'graft_midshaft', 'increment_axial_force_N': -2000.,
         'increment_torque_z_Nm': 10., 'status': 'EXTRACTED_BUT_UNVERIFIED',
         'section_vs_support_axial_error_percent': 0.,
         'section_vs_support_torque_error_percent': 0.}])
    for junction in ('proximal', 'distal'):
        module.write_csv(output / (junction + '_pressure_state_details.csv'), [
            {'time': 3., 'normal_force_xyz_N': '[0,0,-1000]',
             'cnd_normal_force_N': '[0,0,-1000]', 'cnd_tangential_force_N': '[0,0,0]',
             'cnd_contact_area_mm2': 50., 'contact_side_real_id': 14}])
    module.KINDS = ('A',)
    return folder


class OptionalSolverLog(unittest.TestCase):
    def test_missing_or_empty_logs_are_unavailable_not_zero_error(self):
        for path in VALIDATORS:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                module = load_module(path)
                log = Path(td) / 'solve.out'
                for empty in (False, True):
                    if empty:
                        log.touch()
                    evidence = module.read_optional_solver_output(log)
                    self.assertEqual(evidence['status'], 'NOT_PROVIDED_OPTIONAL')
                    self.assertFalse(evidence['required'])
                    for key in ('warning_count', 'error_count', 'completion_marker_found', 'failure_marker_found'):
                        self.assertIsNone(evidence[key])

    def test_omission_preserves_equilibrium_contact_and_other_flags_in_every_engine(self):
        for path in VALIDATORS:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                module = load_module(path)
                root = Path(td)
                folder = validation_fixture(module, root)
                with patch.object(module, 'plot_validation_summary'), contextlib.redirect_stdout(io.StringIO()):
                    supplied = module.run(root, applied_axial_force_N=-2000.)
                    (folder / 'solve.out').unlink()
                    omitted = module.run(root, applied_axial_force_N=-2000.)
                self.assertEqual(supplied['equilibrium'], omitted['equilibrium'])
                self.assertEqual(supplied['contact'], omitted['contact'])
                self.assertEqual(supplied['quality'][0]['flag_details'], omitted['quality'][0]['flag_details'])
                self.assertNotIn('MISSING_SOLVE_OUT', omitted['quality'][0]['flag_details'])
                report = json.loads((folder / 'output/load_sharing/validation_v10/solver_validation_v10.json').read_text())
                self.assertEqual(report['solver_output']['status'], 'NOT_PROVIDED_OPTIONAL')
                self.assertIsNone(report['solver_output']['error_count'])
                self.assertFalse(report['input_file_inventory']['solve.out']['required'])

    def test_supplied_log_warnings_and_errors_and_retained_error_log_still_flag(self):
        for path in VALIDATORS:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                module = load_module(path)
                root = Path(td)
                folder = validation_fixture(module, root)
                with patch.object(module, 'plot_validation_summary'), contextlib.redirect_stdout(io.StringIO()):
                    (folder / 'solve.out').write_text('*** WARNING ***\nTHE SOLUTION IS DONE\n')
                    result = module.run(root)
                    self.assertIn('SOLVER_WARNINGS_REQUIRE_CONTEXT_REVIEW', result['quality'][0]['flag_details'])
                    (folder / 'solve.out').write_text('*** ERROR ***\nFATAL ERROR\n')
                    result = module.run(root)
                    self.assertIn('SOLVER_LOG_HAS_ERROR_OR_FAILURE_MARKER_REVIEW_CONTEXT', result['quality'][0]['flag_details'])
                    with self.assertRaises(RuntimeError):
                        module.run(root, strict=True)
                    (folder / 'solve.out').unlink()
                    (folder / 'file0.err').write_text('*** ERROR ***\nFATAL ERROR\n')
                    result = module.run(root)
                    self.assertIn('SOLVER_LOG_HAS_ERROR_OR_FAILURE_MARKER_REVIEW_CONTEXT', result['quality'][0]['flag_details'])
                    with self.assertRaises(RuntimeError):
                        module.run(root, strict=True)

    def test_numerical_disagreement_and_missing_contact_file_remain_review_flags(self):
        for path in VALIDATORS:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                module = load_module(path)
                root = Path(td)
                folder = validation_fixture(module, root)
                (folder / 'solve.out').unlink()
                (folder / 'file.cnd').unlink()
                with patch.object(module, 'plot_validation_summary'), contextlib.redirect_stdout(io.StringIO()):
                    result = module.run(root, applied_axial_force_N=-1000.)
                    with self.assertRaises(RuntimeError):
                        module.run(root, applied_axial_force_N=-1000., strict=True)
                self.assertIn('GLOBAL_EQUILIBRIUM_DISAGREEMENT', result['quality'][0]['flag_details'])
                self.assertIn('MISSING_CND', result['quality'][0]['flag_details'])

    def test_engine_rebuild_adapts_frozen_reference_and_is_idempotent(self):
        source = (ROOT / 'v13_reference/solver_validation_v10.py').read_text(encoding='utf-8-sig')
        adapted = optional_solver_log_source(source)
        self.assertIn('def read_optional_solver_output(', adapted)
        self.assertNotIn("flags.append('MISSING_SOLVE_OUT')", adapted)
        self.assertEqual(adapted, optional_solver_log_source(adapted))

    def test_every_reconstruction_preflight_accepts_omitted_log(self):
        setups = [ROOT / 'study_support/study_setup.py'] + [
            ROOT / model / 'framework/study_setup.py' for model in MODELS]
        for path in setups:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                module = load_module(path)
                root = Path(td)
                folder = root / 'studies/A'
                folder.mkdir(parents=True)
                for name in ('file.rst', 'ds.dat', 'file.cnd', 'file.mntr', 'file0.err'):
                    (folder / name).write_text('synthetic input')
                profile = {'name': 'Synthetic', 'mesh_sizes_mm': {'A': 1.5},
                           'load_cases': {'torsion': {'studies': 'studies'}}}
                report = module.input_check(root, profile, 'torsion')
                self.assertEqual(report['missing_required'], [])
                self.assertEqual(report['missing_diagnostics'], [])
                self.assertEqual(report['missing_optional_diagnostics'], [str(folder / 'solve.out')])

    def test_friction_preflight_accepts_five_required_files_without_solver_output(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            for _, case in friction.CASES:
                folder = project / friction.STUDY_NAME / case
                folder.mkdir(parents=True)
                for name in ('ds.dat', 'file.cnd', 'file.mntr', 'file.rst', 'file0.err'):
                    (folder / name).write_text('synthetic input')
            with patch('study_support.friction_reporting.comparison_figures', return_value=[]), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = friction.run(project, check_inputs=True)
            self.assertEqual(code, 0)
            study = project / friction.STUDY_NAME
            report = json.loads((study / 'results/validation_report.json').read_text())
            self.assertEqual(report['missing_inputs'], [])
            self.assertEqual(len(report['optional_inputs_not_provided']), 3)
            self.assertEqual(report['status'], 'INPUT_CHECK_ONLY')
            self.assertFalse(report['native_processing_completed'])
            inventory = json.loads((study / 'results/input_inventory.json').read_text())
            self.assertEqual(sum(r['required'] for r in inventory), 15)
            self.assertTrue(all(not r['required'] for r in inventory if r['file'] == 'solve.out'))


if __name__ == '__main__':
    unittest.main()
