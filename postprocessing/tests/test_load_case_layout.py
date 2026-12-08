"""Load-case routing regressions; no native results are opened."""
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest
from study_support.study_profile import profile_for_load
from study_support.study_setup import input_check
from study_support.configure_engine import relocate_study_defaults
from study_support.manuscript import load_model
from study_support.midshaft_section_figure import load_model as section_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('transverse_plate', 'dovetail_plate', 'transverse_nail', 'dovetail_nail')


class LoadCaseLayout(unittest.TestCase):
    def test_all_input_stages_live_inside_their_load_case(self):
        for key in MODELS:
            model = ROOT / (key.replace('_', ' ') + ' analysis')
            profile = json.loads((model / 'analysis_config.json').read_text(encoding='utf-8'))
            self.assertFalse((model / 'studies').exists())
            for load in ('torsion', 'compression'):
                with self.subTest(model=key, load=load):
                    active = profile_for_load(profile, load)
                    relative = Path(profile['load_cases'][load]['studies'])
                    self.assertEqual(relative.parts, ('load_cases', load, 'studies'))
                    stages = {p.name for p in (model / relative).iterdir() if p.is_dir()}
                    self.assertEqual(stages, set(active['mesh_sizes_mm']))

    def test_old_location_cannot_satisfy_input_checks_and_loads_stay_independent(self):
        for key in MODELS:
            model = ROOT / (key.replace('_', ' ') + ' analysis')
            profile = json.loads((model / 'analysis_config.json').read_text(encoding='utf-8'))
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                for case in profile['mesh_sizes_mm']:
                    old = root / 'studies' / case
                    old.mkdir(parents=True)
                    for name in ('file.rst', 'ds.dat'):
                        (old / name).write_bytes(b'old-location sentinel')
                for load in ('torsion', 'compression'):
                    self.assertTrue(input_check(root, profile, load)['missing_required'])
                for load in ('torsion', 'compression'):
                    active = profile_for_load(profile, load)
                    for case in active['mesh_sizes_mm']:
                        folder = root / profile['load_cases'][load]['studies'] / case
                        folder.mkdir(parents=True)
                        for name in ('file.rst', 'ds.dat'):
                            (folder / name).write_bytes(load.encode())
                    self.assertFalse(input_check(root, profile, load)['missing_required'])
                    if load == 'torsion':
                        self.assertTrue(input_check(root, profile, 'compression')['missing_required'])
                self.assertEqual((root / 'studies/A/file.rst').read_bytes(), b'old-location sentinel')

    def test_manuscript_uses_each_load_cases_finest_mesh(self):
        for key in MODELS:
            for load in ('torsion', 'compression'):
                item = load_model(ROOT, key, load)
                self.assertEqual(item['folder'].parts[-4:-1], ('load_cases', load, 'studies'))
                self.assertEqual(item['case'], list(item['profile']['mesh_sizes_mm'])[-1])

    def test_midshaft_illustration_looks_for_the_relocated_torsion_fields(self):
        for key in MODELS:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                name = key.replace('_', ' ') + ' analysis'
                model = root / name
                model.mkdir()
                (model / 'analysis_config.json').write_bytes((ROOT / name / 'analysis_config.json').read_bytes())
                with self.assertRaises(FileNotFoundError) as error:
                    section_model(root, key)
                expected = model / 'load_cases/torsion/studies/A/output/figure_display_data/surface_fields.json'
                self.assertEqual(Path(error.exception.filename), expected)

    def test_engine_rebuild_relocates_defaults_without_changing_dictionary_keys(self):
        source = "def run(studies='studies'):\n    return {'studies': studies, 'value': 2 * 3}\np.add_argument('--studies', default='studies')\np.add_argument('--study', default='studies/A')\n"
        result = relocate_study_defaults(source)
        self.assertIn("studies='load_cases/torsion/studies'", result)
        self.assertIn("default='load_cases/torsion/studies/A'", result)
        self.assertIn("{'studies': studies, 'value': 2 * 3}", result)
        self.assertEqual(relocate_study_defaults(result), result)


if __name__ == '__main__':
    unittest.main()
