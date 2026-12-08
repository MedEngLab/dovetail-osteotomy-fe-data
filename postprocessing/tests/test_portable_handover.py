"""Portable source extraction and CLI checks without manuscript or ANSYS data."""
from pathlib import Path
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile
from PIL import Image
from study_support.powerpoint_sources import prepare_sources

ROOT = Path(__file__).resolve().parents[1]


def presentation(path):
    image = io.BytesIO()
    Image.new('RGBA', (8, 12), (80, 120, 160, 255)).save(image, format='PNG')
    slide = '''<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
      xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
      xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
      <p:cSld><p:spTree><p:pic><p:nvPicPr><p:cNvPr id="2" name="Implant"/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="rId1"/></p:blipFill><p:spPr><a:xfrm>
      <a:off x="0" y="0"/><a:ext cx="914400" cy="1828800"/></a:xfrm></p:spPr>
      </p:pic><p:sp><p:nvSpPr><p:cNvPr id="3" name="Label"/></p:nvSpPr>
      <p:txBody><a:p><a:r><a:t>Example</a:t></a:r></a:p></p:txBody></p:sp>
      </p:spTree></p:cSld></p:sld>'''
    relationships = '''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1" Type="image" Target="../media/image1.png"/></Relationships>'''
    with ZipFile(path, 'w') as archive:
        archive.writestr('ppt/slides/slide2.xml', slide)
        archive.writestr('ppt/slides/_rels/slide2.xml.rels', relationships)
        archive.writestr('ppt/media/image1.png', image.getvalue())


class PortableHandover(unittest.TestCase):
    def test_fixed_region_parameters_match_the_study_reference(self):
        import hashlib
        canonical = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        reference = json.loads((ROOT / 'transverse plate analysis/config/reference_screw_regions.json').read_text(encoding='utf-8'))
        reference.pop('notes', None)
        self.assertEqual(canonical(reference), '3b490e0785e146da446e2c130d454a95156c64d967aa41e434a697361971affb')
        for name in ('transverse plate analysis/config/holes_fitted.json',
                     'dovetail plate analysis/config/shared_plate_holes_v13.json'):
            seed = json.loads((ROOT / name).read_text(encoding='utf-8'))
            parameters = {key: seed[key] for key in ('default_diameter_mm', 'default_height_mm', 'default_axis', 'holes')}
            self.assertEqual(canonical(parameters), 'cc75992472b82f72e7b80f8c7f0cc4e359c89cd3393fde7f19c8d7efaa547e30')

    def test_extracts_supplied_embedded_sources_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'supplied.pptx'
            presentation(source)
            original = source.read_bytes()
            inventory = prepare_sources(source, root / 'figure_sources/source_review', root)
            image = inventory['slides']['2']['shapes'][0]
            self.assertEqual(image['media'], 'ppt/media/image1.png')
            self.assertEqual(image['size_px'], [8, 12])
            self.assertEqual(inventory['slides']['2']['texts'], ['Example'])
            self.assertTrue((root / image['extracted']).is_file())
            self.assertEqual(source.read_bytes(), original)
            saved = json.loads((root / 'figure_sources/source_review/inventory.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, inventory)

    def test_extract_rejects_output_outside_project(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            root = parent / 'project'
            root.mkdir()
            source = root / 'supplied.pptx'
            presentation(source)
            with self.assertRaises(ValueError):
                prepare_sources(source, parent / 'outside', root)
            self.assertFalse((parent / 'outside').exists())

    def test_optional_figure_help_needs_no_private_sources(self):
        result = subprocess.run([sys.executable, '-B', '-m',
                                 'study_support.powerpoint_manuscript_figures', '--help'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--powerpoint', result.stdout)

    def test_original_solver_file_does_not_need_to_be_bundled(self):
        from study_support.friction_sensitivity import INPUTS, OPTIONAL_INPUTS
        self.assertNotIn('solve.out', INPUTS)
        self.assertIn('solve.out', OPTIONAL_INPUTS)


if __name__ == '__main__':
    unittest.main()
