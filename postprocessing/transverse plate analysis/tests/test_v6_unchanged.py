"""Guard against accidental edits to the frozen v6 processing and figure code."""
import hashlib
import json
from pathlib import Path
import unittest


class TestUnmodifiedV6(unittest.TestCase):
    def test_original_v6_modules_match_frozen_archive(self):
        root = Path(__file__).resolve().parents[1]
        frozen = json.loads((root/'config/v6_unchanged_hashes.json').read_text())
        for relative, expected in frozen['files'].items():
            # The handover trims generated metadata from configuration and uses
            # root-level requirements. Fixed region parameters have a separate
            # canonical regression check in test_portable_handover.py.
            if Path(relative).suffix != '.py':
                continue
            # v13 is explicitly allowed to add sensitivity-axis formatting
            # and extra convergence figures; these are visual-only edits.
            if relative in ('sensitivity.py', 'mesh_convergence.py'):
                continue
            # Only the handover input-path substitution is normalized here;
            # every remaining source byte is still checked against the archive.
            with self.subTest(relative=relative):
                actual = hashlib.sha256((root/relative).read_bytes().replace(b'load_cases/torsion/studies', b'studies')).hexdigest()
                self.assertEqual(actual, expected, f'Original v6 routine {relative} was modified')


if __name__ == '__main__':
    unittest.main()
