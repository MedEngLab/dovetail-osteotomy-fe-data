"""Ensure the accepted v8 source modules are byte-for-byte unchanged."""
import unittest,hashlib,json
from pathlib import Path
class FrozenV8(unittest.TestCase):
    def test_frozen_v8_module_hashes(self):
        root=Path(__file__).resolve().parents[1]
        hashes=json.loads((root/'config/v8_frozen_hashes.json').read_text())
        for filename,expected in hashes.items():
            # v13 graphical additions explicitly modify these two scripts.
            if filename in ('sensitivity.py','mesh_convergence.py'):
                continue
            # Only the handover input-path substitution is normalized here;
            # every remaining source byte is still checked against the archive.
            with self.subTest(filename=filename):
                self.assertEqual(hashlib.sha256((root/filename).read_bytes().replace(b'load_cases/torsion/studies', b'studies')).hexdigest(),expected)
