"""Test that the v7 decoder handles corrupted official output safely.

These tests use constructed bytes and a fake result object; they do not validate
any specific physical ANSYS model or replace comparison with Mechanical.
"""
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from interface_nsl import UNDEFINED, load_translations


def ints(*x):
    return struct.pack('<' + 'i'*len(x), *x)


def doubles(*x):
    return struct.pack('<' + 'd'*len(x), *x)


class FakeResult:
    def __init__(self, path, official):
        self.filename = str(path)
        self.mesh = SimpleNamespace(node_angles=np.zeros((3, 3)))
        self._resultheader = {'rpointers': [0]}
        self._neqv = np.array([10, 20, 30])
        self.official = official

    def _result_solution_header(self, index):
        return {'nnod': 3, 'numdof': 3, 'nfldof': 0, 'ptrNSL': 0}

    def result_dof(self, index):
        return ['UX', 'UY', 'UZ']

    def nodal_solution(self, index):
        return np.array([10, 20, 30]), self.official


def make_grouped_file(path):
    # Two grouped streams: widths 2 + 1, 3 nodes, 3 DOF per node.
    payload = (ints(9, 2, 2, 1) + ints(1, 0, 6) + doubles(1, 2, 3, 4, 5, 6)
               + ints(1, 0, 3) + doubles(7, 8, UNDEFINED))
    flag_header = ints(len(payload)//4) + bytes([0, 0, 0, 0x18])
    path.write_bytes(flag_header + payload)


class TestNSLRecovery(unittest.TestCase):
    def test_grouped_decoder_recovers_required_nodes_while_ignoring_unrelated_nan(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fake.rst'
            make_grouped_file(path)
            fake = FakeResult(path, official=np.full((3,3), 1e308))
            nodes, u, source = load_translations(fake, 0, 1000., required_nodes=[10, 20])
            np.testing.assert_array_equal(nodes, [10, 20])
            np.testing.assert_allclose(u, [[1000,2000,7000],[3000,4000,8000]])
            self.assertIn('grouped-window', source)

    def test_undefined_required_node_fails_instead_of_becoming_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fake.rst'
            make_grouped_file(path)
            fake = FakeResult(path, official=np.zeros((3,3)))
            with self.assertRaisesRegex(ValueError, 'required node'):
                load_translations(fake, 0, 1., required_nodes=[10,20,30])

    def test_missing_required_node_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fake.rst'
            make_grouped_file(path)
            fake = FakeResult(path, official=np.zeros((3,3)))
            with self.assertRaisesRegex(ValueError, 'missing required interface'):
                load_translations(fake, 0, 1., required_nodes=[99])


if __name__ == '__main__':
    unittest.main()
