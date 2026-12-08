"""Independent synthetic micromotion tests; never read real RST files."""
import struct
import unittest
import numpy as np

from interface_pairing import tri6_shape, canonical_tri6, invert_tri6, OpposingSurface, paired_increment
from interface_nsl import decode_group_windowed, UNDEFINED


def triangle():
    corners = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]])
    return np.vstack([corners, [(corners[a]+corners[b])/2 for a,b in ((0,1),(1,2),(2,0))]])


class TestInterfaceMotion(unittest.TestCase):
    def test_tri6_partition_shape_and_derivative(self):
        for j, rs in enumerate(((0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5))):
            shape, _ = tri6_shape(rs)
            np.testing.assert_allclose(shape, np.eye(6)[j], atol=1e-13)
        N, D = tri6_shape((.2, .3))
        self.assertAlmostEqual(N.sum(), 1)
        np.testing.assert_allclose(D.sum(axis=0), [0, 0], atol=1e-13)

    def test_canonical_face(self):
        np.testing.assert_array_equal(canonical_tri6([1,2,3,3,4,5,3,6]), np.arange(1,7))
        with self.assertRaises(ValueError):
            canonical_tri6([1,2,3,4,5,6,7,8])

    def test_shape_inverse(self):
        face = triangle()
        uv = np.array([.2, .3])
        N, _ = tri6_shape(uv)
        decoded = invert_tri6(face[:, :2], N @ face[:, :2])
        self.assertIsNotNone(decoded)
        np.testing.assert_allclose(decoded[0], N, atol=1e-12)
        self.assertIsNone(invert_tri6(face[:, :2], [3, 3]))

    def test_pairing_interpolation_and_projection_coverage(self):
        face = triangle()
        surface = OpposingSurface(face[None,:,:], np.array([301]), [0,0,0], np.eye(3)[:,:2])
        queries = np.array([[.2,.4,.01], [.9,.4, -.02], [4,4,0]])
        selected, weights, err = surface.pair(queries)
        np.testing.assert_array_equal(selected, [0,0,-1])
        np.testing.assert_allclose((weights[:2,None]@face[None,:,:]).reshape(2,3)[:,:2], queries[:2,:2], atol=1e-10)

    def test_signed_opening_shear_and_preload_subtraction(self):
        x = np.array([[1.,0,0],[0,1,0]])
        y = x + [0,0,.1]
        ua0 = np.ones_like(x)*.02
        ub0 = ua0 + [0,0,.01]
        ua1 = ua0 + [.2,.05,.02]
        ub1 = ub0 + [.5,.05,.12]
        motion = paired_increment(x,y,ua0,ub0,ua1,ub1,np.array([0,0,1.]))
        np.testing.assert_allclose(motion['normal_increment_mm'],[.1,.1])
        np.testing.assert_allclose(motion['tangential_increment_mm'],[.3,.3])
        np.testing.assert_allclose(motion['reference_gap_mm'], [.1,.1])

    def test_common_finite_rigid_body_translation_gives_zero(self):
        xyz = triangle()[:3]
        normal = [0,0,1]
        pre = np.ones_like(xyz)*.2
        end = np.ones_like(xyz)*.5
        motion = paired_increment(xyz,xyz,pre,pre,end,end,normal)
        np.testing.assert_allclose(motion['normal_increment_mm'],0,atol=1e-13)
        np.testing.assert_allclose(motion['tangential_increment_mm'],0,atol=1e-13)

    def test_group_window_decoder_fixture(self):
        def ints(*x):return struct.pack('<'+'i'*len(x),*x)
        def doubles(*x):return struct.pack('<'+'d'*len(x),*x)
        payload = (ints(9,2,2,1)+ints(2,0,3)+doubles(1.25,-2,3)+ints(5)+doubles(7)
                   +ints(1,0,-3)+doubles(UNDEFINED))
        d = decode_group_windowed(payload,expected_nodes=3,expected_dofs=3)
        np.testing.assert_allclose(d[:,:2],[[1.25,-2],[3,0],[0,7]])
        self.assertTrue(np.isnan(d[:,2]).all())
        with self.assertRaises(ValueError):
            decode_group_windowed(payload+ints(123),expected_nodes=3,expected_dofs=3)


if __name__ == '__main__':
    unittest.main()
