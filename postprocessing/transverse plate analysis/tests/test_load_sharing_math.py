"""Independent synthetic checks, do not claim validation against a real RST."""
import unittest
import numpy as np
from loadshare_math import resultant,signed_fraction,balance_percent,contact_quad_tri6
from loadshare_section_kernel import integrate_tet_levels
from loadshare_native_vectors import integrate_native
from pathlib import Path
from tempfile import TemporaryDirectory
import csv

class TestLoadSharingMath(unittest.TestCase):
    def test_couple_moment_and_origin_change(self):
        x=np.array([[10.,0.,0.],[0.,10.,0.]])
        F=np.array([[0.,100.,0.],[0.,-100.,0.]])
        f,m=resultant(x,F,[0,0,0])
        self.assertAlmostEqual(m[2],1.0)
        self.assertAlmostEqual(np.linalg.norm(f),0.)
        self.assertAlmostEqual(resultant(x,F,[20,30,0])[1][2],1.)

    def test_compression_force_on_flat_contact(self):
        x=np.array([[0.,0,0],[2,0,0],[0,2,0],[1,0,0],[1,1,0],[0,1,0]])
        f,m,a,samples=contact_quad_tri6(x,np.array([5.,5.,5.]),[0,0,1],[0,0,0])
        np.testing.assert_allclose(f,[0,0,10.],atol=1e-10)
        self.assertAlmostEqual(a,2.0,places=10)
        self.assertAlmostEqual(m[2],0.,places=12)
        self.assertEqual(len(samples),7)

    def test_force_and_moment_section_from_constant_stress(self):
        x4=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        ed=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
        x=np.vstack([x4,[(x4[a]+x4[b])/2 for a,b in ed]])
        # Constant normal stress = 12 MPa on section z=0.25
        s=np.tile([0.,0.,12.,0.,0.,0.],(4,1))
        levels=integrate_tet_levels(x,s,[0,0,.25],[0,0,1],[0,0,0],max_depth=2)
        for r in levels:
            self.assertAlmostEqual(r['F'][2],12*.5*(.75**2),places=7)
            self.assertAlmostEqual(r['area'],.5*(.75**2),places=7)

    def test_fraction_requires_nonzero_denominator(self):
        self.assertIsNone(signed_fraction(4,0))
        self.assertEqual(signed_fraction(-100,-200),50.)
        self.assertAlmostEqual(balance_percent(197,200),1.5)

    def test_optional_force_csv_rejects_overlapping_sample_types(self):
        with TemporaryDirectory() as t:
            p=Path(t)/'forces.csv'
            row=dict(time='3',junction='proximal',sample_id='a',contribution_type='element_centroid_summary',
                     x_mm='10',y_mm='0',z_mm='0',normal_fx_N='0',normal_fy_N='10',normal_fz_N='0',
                     tangential_fx_N='0',tangential_fy_N='0',tangential_fz_N='0')
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerow(row)
            out,status=integrate_native(p,'proximal',3.,[0,0,0],[0,0,1])
            self.assertIsNone(out);self.assertEqual(status,'NOT_INDEPENDENT_FORCE_CONTRIBUTIONS')
            row['contribution_type']='independent_integration_point_force'
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerow(row)
            out,status=integrate_native(p,'proximal',3.,[0,0,0],[0,0,1])
            self.assertEqual(status,'OK');self.assertAlmostEqual(out['normal_torque_axis_Nm'],.1)

if __name__=='__main__':unittest.main()
