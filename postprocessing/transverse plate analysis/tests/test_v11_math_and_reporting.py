"""Solver-independent v11 tests. These are not tests against actual A-D RSTs."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from geometry_approval_v11 import section_plan,screw_free
from report_v11 import flattened,sumgroup

class V11Tests(unittest.TestCase):
    def test_symmetric_sections_use_true_graft_midspan_and_correct_names(self):
        bodies={1:{'nodes_xyz_mm':np.array([[0,0,115],[0,0,180]])},
                2:{'nodes_xyz_mm':np.array([[0,0,-160],[0,0,-115]])},
                3:{'nodes_xyz_mm':np.array([[0,0,-100],[0,0,100]])}}
        surfaces={'proximal':{'host':{'coords_mm':np.array([[0,0,105],[0,0,109]])}},
                  'distal':{'host':{'coords_mm':np.array([[0,0,-105],[0,0,-109]])}}}
        cuts,flags,meta=section_plan(surfaces,bodies,np.empty((0,2)),distance_mm=130)
        self.assertEqual(flags,[])
        self.assertEqual([c['name'] for c in cuts],['proximal_host','graft_midshaft','distal_host'])
        self.assertEqual([c['z_mm'] for c in cuts],[130,0,-130])
        self.assertEqual(meta['symmetric_distance_mm'],130)
    def test_in_screw_region_is_flagged_not_shifted(self):
        bodies={1:{'nodes_xyz_mm':np.array([[0,0,115],[0,0,180]])},
                2:{'nodes_xyz_mm':np.array([[0,0,-160],[0,0,-115]])},
                3:{'nodes_xyz_mm':np.array([[0,0,-100],[0,0,100]])}}
        surfaces={'proximal':{'host':{'coords_mm':np.array([[0,0,108]])}},
                  'distal':{'host':{'coords_mm':np.array([[0,0,-108]])}}}
        cuts,flags,_=section_plan(surfaces,bodies,np.array([[125,130]]),distance_mm=128)
        self.assertIn('HOST_PLANES_NOT_BOTH_IN_SCREW_FREE_HOST_REGIONS',flags)
        self.assertEqual(cuts[0]['z_mm'],128)
    def test_flatten_nested_vectors(self):
        d=flattened({'moment':'[3.0,-2,1]','validation':'{"err": 0.02}','stress':'12'})
        self.assertEqual(d['moment_x'],3.)
        self.assertEqual(d['moment_y'],-2)
        self.assertEqual(d['validation_err'],.02)
    def test_signed_group_totals_can_exceed_applied(self):
        sample=[{'section':'graft_midshaft','group':'bone_or_graft','increment_torque_z_Nm':12.0},
                {'section':'graft_midshaft','group':'implant','increment_torque_z_Nm':-2.0}]
        self.assertEqual(sumgroup(sample,'graft_midshaft','increment_torque_z_Nm'),[12,-2])
        self.assertFalse(screw_free(10,np.array([[9,11]]),1))

if __name__=='__main__':unittest.main()
