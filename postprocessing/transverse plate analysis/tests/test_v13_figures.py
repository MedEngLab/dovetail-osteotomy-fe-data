"""Synthetic-only regression tests for V13's contact and presentation behavior."""
import sys
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from loadshare_contact import cnd_confirms_inactive, cnd_force_comparison
# Load only the pure matplotlib plotting functions from loadshare_run; importing
# the full module would require ANSYS Reader and PyVista, unavailable in this
# isolated test environment. The delivered project imports the full modules.
ns={'np':np,'plt':plt,'Path':Path}
source=(Path(__file__).resolve().parents[1]/'loadshare_run.py').read_text(encoding='utf8')
tree=ast.parse(source)
names={'plot_contact_maps','plot_contact_contributions','plot_contact_area'}
selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
exec(compile(ast.Module(body=selected,type_ignores=[]), '<loadshare_run plots>', 'exec'),ns)
plot_contact_maps=ns['plot_contact_maps']
plot_contact_contributions=ns['plot_contact_contributions']
plot_contact_area=ns['plot_contact_area']
from report_v11 import pair_bar_chart

class V13Tests(unittest.TestCase):
    def test_inactive_requires_both_matching_cnd_zeros(self):
        self.assertFalse(cnd_confirms_inactive(None))
        self.assertFalse(cnd_confirms_inactive({'normal_force_N':[0,0,0], 'area_mm2':0.0}))
        self.assertFalse(cnd_confirms_inactive({'normal_force_N':[0,0,0], 'tangential_force_N':[1,0,0], 'area_mm2':0.0}))
        self.assertFalse(cnd_confirms_inactive({}))
        self.assertTrue(cnd_confirms_inactive({'normal_force_N':[0,0,0],'tangential_force_N':[0,0,0],'area_mm2':0.0}))
        self.assertFalse(cnd_confirms_inactive({'normal_force_N':[0,0,1.0],'tangential_force_N':[0,0,0],'area_mm2':0.0}))
        self.assertFalse(cnd_confirms_inactive({'normal_force_N':[0,0,0],'tangential_force_N':[0,0,0],'area_mm2':2.0}))
        self.assertFalse(cnd_confirms_inactive({'normal_force_N':[0,0,float('nan')],'tangential_force_N':[0,0,0],'area_mm2':0.0}))
    def test_contact_sign_check_preserves_input(self):
        f=np.array([12.,-2.,5.]);g=-f
        residual,relation=cnd_force_comparison(f,g)
        self.assertEqual(residual,0.0)
        self.assertEqual(relation,'OPPOSITE_SIGN')
        np.testing.assert_array_equal(f,[12,-2,5])
    def test_contact_plotting_and_midshaft_bar(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            tri=[(np.array([float(i%5),float(i//5),0.0]),1.0 if i%3 else 0.0,0.5,i) for i in range(20)]
            plot_contact_maps('A',{name:{'samples':tri,'state':{'time':3.0}}
                                   for name in ('proximal','distal')},root)
            rows=[{'junction':'proximal','normal_torque_increment_Nm':.12,
                   'friction_torque_increment_Nm':None,
                   'nominal_geometric_interface_area_mm2':100.,'cnd_active_contact_area_final_mm2':0.0},
                  {'junction':'distal','normal_torque_increment_Nm':-.28,
                   'friction_torque_increment_Nm':None,
                   'nominal_geometric_interface_area_mm2':110.,'cnd_active_contact_area_final_mm2':12.5}]
            plot_contact_contributions('A',rows,root)
            plot_contact_area('A',rows,root)
            pair_bar_chart(['graft_midshaft'],[70],[30],10,'N·m','Recovered-section shares',
                           root/'torque_graft_midshaft_within_section_percent.png',within_section=True)
            for file in ['proximal_interface_contact_pressure_map.png',
                         'proximal_pressure_positive_contact_map.png',
                         'normal_and_friction_torque_by_interface.png','contact_area_by_interface.png',
                         'torque_graft_midshaft_within_section_percent.png']:
                self.assertTrue((root/file).stat().st_size>5_000, file)

if __name__ == '__main__':unittest.main()
