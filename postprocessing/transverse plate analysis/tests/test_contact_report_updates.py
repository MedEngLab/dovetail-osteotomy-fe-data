"""Check final-state selection, missing-data presentation and inactive geometry."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from loadshare_contact import compute_contact
from loadshare_run import plot_contact_maps, plot_contact_area, plot_contact_contributions
from refresh_contact_figures import verify_saved_states


class ContactReportUpdates(unittest.TestCase):
    def setUp(self):
        self.nodes=np.array([[0,0,0],[2,0,0],[0,2,0],[1,0,0],[1,1,0],[0,1,0]],float)
        self.mesh=SimpleNamespace(nnum=np.arange(1,7),nodes=self.nodes,
                                  etype=np.array([174]),elem_real_constant=np.array([14]))
        self.rst=SimpleNamespace(time_values=[2.,3.],_element_solution_header=lambda k:None)
        self.side={'tri_nodes':np.array([[1,2,3,4,5,6]]),'real_id':14}
        self.disp={k:(np.arange(1,7),np.zeros((6,3))) for k in (0,1)}

    def compute(self,cnd):
        return compute_contact(self.rst,self.mesh,None,'synthetic','proximal',self.side,
                               0,1,1.,1.,self.disp,[0,0,0],[0,0,1],cnd)

    def test_missing_ect_draws_geometry_only_with_matching_inactive_evidence(self):
        zero={'normal_force_N':[0,0,0],'tangential_force_N':[0,0,0],'area_mm2':0.}
        with patch('loadshare_contact.read_ect',return_value=None):
            for cnd in ({},{(2.,23):zero,(3.,23):zero},{(2.,14):zero}):
                with self.subTest(cnd=cnd), self.assertRaises(ValueError):
                    self.compute(cnd)
            states,maps=self.compute({(2.,14):zero,(3.,14):zero})
        for state,samples in zip(states,maps):
            self.assertEqual(state['status'],'CND_CONFIRMED_INACTIVE_ECT_MISSING')
            self.assertEqual(len(samples),7)
            self.assertTrue(all(p==0 for xyz,p,dA,elem in samples))
            self.assertAlmostEqual(sum(s[2] for s in samples),2.)
            self.assertAlmostEqual(state['nominal_quadrature_area_mm2'],2.)
            np.testing.assert_array_equal(state['normal_force_xyz_N'],[0,0,0])

    def test_readable_pressure_retains_force_moment_and_samples(self):
        ect={'pressure_native':np.array([5.,5.,5.]),'friction_native':np.zeros(3),
             'status':np.array([3,3,3])}
        with patch('loadshare_contact.read_ect',return_value=ect):
            states,maps=self.compute({})
        for state,samples in zip(states,maps):
            np.testing.assert_allclose(state['normal_force_xyz_N'],[0,0,-10],atol=1e-10)
            self.assertAlmostEqual(state['normal_torque_axis_Nm'],0.)
            self.assertEqual(len(samples),7)
            self.assertTrue(all(p>0 for xyz,p,dA,elem in samples))

    def test_final_comparison_titles_areas_scale_and_inferred_zero(self):
        point=(np.array([1.,2.,3.]),0.,.5,0)
        entries={'proximal':{'samples':[point],'state':{
                    'time':3.,'status':'CND_CONFIRMED_INACTIVE_ECT_MISSING',
                    'nominal_quadrature_area_mm2':100.,'cnd_contact_area_mm2':0.}},
                 'distal':{'samples':[(point[0],5.,.5,0)],'state':{
                    'time':3.,'status':'RECONSTRUCTED_NORMAL_PRESSURE_ONLY',
                    'nominal_quadrature_area_mm2':110.,'cnd_contact_area_mm2':12.5}}}
        figures=[]
        def capture(fig,path,**kwargs):
            if Path(path).name.startswith('final_'):
                figures.append(fig)
        with tempfile.TemporaryDirectory() as td, patch('matplotlib.figure.Figure.savefig',new=capture):
            plot_contact_maps('A',entries,Path(td))
        self.assertEqual(len(figures),2)
        for fig in figures:
            self.assertIn('Proximal osteotomy',fig.axes[0].get_title())
            self.assertIn('Distal osteotomy',fig.axes[1].get_title())
            self.assertTrue(all('t = 3' in ax.get_title() for ax in fig.axes[:2]))
            self.assertFalse(any('preload' in t.get_text().lower() for t in fig.findobj() if hasattr(t,'get_text')))
            text=' '.join(t.get_text() for t in fig.axes[0].texts)
            self.assertIn('Nominal: 100.00 mm² | Active (CND): 0.00 mm²',text)
            self.assertIn('zero inferred, ECT absent',text)
        self.assertEqual(figures[0].axes[0].collections[0].get_clim(),(0.,5.))
        self.assertEqual(figures[0].axes[1].collections[0].get_clim(),(0.,5.))

    def test_missing_pressure_and_area_remain_unavailable(self):
        figures=[]
        def capture(fig,path,**kwargs):
            if Path(path).name.startswith('final_'):
                figures.append(fig)
        with tempfile.TemporaryDirectory() as td, patch('matplotlib.figure.Figure.savefig',new=capture):
            plot_contact_maps('A',{},Path(td))
        for fig in figures:
            for ax in fig.axes[:2]:
                self.assertEqual(len(ax.collections),0)
                text=' '.join(t.get_text() for t in ax.texts)
                self.assertIn('Pressure unavailable',text)
                self.assertIn('Active (CND): unavailable',text)

    def test_zero_area_label_removed_but_unavailable_preserved(self):
        figures=[]
        def capture(fig,path,**kwargs):
            figures.append(fig)
        rows=[{'junction':'proximal','nominal_geometric_interface_area_mm2':100.,
               'cnd_active_contact_area_final_mm2':0.},
              {'junction':'distal','nominal_geometric_interface_area_mm2':110.,
               'cnd_active_contact_area_final_mm2':None}]
        with tempfile.TemporaryDirectory() as td, patch('matplotlib.figure.Figure.savefig',new=capture):
            plot_contact_area('A',rows,Path(td))
        text=[t.get_text() for t in figures[0].axes[0].texts]
        self.assertNotIn('0 mm²',text)
        self.assertIn('CND N/A',text)
        self.assertEqual(figures[0].axes[0].patches[1].get_height(),0.)

    def test_torque_values_preserved_without_x_category_labels(self):
        figures=[]
        def capture(fig,path,**kwargs):
            figures.append(fig)
        rows=[{'junction':'proximal','normal_torque_increment_Nm':-.013,
               'friction_torque_increment_Nm':None},
              {'junction':'distal','normal_torque_increment_Nm':-.18,
               'friction_torque_increment_Nm':.25}]
        with tempfile.TemporaryDirectory() as td, patch('matplotlib.figure.Figure.savefig',new=capture):
            plot_contact_contributions('A',rows,Path(td))
        left,right=figures[0].axes
        self.assertEqual(len(left.get_xticks()),0)
        self.assertEqual(len(right.get_xticks()),0)
        self.assertAlmostEqual(left.patches[0].get_height(),-.013)
        self.assertEqual([p.get_height() for p in right.patches],[-.18,.25])
        self.assertEqual(left.get_ylim(),right.get_ylim())

    def test_refresh_rejects_changed_saved_result(self):
        verify_saved_states([{'time':3.,'normal_force_xyz_N':np.array([0.,1.,2.])}],
                            [{'time':'3','normal_force_xyz_N_x':'0',
                              'normal_force_xyz_N_y':'1','normal_force_xyz_N_z':'2'}])
        with self.assertRaisesRegex(ValueError,'changed'):
            verify_saved_states([{'time':3.,'normal_torque_axis_Nm':1.}],
                                [{'time':'3','normal_torque_axis_Nm':'2'}])


if __name__=='__main__':
    unittest.main()
