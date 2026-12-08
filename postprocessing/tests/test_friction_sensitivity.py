"""Scientific edge cases and isolated friction-study flow (no native FE solves)."""
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from study_support.friction_sensitivity import (
    CASES, DEFAULTS, REFERENCE, STUDY_NAME, empty_case, fitted_rotation, host_twist,
    percentage_change, qualified_section_split, read_csv, run, save_csv, save_json, validate_settings)
from study_support.friction_inputs import apdl_evidence, compare_evidence, verify_interface_friction
from study_support.friction_native import collect_rois_and_motion, pressure_descriptors
from study_support.friction_reporting import (line_figure, write_reports,
    torque_section_shares, torque_section_share_figure, TORQUE_SECTION_FIGURE)
from study_support.friction_mesh import physical_mesh, compare_physical_mesh


class PhysicalMeshComparison(unittest.TestCase):
    def mesh(self, permutation=None, dtype=np.int32):
        def header(material,body,real,identifier):
            return [material,body,real,0,0,0,0,0,identifier,0]
        records=[header(1,1,0,101)+list(range(1,11)),
                 header(1,2,0,102)+list(range(11,21)),
                 header(13,13,13,201)+[1,2,3,3,4,5,3,6]+[25,26],
                 header(13,14,13,301)+[11,12,13,13,14,15,13,16],
                 header(1,15,1,401)+[20,21,22]]
        types=[187,187,174,170,179]
        if permutation is not None:
            records=[records[k] for k in permutation];types=[types[k] for k in permutation]
        offsets=np.r_[0,np.cumsum([len(r) for r in records])].astype(dtype)
        return SimpleNamespace(nnum=np.arange(1,31,dtype=dtype),
                               nodes=np.arange(90,dtype=float).reshape(30,3)/10,
                               _elem=np.concatenate(records).astype(dtype),_elem_off=offsets,
                               etype=np.array(types,dtype=dtype))

    def compare(self,a,b):
        return compare_physical_mesh(physical_mesh(a,1),physical_mesh(b,1))

    def test_record_order_and_floating_roundoff_do_not_change_physical_mesh(self):
        a=self.mesh();b=self.mesh([2,4,1,0,3])
        b.nodes[0,1]=np.nextafter(b.nodes[0,1],np.inf)
        result=self.compare(a,b)
        self.assertTrue(result['equivalent_physical_mesh'])
        self.assertEqual(result['canonical_topology_sha256'],result['reference_topology_sha256'])
        self.assertIn(187,result['reordered_element_types'])
        self.assertGreater(result['maximum_coordinate_difference_mm'],0)

    def test_real_coordinate_changes_are_rejected(self):
        a=self.mesh();b=self.mesh();b.nodes[0,0]+=.001
        result=self.compare(a,b)
        self.assertFalse(result['equivalent_physical_mesh'])
        self.assertTrue(any('coordinates differ' in x for x in result['errors']))

    def test_solid_and_contact_connectivity_changes_are_rejected(self):
        for element in (0,2):
            a=self.mesh();b=self.mesh();b._elem[b._elem_off[element]+10]=24
            result=self.compare(a,b)
            self.assertFalse(result['equivalent_physical_mesh'])
            self.assertTrue(any('connectivity differs' in x for x in result['errors']))

    def test_all_element_attributes_remain_exact(self):
        for column in (0,1,2,3,4,5,6,7,9):
            a=self.mesh();b=self.mesh();b._elem[column]+=1
            self.assertFalse(self.compare(a,b)['equivalent_physical_mesh'],column)

    def test_node_and_element_id_changes_are_rejected(self):
        a=self.mesh();b=self.mesh();b.nnum[-1]=100
        self.assertFalse(self.compare(a,b)['equivalent_physical_mesh'])
        b=self.mesh();b._elem[8]=501
        self.assertFalse(self.compare(a,b)['equivalent_physical_mesh'])

    def test_contact_search_tail_is_audited_separately_from_face_nodes(self):
        a=self.mesh();b=self.mesh();b._elem[b._elem_off[2]+18]=27
        result=self.compare(a,b)
        self.assertTrue(result['equivalent_physical_mesh'])
        self.assertTrue(result['contact_search_trailers_differ'])

    def test_integer_storage_width_and_native_unit_conversion(self):
        a=self.mesh(dtype=np.int32);b=self.mesh(dtype=np.int64)
        self.assertTrue(self.compare(a,b)['equivalent_physical_mesh'])
        b.nodes/=1000
        result=compare_physical_mesh(physical_mesh(a,1),physical_mesh(b,1000))
        self.assertTrue(result['equivalent_physical_mesh'])

    def test_duplicate_ids_and_unverified_element_layouts_fail(self):
        for kind in ('node','element','type','length'):
            b=self.mesh()
            if kind=='node':b.nnum[-1]=b.nnum[0]
            if kind=='element':b._elem[b._elem_off[1]+8]=b._elem[8]
            if kind=='type':b.etype[0]=185
            if kind=='length':b._elem_off[1]+=1
            with self.assertRaises(ValueError,msg=kind):
                physical_mesh(b,1)


class ScientificCalculations(unittest.TestCase):
    def test_signed_percent_uses_absolute_reference(self):
        self.assertEqual(percentage_change(-8,-10),20)
        self.assertEqual(percentage_change(12,10),20)
        self.assertEqual(percentage_change(10,10),0)

    def test_zero_and_missing_change_are_undefined(self):
        for a,b in ((1,0),(0,0),(None,2),(2,None),(float('nan'),1),(1,float('inf'))):
            self.assertIsNone(percentage_change(a,b))

    def test_overflowing_change_is_unavailable(self):
        self.assertIsNone(percentage_change(1.,1e-320))

    def test_kabsch_ignores_translation_and_recovers_rotation(self):
        points = np.array([[0,0,0],[2,0,0],[0,3,0],[1,1,1]],float)
        rotation = Rotation.from_rotvec([.03,-.05,.07]).as_matrix()
        measured,residual = fitted_rotation(points,points@rotation.T+[20,-14,2])
        np.testing.assert_allclose(measured,rotation,atol=1e-12)
        self.assertLess(residual,1e-12)
        self.assertAlmostEqual(np.linalg.det(measured),1)

    def test_relative_twist_subtracts_preload_and_distal_rotation(self):
        x = np.array([[0,0,0],[2,0,0],[0,3,0],[2,3,0]],float)
        def state(theta,translation):
            return x@Rotation.from_euler('z',theta).as_matrix().T+translation
        twist,_ = host_twist((x,state(.03,[8,3,0]),state(.08,[9,5,1])),
                            (x,state(.01,[-2,4,1]),state(.03,[-4,8,2])))
        self.assertAlmostEqual(twist,.03,places=12)
        self.assertAlmostEqual(10/twist,333.3333333333333)

    def test_degenerate_host_rotation_is_withheld(self):
        x = np.array([[0,0,0],[1,0,0],[2,0,0]],float)
        with self.assertRaisesRegex(ValueError,'Collinear'):
            fitted_rotation(x,x)
        with self.assertRaises(ValueError):
            fitted_rotation(x[:2],x[:2])

    def test_intact_reference_requires_applicability(self):
        settings = deepcopy(DEFAULTS); validate_settings(settings)
        settings['intact_reference'] = {'stiffness_Nm_per_rad':100}
        with self.assertRaisesRegex(ValueError,'applicability'):
            validate_settings(settings)
        settings['intact_reference']['applicability_evidence'] = 'Matched torsion load, preload and host section span'
        validate_settings(settings)

    def test_section_torque_withheld_without_independent_reactions(self):
        row = {'torque_fraction_status':'VALID_SECTION_SPLIT','section_vs_support_status':'DERIVED_FROM_SAVED_RF',
               'torque_equilibrium_error_percent':0.,'cut_geometry_refinement_torque_percent_of_applied':1.,
               'section_vs_support_torque_error_percent':2.,'torque_bone_or_graft_Nm':3.,
               'torque_implant_Nm':7.,'applied_torque_z_Nm':10.}
        self.assertEqual(qualified_section_split(row),(3.,7.))
        for key,value in (('section_vs_support_status','UNAVAILABLE_SAVED_RF'),
                          ('section_vs_support_torque_error_percent',None),
                          ('cut_geometry_refinement_torque_percent_of_applied',6),
                          ('torque_implant_Nm',-7),('torque_bone_or_graft_Nm',9)):
            invalid = {**row,key:value}; self.assertIsNone(qualified_section_split(invalid))


class InputEvidence(unittest.TestCase):
    def evidence(self, text):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'ds.dat'; path.write_text(text)
            return apdl_evidence(path)

    def test_parameter_contact_friction_is_resolved(self):
        result=self.evidence('/UNITS,MPA\ncid=14\nmp,mu,cid,0.4 ! ignored\n*SET,cid,23\nMP,MU,cid,.4\n')
        self.assertEqual(result['friction_by_material'],{'14':[.4],'23':[.4]})
        self.assertFalse(result['warnings'])

    def test_both_physical_interface_groups_must_match(self):
        groups={'osteotomy':[14,23],'plate_bone':[40]}
        good={'14':[.2],'23':[.2],'40':[.2]}
        self.assertFalse(verify_interface_friction(good,groups,.2))
        for bad in ({**good,'40':[.4]},{'14':[.2],'23':[.2]}):
            self.assertTrue(verify_interface_friction(bad,groups,.2))

    def test_constant_tb_fric_and_unresolved_expressions(self):
        a=self.evidence('TB,FRIC,20\nTBDATA,1,.6\n')
        self.assertEqual(a['friction_by_material'],{'20':[.6]})
        b=self.evidence('cid=14\nMP,MU,cid,expression*2\n')
        self.assertTrue(b['warnings'])
        self.assertFalse(b['friction_by_material'])

    def test_mpdata_constant_friction_uses_first_coefficient_field(self):
        result=self.evidence('MPDATA,MU,13,1,.4\n')
        self.assertEqual(result['friction_by_material'],{'13':[.4]})
        self.assertFalse(result['warnings'])

    def test_nonfriction_material_and_load_changes_are_rejected(self):
        common='/UNITS,MPA\nMP,EX,1,11500\nMP,UVID,1,random-uuid\n'
        load='*DIM,TORQUE,TABLE,2,1,1,TIME\n*TAXIS,TORQUE(1),1,2,3\nTORQUE(1,1,1)=0\nTORQUE(2,1,1)=10000\nF,ALL,MZ,%TORQUE%\nTIME,3\nSOLVE\n'
        ref=self.evidence(common+'MP,MU,14,.4\n'+load)
        other=self.evidence(common.replace('random-uuid','another-uuid')+'MP,MU,14,.2\n'+load)
        self.assertFalse(compare_evidence(ref,other))
        for text in ((common+'MP,MU,14,.2\n'+load).replace('11500','12000'),
                     (common+'MP,MU,14,.2\n'+load).replace('=10000','=12000')):
            self.assertTrue(compare_evidence(ref,self.evidence(text)))

    def test_workbench_directory_paths_are_provenance_not_mechanical_loads(self):
        physical='/UNITS,MPA\nMP,EX,1,11500\nF,100,MZ,10000\nD,200,ALL,0\nTIME,3\nSOLVE\n'
        metadata=''.join(f"*DIM,{key},STRING,248\n{key}(1)='C:\\\\project\\\\SYS-9\\\\'\n" for key in
                         ('_WB_PROJECTSCRATCH_DIR','_WB_SOLVERFILES_DIR','_WB_USERFILES_DIR'))
        ref=self.evidence(metadata+physical)
        changed=metadata.replace('SYS-9','SYS-10').replace('248','512')
        other=self.evidence(changed+physical)
        self.assertFalse(compare_evidence(ref,other))
        self.assertEqual(len(other['ignored_workbench_directory_metadata']),6)
        self.assertNotEqual(ref['raw_load_program_sha256'],other['raw_load_program_sha256'])
        self.assertEqual(ref['load_program_sha256'],other['load_program_sha256'])
        for altered in (physical.replace('10000','12000'),physical.replace('D,200','D,201')):
            self.assertTrue(compare_evidence(ref,self.evidence(changed+altered)))

    def test_other_workbench_strings_and_numeric_tables_still_checked(self):
        physical='/UNITS,MPA\nMP,EX,1,11500\nTIME,3\nSOLVE\n'
        for metadata,changed in (
            ("*DIM,_WB_OTHER,STRING,248\n_WB_OTHER(1)='A'\n", "*DIM,_WB_OTHER,STRING,248\n_WB_OTHER(1)='B'\n"),
            ('*DIM,_WB_SOLVERFILES_DIR,TABLE,1,1,1,TIME\n_WB_SOLVERFILES_DIR(1)=10\n',
             '*DIM,_WB_SOLVERFILES_DIR,TABLE,1,1,1,TIME\n_WB_SOLVERFILES_DIR(1)=20\n'),
        ):
            ref=self.evidence(metadata+physical); other=self.evidence(changed+physical)
            self.assertTrue(compare_evidence(ref,other))
            self.assertFalse(other['ignored_workbench_directory_metadata'])


class NativeMetricBridge(unittest.TestCase):
    def test_existing_micromotion_schema_node_percentile_and_eight_holes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); cases=[empty_case(.4,REFERENCE,'NOT_EXTRACTED')]
            holes={'holes':[{'id':h,'center_mm':[h,0,0]} for h in range(1,9)]}
            folder=root/REFERENCE
            save_csv(folder/'output/hole_stress_summary.csv',[
                {'hole_id':h,'volume_weighted_mean_MPa':10*h} for h in range(1,9)])
            quality={'interfaces':{j:{'coverage_fraction':1.,'flags':[]} for j in ('proximal','distal')}}
            save_json(folder/'output/interface_micromotion/micromotion_quality_and_methods.json',quality)
            for j in ('proximal','distal'):
                save_csv(folder/'output/interface_micromotion'/f'{j}_host_projection_micromotion.csv',[
                    {'signed_normal_increment_mm':-.1,'tangential_increment_magnitude_mm':i/1000} for i in range(101)])
            collect_rois_and_motion(root,cases,holes,DEFAULTS)
            self.assertAlmostEqual(cases[0]['metrics']['proximal_tangential_p95_mm'],.095)
            self.assertEqual(cases[0]['metrics']['proximal_normal_opening_max_mm'],0.)
            self.assertEqual(cases[0]['highest_regional_hole_id'],8)
            self.assertEqual(cases[0]['highest_regional_center_xyz_mm'],[8,0,0])

    def pressure(self, missing=False, pressure=2., status=3):
        # A planar quadratic triangle with known exact 0.5 mm² area.
        x=np.array([[0,0,0],[1,0,0],[0,1,0],[.5,0,0],[.5,.5,0],[0,.5,0]],float)
        surface={'tri_coords_mm':x[None], 'tri_nodes':np.arange(1,7)[None], 'real_id':14}
        lookup=lambda ids,values,requested: values[np.searchsorted(ids,requested)]
        ect=None if missing else {'pressure_native':np.full(3,pressure),'status':np.full(3,status)}
        # The quadrature implementation is the actual frozen engine helper.
        import importlib.util
        root=Path(__file__).resolve().parents[1]
        def module(name,path):
            spec=importlib.util.spec_from_file_location(name,path)
            result=importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result
        surf=module('friction_test_surface',root/'dovetail plate analysis/engine/loadshare_surface.py')
        with patch.dict(sys.modules,{'loadshare_surface':surf}):
            quad=module('friction_test_quad',root/'dovetail plate analysis/engine/fast_contact.py')
        modules={'interface_micromotion':SimpleNamespace(lookup=lookup),
                 'loadshare_contact':SimpleNamespace(read_ect=lambda *a,**k:ect),'fast_contact':quad}
        mesh=SimpleNamespace(etype=np.array([174]),elem_real_constant=np.array([14]))
        rst=SimpleNamespace(_element_solution_header=lambda k:None)
        with patch.dict(sys.modules,modules):
            return pressure_descriptors(rst,mesh,surface,0,1,1,np.arange(1,7),np.zeros_like(x))

    def test_pressure_mean_peak_area_and_sticking(self):
        values=self.pressure()
        self.assertAlmostEqual(values['nominal_area_mm2'],.5)
        self.assertAlmostEqual(values['pressure_recorded_area_mean_MPa'],2.)
        self.assertAlmostEqual(values['pressure_nominal_area_mean_MPa'],2.)
        self.assertAlmostEqual(values['sticking_area_fraction_percent'],100.)
        self.assertAlmostEqual(values['open_area_fraction_percent'],0.)

    def test_missing_ect_never_becomes_zero_pressure_or_open_contact(self):
        values=self.pressure(missing=True)
        self.assertAlmostEqual(values['nominal_area_mm2'],.5)
        self.assertEqual(values['pressure_recorded_area_fraction_percent'],0.)
        for name in ('pressure_corner_peak_MPa','pressure_recorded_area_mean_MPa',
                     'pressure_nominal_area_mean_MPa','open_area_fraction_percent','sliding_area_fraction_percent'):
            self.assertIsNone(values[name])

    def test_saved_zero_is_distinct_from_unavailable(self):
        values=self.pressure(pressure=0,status=0)
        self.assertEqual(values['pressure_corner_peak_MPa'],0.)
        self.assertAlmostEqual(values['open_area_fraction_percent'],100.)


class ReportsAndIsolation(unittest.TestCase):
    def section_rows(self):
        # Recovered torque is 10.4 Nm, not the specified 10 Nm. Applied-load
        # fractions would sum to 104%; within-section shares must sum to 100%.
        return [{'model':case,'section':'graft_midshaft','torque_fraction_status':'VALID_SECTION_SPLIT',
                 'section_vs_support_status':'DERIVED_FROM_SAVED_RF',
                 'torque_equilibrium_error_percent':4.,'section_vs_support_torque_error_percent':1.,
                 'cut_geometry_refinement_torque_percent_of_applied':.001,
                 'torque_bone_or_graft_Nm':9.6,'torque_implant_Nm':.8,'applied_torque_z_Nm':10.}
                for case in (REFERENCE,'sys-10_mu0p2','sys-11_mu0p6')]

    def test_torque_figure_normalizes_transmitted_total_and_keeps_quality_gates(self):
        rows=self.section_rows();before=deepcopy(rows)
        shares=torque_section_shares(rows)
        self.assertEqual([row['mu'] for row in shares],[.2,.4,.6])
        for row in shares:
            self.assertAlmostEqual(row['bone_percent_transmitted'],100*9.6/10.4)
            self.assertAlmostEqual(row['bone_percent_transmitted']+row['implant_percent_transmitted'],100)
            self.assertAlmostEqual(row['transmitted_section_torque_Nm'],10.4)
        self.assertEqual(rows,before)
        rows[1]['section_vs_support_status']='UNAVAILABLE_SAVED_RF'
        invalid=torque_section_shares(rows)[0]
        self.assertIsNone(invalid['bone_percent_transmitted'])
        self.assertIsNone(invalid['implant_percent_transmitted'])

    def test_torque_figure_all_segments_labelled_and_legend_outside_axes(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as td:
            study=Path(td)
            source=study/'load_sharing/section_equilibrium_summary.csv'
            save_csv(source,self.section_rows());original=source.read_bytes()
            observed={};close=plt.close
            def inspect(fig):
                if hasattr(fig,'axes'):
                    ax=fig.axes[0];fig.canvas.draw();renderer=fig.canvas.get_renderer()
                    observed['ticks']=[t.get_text() for t in ax.get_xticklabels()]
                    observed['labels']=[t.get_text() for t in ax.texts]
                    observed['xlabel']=ax.get_xlabel();observed['ylabel']=ax.get_ylabel()
                    observed['title']=fig._suptitle.get_text()
                    observed['legend_labels']=[t.get_text() for t in ax.get_legend().get_texts()]
                    legend=ax.get_legend().get_window_extent(renderer)
                    observed['legend_outside']=legend.x0>ax.get_window_extent(renderer).x1 and legend.x1<=fig.bbox.x1
                    observed['labels_inside_segments']=all(
                        patch.get_window_extent(renderer).contains(*text.get_window_extent(renderer).get_points()[0])
                        and patch.get_window_extent(renderer).contains(*text.get_window_extent(renderer).get_points()[1])
                        for patch,text in zip(ax.patches,ax.texts))
                close(fig)
            with patch('study_support.friction_reporting.plt.close',side_effect=inspect):
                result=torque_section_share_figure(study,DEFAULTS)
            self.assertEqual(observed['ticks'],['0.2','0.4','0.6'])
            self.assertEqual(observed['labels'],['92.3%','7.7%']*3)
            self.assertEqual(observed['legend_labels'],['Bone','Implant'])
            self.assertEqual(observed['xlabel'],'Frictional coefficient')
            self.assertEqual(observed['ylabel'],'Percent of transmitted torsional load (%)')
            self.assertEqual(observed['title'],'Cross-sectional stress integration: Torsional moment at graft midshaft')
            self.assertTrue(observed['legend_outside']);self.assertTrue(observed['labels_inside_segments'])
            self.assertEqual(source.read_bytes(),original)
            figure=study/'load_sharing'/TORQUE_SECTION_FIGURE
            self.assertEqual(figure.read_bytes(),(study/'figures for supplementary materials'/TORQUE_SECTION_FIGURE).read_bytes())
            self.assertEqual(result['file'],TORQUE_SECTION_FIGURE)

    def test_axis_ticks_missing_gap_and_300_dpi(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'test.png'
            cases=[empty_case(mu,c,'TEST') for mu,c in CASES]
            cases[0]['metrics']['torsional_stiffness_Nm_per_rad']=100
            cases[2]['metrics']['torsional_stiffness_Nm_per_rad']=110
            observed={}; close=plt.close
            def inspect(fig):
                if hasattr(fig,'axes'):
                    observed['ticks']=fig.axes[0].get_xticks()
                    observed['values']=fig.axes[0].lines[0].get_ydata()
                close(fig)
            with patch('study_support.friction_reporting.plt.close',side_effect=inspect):
                line_figure(path,cases,['torsional_stiffness_Nm_per_rad'],['Stiffness'],'Test','Nm/rad')
            np.testing.assert_array_equal(observed['ticks'],[.2,.4,.6])
            self.assertTrue(np.isnan(observed['values'][1]))
            data=path.read_bytes(); position=data.index(b'pHYs')
            x,y,units=struct.unpack('>IIB',data[position+4:position+13])
            self.assertEqual(units,1); self.assertAlmostEqual(x*.0254,300,delta=.02)

    def test_missing_input_run_regenerates_three_blank_rows_and_preserves_other_studies(self):
        with tempfile.TemporaryDirectory() as td:
            project=Path(td); study=project/STUDY_NAME
            original=project/'dovetail plate analysis/load_cases/torsion/studies/A/output/result.csv'
            original.parent.mkdir(parents=True); original.write_text('do not change\n')
            old=study/'results/old_success.csv'; old.parent.mkdir(parents=True); old.write_text('obsolete')
            raw=study/REFERENCE/'file.rst'; raw.parent.mkdir(); raw.write_bytes(b'native sentinel')
            with patch('study_support.friction_reporting.comparison_figures',return_value=[]):
                code=run(project)
            self.assertEqual(code,2)
            self.assertEqual(original.read_text(),'do not change\n')
            self.assertEqual(raw.read_bytes(),b'native sentinel')
            self.assertFalse(old.exists()); self.assertEqual(len(list((study/'run_history').rglob('old_success.csv'))),1)
            rows=read_csv(study/'results/comprehensive_summary.csv')
            self.assertEqual([r['mu'] for r in rows],['0.2','0.4','0.6'])
            for row in rows:
                self.assertEqual(row['torsional_stiffness_Nm_per_rad'],'')
                self.assertEqual(row['proximal_frictional_torque_increment_Nm'],'')
            report=json.loads((study/'results/validation_report.json').read_text())
            self.assertTrue(report['existing_project_preserved']); self.assertTrue(report['sensitivity_inputs_preserved'])
            self.assertFalse(report['native_processing_completed'])
            self.assertEqual(report['status'],'MISSING_INPUTS')
            self.assertFalse((study/'.running.lock').exists())

    def test_actual_values_and_reference_changes_reach_csv_and_manuscript(self):
        with tempfile.TemporaryDirectory() as td:
            study=Path(td); cases=[empty_case(mu,c,'TEST') for mu,c in CASES]
            for c,value in zip(cases,[90,100,120]):
                c['metrics']['torsional_stiffness_Nm_per_rad']=value
                c['availability']['torsional_stiffness_Nm_per_rad']='AVAILABLE'
            with patch('study_support.friction_reporting.comparison_figures',return_value=[]):
                write_reports(study,cases,DEFAULTS)
            rows=read_csv(study/'results/comprehensive_summary.csv')
            self.assertEqual(float(rows[0]['torsional_stiffness_Nm_per_rad_change_percent']),-10.)
            self.assertEqual(float(rows[2]['torsional_stiffness_Nm_per_rad_change_percent']),20.)
            text=(study/'results/manuscript_draft.md').read_text(encoding='utf-8')
            self.assertIn('90 (-10%)',text); self.assertIn('cannot be separated',text)


if __name__=='__main__':
    unittest.main()
