"""Synthetic study-extension checks; do not certify unseen ANSYS reconstructions."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
# Supports both the delivered root suite and each standalone analysis folder.
for candidate in (ROOT/'study_support',ROOT/'framework',ROOT/'engine',ROOT/'transverse plate analysis',ROOT):
    if candidate.is_dir():sys.path.insert(0,str(candidate))
from study_setup import input_check,resolve_roles,resolve_interfaces,single_cylinder,validate_profile,mesh_inventory,geometry_input,load_case_check
from contact_reporting import host_reporting_states
from surface_pairing import project_triangle,closest_quadratic_triangle,OpposingSurface3D,scatter_data_surface
from study_launch import archive_outputs
from study_profile import profile_for_load


def triangle():
    return np.array([[0,0,0],[2,0,0],[0,2,0],[1,0,0],[1,1,0],[0,1,0]],float)


class StudyExtensionTests(unittest.TestCase):
    def test_compression_refinements_are_independent_of_torsion(self):
        for key,letters in (('transverse_plate','ABCD'),('dovetail_plate','ABCD'),
                            ('transverse_nail','ABCD'),('dovetail_nail','ABCDE')):
            root=ROOT/(key.replace('_',' ')+' analysis')
            profile=json.loads((root/'analysis_config.json').read_text(encoding='utf-8'))
            original=deepcopy(profile);validate_profile(profile)
            compression=profile_for_load(profile,'compression')
            torsion=profile_for_load(profile,'torsion')
            self.assertEqual(''.join(compression['mesh_sizes_mm']),letters)
            self.assertEqual(compression['convergence_hole_id'],8 if profile['implant_kind']=='plate' else 3)
            self.assertEqual(torsion['convergence_hole_id'],3)
            self.assertEqual(compression['mesh_sizes_mm']['D'],.281 if profile['implant_kind']=='plate' else .188)
            if key=='dovetail_nail':self.assertEqual(compression['mesh_sizes_mm']['E'],.094)
            self.assertEqual(torsion['mesh_sizes_mm'],original['mesh_sizes_mm'])
            self.assertEqual(''.join(torsion['mesh_sizes_mm']),{'dovetail_plate':'ABC','dovetail_nail':'ABCD','transverse_nail':'ABCDE'}.get(key,letters))
            compression['mesh_sizes_mm']['A']=999.
            compression['load_cases']['compression']['axial_force_N']=999.
            self.assertEqual(profile,original)

    def test_compression_last_mesh_is_required_without_touching_torsion(self):
        for key in ('dovetail_plate','dovetail_nail','transverse_nail'):
            profile=json.loads((ROOT/(key.replace('_',' ')+' analysis')/'analysis_config.json').read_text())
            letters=list(profile_for_load(profile,'compression')['mesh_sizes_mm'])
            with tempfile.TemporaryDirectory() as td:
                root=Path(td)
                for load in ('torsion','compression'):
                    active=profile_for_load(profile,load)
                    for case in active['mesh_sizes_mm']:
                        folder=root/active['load_cases'][load]['studies']/case;folder.mkdir(parents=True)
                        for name in ('file.rst','ds.dat'):(folder/name).write_bytes(b'solver sentinel')
                last=root/profile['load_cases']['compression']['studies']/letters[-1]
                (last/'file.rst').unlink()
                comp=input_check(root,profile,'compression');torsion=input_check(root,profile,'torsion')
                self.assertEqual(comp['missing_required'],[str(last/'file.rst')])
                self.assertFalse(torsion['missing_required'])
                self.assertFalse(comp['unconfigured_case_directories'])
                self.assertEqual((root/profile['load_cases']['torsion']['studies']/'A/file.rst').read_bytes(),b'solver sentinel')

    def test_unconfirmed_compression_sizes_cannot_reach_analysis(self):
        profile=json.loads((ROOT/'dovetail nail analysis/analysis_config.json').read_text())
        profile['load_cases']['compression']['mesh_sizes_mm']['E']=None
        validate_profile(profile)
        with self.assertRaisesRegex(ValueError,'confirm refinement mesh sizes'):
            profile_for_load(profile,'compression',require_sizes=True)
        profile_for_load(profile,'torsion',require_sizes=True)
        with tempfile.TemporaryDirectory() as td:
            for case in 'ABCDE':
                folder=Path(td)/'load_cases/compression/studies'/case;folder.mkdir(parents=True)
                for name in ('file.rst','ds.dat'):(folder/name).write_bytes(b'input sentinel')
            check=input_check(td,profile,'compression')
            self.assertEqual(check['status'],'MESH_SIZES_UNCONFIRMED')
            self.assertEqual(check['unconfirmed_mesh_sizes'],['E'])
            self.assertFalse(check['missing_required'])

    def test_compression_preparation_uses_all_meshes_and_preserves_torsion_state(self):
        from study_support.study_launch import main
        from study_support.study_setup import write_json
        profile=json.loads((ROOT/'dovetail nail analysis/analysis_config.json').read_text())
        # Synthetic sizes exercise routing; these are not real model metadata.
        profile['load_cases']['compression']['mesh_sizes_mm']=dict(A=1.6,B=.8,C=.4,D=.2,E=.1)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);write_json(root/'analysis_config.json',profile)
            saved=root/'run_state/torsion/run_status.json';write_json(saved,{'sentinel':'completed torsion'})
            before=saved.read_bytes()
            for case in 'ABCDE':
                folder=root/'load_cases/compression/studies'/case;folder.mkdir(parents=True)
                (folder/'file.rst').write_bytes(b'not opened in this test')
                (folder/'ds.dat').write_text('/title,compression\n')
            with patch('study_support.study_launch.prepare',return_value=(root/'runtime.json',root/'holes.json')) as prepare:
                with patch('study_support.study_launch.subprocess.run') as execute:
                    self.assertEqual(main(root,['--load-case','compression','--prepare-only']),0)
            self.assertEqual(''.join(prepare.call_args.args[1]['mesh_sizes_mm']),'ABCDE')
            self.assertEqual(prepare.call_args.args[2],'compression');execute.assert_not_called()
            self.assertEqual(saved.read_bytes(),before)

    def test_compression_load_conflict_in_added_last_mesh_is_not_skipped(self):
        profile=json.loads((ROOT/'dovetail plate analysis/analysis_config.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            for case in 'ABCD':
                folder=Path(td)/'load_cases/compression/studies'/case;folder.mkdir(parents=True)
                (folder/'ds.dat').write_text('/title,'+('torsion' if case=='D' else 'compression')+'\n')
            check=load_case_check(td,profile,'compression')
            self.assertEqual(len(check['records']),4)
            self.assertEqual(len(check['errors']),1)
            self.assertTrue(check['errors'][0].startswith('D:'))

    def test_compression_manuscript_selects_the_new_finest_stages(self):
        from manuscript import load_model
        for key,last in (('dovetail_plate','D'),('dovetail_nail','E'),('transverse_nail','D')):
            item=load_model(ROOT,key,'compression')
            self.assertEqual(item['case'],last)
            self.assertEqual(item['folder'].parts[-4:-1],('load_cases','compression','studies'))

    def test_transverse_nail_compression_rejects_E_preserves_torsion_E(self):
        profile=json.loads((ROOT/'transverse nail analysis/analysis_config.json').read_text())
        validate_profile(profile)
        self.assertEqual(''.join(profile_for_load(profile,'torsion')['mesh_sizes_mm']),'ABCDE')
        self.assertEqual(''.join(profile_for_load(profile,'compression')['mesh_sizes_mm']),'ABCD')
        profile['load_cases']['compression']['mesh_sizes_mm']['E']=.094
        with self.assertRaisesRegex(ValueError,'expected ordered mesh stages'):validate_profile(profile)

    def test_compression_collection_replaces_stale_rows_and_preserves_torsion(self):
        from manuscript import write_csv,write_load_rows,read_csv
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'manifest.csv'
            saved={'load_case':'torsion','model':'transverse_nail','mesh_case':'E','figure':'existing.png'}
            stale={'load_case':'compression','model':'transverse_nail','mesh_case':'E','figure':'stale.png'}
            current={**stale,'mesh_case':'D','figure':'current.png'}
            write_csv(path,[saved,stale]);write_load_rows(path,[current],('compression',))
            self.assertEqual(read_csv(path),[saved,current])

    def test_compression_batch_never_launches_torsion(self):
        import runpy, shutil
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            script=Path(td)/'run_all_analyses.py';shutil.copy2(ROOT/'run_all_analyses.py',script)
            with patch.object(sys,'argv',[str(script),'--load-case','compression']):
                with patch('subprocess.run',return_value=SimpleNamespace(returncode=0)) as execute:
                    with self.assertRaises(SystemExit) as completed:runpy.run_path(str(script),run_name='__main__')
            self.assertEqual(completed.exception.code,0)
            self.assertEqual(execute.call_count,12)
            for call in execute.call_args_list:
                command=call.args[0]
                self.assertEqual(command[command.index('--load-case')+1],'compression')
                self.assertNotIn('torsion',command)
            self.assertTrue((Path(td)/'batch_status_compression.json').is_file())
            self.assertFalse((Path(td)/'batch_status_torsion.json').exists())

    def test_nail_hole_labels_do_not_average_oval_regions(self):
        from study_setup import label_nail_holes
        holes=[{'id':2,'center_mm':[0,0,380],'reference_contact_pair':[25]},
               {'id':3,'center_mm':[0,0,70],'reference_contact_pair':[21]}]
        diagnostics=[{'center_mm':[0,0,400],'real_id':23,'fit_status':'rejected_non_circular_or_incomplete_surface'},
                     {'center_mm':[0,0,50],'real_id':27,'fit_status':'rejected_non_circular_or_incomplete_surface'}]
        labels=label_nail_holes(holes,diagnostics)
        self.assertEqual([r['id'] for r in labels],[1,2,3,4])
        self.assertEqual([r['id'] for r in labels if r['averaged']],[2,3])
        with self.assertRaises(ValueError):label_nail_holes(holes,diagnostics[:1])

    def test_surface_display_keeps_six_nodes_and_nodal_scalar_extrema(self):
        from publication_views import surface_mesh
        values=np.array([[0.,1.,2.,3.,4.,5.]])
        mesh=surface_mesh(triangle()[None,:,:],values)
        self.assertEqual(mesh.n_cells,4)
        np.testing.assert_array_equal(mesh.points,triangle())
        np.testing.assert_array_equal(mesh.point_data['value'],values.ravel())
        with self.assertRaises(ValueError):surface_mesh(triangle()[None,:,:],np.full((1,6),float('nan')))

    def test_manuscript_split_requires_valid_signed_equilibrium(self):
        from manuscript import eligible_split,peak_roi
        row={'torque_fraction_status':'VALID_SECTION_SPLIT','torque_bone_or_graft_Nm':'4.',
             'torque_implant_Nm':'5.8','applied_torque_z_Nm':'10.'}
        split=eligible_split(row,'torque')
        self.assertAlmostEqual(split['graft_percent_recovered']+split['implant_percent_recovered'],100.)
        self.assertAlmostEqual(split['equilibrium_error_percent'],2.)
        self.assertIsNone(eligible_split({**row,'torque_fraction_status':'DO_NOT_NORMALIZE_REACTION_DISAGREEMENT'},'torque'))
        self.assertIsNone(eligible_split({**row,'torque_implant_Nm':'1.'},'torque'))
        self.assertIsNone(eligible_split({**row,'torque_implant_Nm':'-1.'},'torque'))
        self.assertIsNone(eligible_split({},'torque'))
        self.assertEqual(peak_roi([{'hole_id':2,'volume_weighted_mean_MPa':'4'},{'hole_id':3,'volume_weighted_mean_MPa':'8'}])['hole_id'],3)

    def test_accelerated_contact_quadrature_matches_all_reference_samples(self):
        from fast_contact import contact_quad_tri6 as fast
        from loadshare_math import contact_quad_tri6 as reference
        rng=np.random.default_rng(50184)
        for index in range(80):
            xyz=triangle()+rng.normal(0,.05,(6,3))
            rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
            xyz=xyz@rotation+rng.uniform(-300,300,3)
            normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
            normal*=(-1 if index%2 else 1)
            pressures=np.zeros(3) if index%3==0 else rng.uniform(0,20,3)
            origin=rng.uniform(-300,300,3)
            expected=reference(xyz,pressures,normal,origin)
            actual=fast(xyz,pressures,normal,origin)
            for a,b in zip(actual[:3],expected[:3]):np.testing.assert_array_equal(a,b)
            for aa,bb in zip(actual[3],expected[3]):
                for a,b in zip(aa,bb):np.testing.assert_array_equal(a,b)

    def test_accelerated_contact_quadrature_keeps_invalid_input_failures(self):
        from fast_contact import contact_quad_tri6 as fast
        from loadshare_math import contact_quad_tri6 as reference
        for xyz,pressure in ((triangle()[:3],[1,2,3]),(triangle(),[-1,0,0]),
                             (triangle(),[1,float('nan'),3]),(triangle(),[1,2]),
                             (np.zeros((6,3)),[1,2,3])):
            for function in (fast,reference):
                with self.assertRaises(ValueError):function(xyz,pressure,[0,0,1],[0,0,0])

    def test_pruned_curved_pairing_matches_exhaustive_reference_and_tie_rules(self):
        from surface_pairing import closest_quadratic_triangle
        reverse=triangle()[[0,2,1,5,4,3]]
        curved=reverse.copy();curved[3:,2]=.2
        vertical=np.array([[0,0,0],[0,0,2],[0,2,0],[0,0,1],[0,1,1],[0,1,0]],float)
        xyz=np.array([reverse,reverse,curved+[2,0,0],vertical])
        ids=np.array([70,20,40,90]);surface=OpposingSurface3D(xyz,ids)
        queries=np.array([[.1,.1,.02],[.9,.9,0],[2.3,.3,.12],[10,10,10],[1e-10,.5,0],[.01,.4,.8]])
        normals=np.array([[0,0,1]]*5+[[1,0,0]])
        for gap in (.1,.5):
            target,weights,distances=surface.pair(queries,normals,gap)
            reference=[]
            for point,normal in zip(queries,normals):
                best=None
                for face in surface.tree.query_ball_point(point,float(surface.radius.max()+gap)):
                    if np.linalg.norm(surface.centers[face]-point)>surface.radius[face]+gap:continue
                    distance,N,_,n=closest_quadratic_triangle(surface.xyz[face],point)
                    alignment=float(np.dot(normal,n))
                    if distance>gap or alignment>-.1:continue
                    rank=(round(distance,9),alignment,int(surface.ids[face]))
                    if best is None or rank<best[0]:best=(rank,face,N,distance)
                reference.append(best)
            for i,answer in enumerate(reference):
                if answer is None:
                    self.assertEqual(target[i],-1);self.assertTrue(np.isnan(distances[i]))
                else:
                    self.assertEqual(target[i],answer[1]);np.testing.assert_array_equal(weights[i],answer[2]);self.assertEqual(distances[i],answer[3])
            self.assertEqual(target[0],1)  # Equal geometry chooses original lower element ID.

    def test_dovetail_nail_ends_at_D_and_excludes_E_without_changing_inputs(self):
        profile={'name':'Dovetail Nail','reconstruction_id':'dovetail_nail','implant_kind':'nail',
                 'mesh_sizes_mm':dict(A=1.5,B=.75,C=.375,D=.1875),
                 'hole_ids':[2,3],'convergence_hole_id':3,'roi':{'diameter_mm':5.5,'height_mm':8.},
                 'host_plane_distance_mm':120.,'pairing_max_gap_mm':1.,
                 'reference_state':'initial_unloaded','preload_time':0.,'final_time':2.,
                 'load_cases':{'torsion':{'studies':'studies','torque_Nm':10.,'axial_force_N':0.}}}
        validate_profile(profile)
        with tempfile.TemporaryDirectory() as folder:
            extra=Path(folder)/'studies/E';extra.mkdir(parents=True)
            sentinel=extra/'file.rst';sentinel.write_bytes(b'preserved earlier solver input')
            check=input_check(folder,profile,'torsion')
            self.assertEqual(len(check['missing_required']),8)
            self.assertEqual({r['mesh'] for r in check['files']},set('ABCD'))
            self.assertEqual(check['unconfigured_case_directories'],['E'])
            self.assertEqual(sentinel.read_bytes(),b'preserved earlier solver input')
        profile['mesh_sizes_mm']['E']=.09375
        with self.assertRaises(ValueError):validate_profile(profile)
        del profile['mesh_sizes_mm']['E'];del profile['mesh_sizes_mm']['D']
        with self.assertRaises(ValueError):validate_profile(profile)

    def test_contact_record_trailing_opposing_nodes_are_not_surface_membership(self):
        from types import SimpleNamespace
        records=[]
        for ref in (7,31):
            r=np.zeros(20,dtype=np.int64);r[1]=ref;r[10:20]=np.arange((ref==31)*10+1,(ref==31)*10+11);records.append(r)
        r=np.zeros(20,dtype=np.int64);r[10:18]=[1,2,3,3,4,5,3,6];r[18:]=[11,12];records.append(r)
        r=np.zeros(18,dtype=np.int64);r[10:18]=[11,12,13,13,14,15,13,16];records.append(r)
        offsets=np.r_[0,np.cumsum([len(r) for r in records])]
        mesh=SimpleNamespace(_elem=np.concatenate(records),_elem_off=offsets,
                             etype=np.array([187,187,174,170]),elem_real_constant=np.array([0,0,410,410]),
                             nnum=np.arange(1,21),nodes=np.zeros((20,3)))
        with tempfile.TemporaryDirectory() as folder:
            dat=Path(folder)/'ds.dat';dat.write_text('')
            _,contacts,_=mesh_inventory(mesh,dat,1.)
        self.assertEqual(contacts[410]['contact'],{7})
        self.assertEqual(contacts[410]['target'],{31})

    def test_action_reaction_reporting_preserves_raw_states(self):
        raw={'normal_force_xyz_N':np.array([2.,3.,4.]),'normal_moment_xyz_Nm':np.array([5.,6.,7.]),
             'normal_force_axis_N':4.,'normal_torque_axis_Nm':7.,'cnd_normal_force_N':[2,3,4]}
        host=host_reporting_states([raw],31,7)[0]
        np.testing.assert_array_equal(host['normal_force_xyz_N'],[-2,-3,-4])
        self.assertEqual(host['normal_torque_axis_Nm'],-7.)
        self.assertEqual(host['cnd_normal_force_N'],[2,3,4])
        np.testing.assert_array_equal(raw['normal_force_xyz_N'],[2,3,4])
        self.assertEqual(raw['normal_torque_axis_Nm'],7.)

    def test_restart_uses_explicit_base_input_and_load_case_conflict_is_reported(self):
        profile={'mesh_sizes_mm':{'A':1.5},'load_cases':{'torsion':{'studies':'studies'}}}
        with tempfile.TemporaryDirectory() as folder:
            case=Path(folder)/'studies/A';case.mkdir(parents=True)
            (case/'ds.dat').write_text('antype,0,rest,1,2,continue\nf,all,mz,10.\ntime,2.\n')
            with self.assertRaises(ValueError):geometry_input(case)
            (case/'ds_0_0.dat').write_text('/title,dovetail_nail_compression--Static Structural\n/units,MKS\n')
            self.assertEqual(geometry_input(case).name,'ds_0_0.dat')
            result=load_case_check(folder,profile,'torsion')
            self.assertEqual(result['status'],'LOAD_CASE_CONFLICT')
            self.assertTrue(result['errors'])
            self.assertEqual(result['records'][0]['commands'][0]['command'],'f,all,mz,10.')

    def test_prescribed_nail_E_and_finite_load_reference_are_required(self):
        profile={'reconstruction_id':'transverse_nail','implant_kind':'nail',
                 'mesh_sizes_mm':dict(A=1.5,B=.75,C=.375,D=.1875,E=.09375),
                 'hole_ids':[2,3],'convergence_hole_id':3,'roi':{'diameter_mm':5.5,'height_mm':8.},
                 'host_plane_distance_mm':120.,'pairing_max_gap_mm':1.,'preload_time':2.,'final_time':3.,
                 'load_cases':{'torsion':{'torque_Nm':10.,'axial_force_N':0.}}}
        validate_profile(profile)
        del profile['mesh_sizes_mm']['E']
        with self.assertRaises(ValueError):validate_profile(profile)
        profile['mesh_sizes_mm']['E']=.09375;profile['load_cases']['torsion']['torque_Nm']=float('nan')
        with self.assertRaises(ValueError):validate_profile(profile)

    def test_output_history_preserves_inputs_and_rejects_external_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'analysis';studies=root/'studies';case=studies/'A';output=case/'output'
            output.mkdir(parents=True);(case/'file.rst').write_bytes(b'original solver sentinel')
            (output/'old.csv').write_text('old output',encoding='utf-8')
            archive_outputs(root,studies,['A'],'torsion')
            self.assertEqual((case/'file.rst').read_bytes(),b'original solver sentinel')
            self.assertFalse(output.exists())
            self.assertEqual(len(list((root/'run_history').rglob('old.csv'))),1)
            with self.assertRaises(ValueError):archive_outputs(root,Path(td)/'external',['A'],'torsion')

    def test_five_refinements_report_every_missing_required_file(self):
        profile={'name':'Nail','mesh_sizes_mm':dict(A=1.5,B=.75,C=.375,D=.1875,E=.09375),
                 'load_cases':{'torsion':{'studies':'studies'}}}
        with tempfile.TemporaryDirectory() as folder:
            check=input_check(folder,profile,'torsion')
        self.assertEqual(len(check['missing_required']),10)
        self.assertEqual(len(check['missing_diagnostics']),15)
        self.assertEqual(len(check['missing_optional_diagnostics']),5)
        self.assertTrue(any('E' in Path(path).parts for path in check['missing_required']))

    def test_arbitrary_original_body_ids_are_classified_without_renumbering(self):
        bodies={31:{'name':'graft','centroid_mm':[0,0,200]},7:{'name':'proximal bone','centroid_mm':[0,0,350]},
                92:{'name':'distal bone','centroid_mm':[0,0,50]},5:{'name':'fixation_nail','centroid_mm':[0,0,200]},
                101:{'name':'screw 1','centroid_mm':[0,0,300]},204:{'name':'screw 2','centroid_mm':[0,0,100]}}
        roles=resolve_roles(bodies,None,'nail')
        self.assertEqual(roles,{'distal_host':92,'graft':31,'proximal_host':7,'implant':5,'screws':[101,204]})
        with self.assertRaises(ValueError):resolve_roles(bodies,{**roles,'screws':[101]},'nail')

    def test_contact_side_inference_uses_membership_and_cnd_not_v13_ids(self):
        roles={'proximal_host':7,'distal_host':92,'graft':31}
        contacts={410:{'contact':{7},'target':{31}},509:{'contact':{31},'target':{7}},
                  800:{'contact':{92},'target':{31}},901:{'contact':{31},'target':{92}}}
        zero={'area_mm2':0.,'normal_force_N':[0,0,0],'tangential_force_N':[0,0,0]}
        loaded={'area_mm2':1.,'normal_force_N':[0,0,1],'tangential_force_N':[0,0,0]}
        cnd={(3.,real):(loaded if real in (509,800) else zero) for real in contacts}
        result=resolve_interfaces(contacts,roles,None,cnd)
        self.assertEqual(result['proximal']['selected_real_id'],509)
        self.assertEqual(result['distal']['selected_real_id'],800)
        with self.assertRaises(ValueError):resolve_interfaces(contacts,roles,None,{})
        cnd[3.,410]=loaded
        with self.assertRaises(ValueError):resolve_interfaces(contacts,roles,None,cnd)

    def test_single_round_cylinder_fit_does_not_require_two_plate_radii(self):
        theta=np.linspace(0,2*np.pi,48,endpoint=False)
        xyz=np.array([[x,2.4*np.cos(t),280+2.4*np.sin(t)] for x in (-3,-1,1,3) for t in theta])
        normals=np.array([[0,np.cos(t),np.sin(t)] for x in (-3,-1,1,3) for t in theta])
        fit=single_cylinder(xyz,normals)
        self.assertEqual(fit['fit_status'],'candidate_pass_review_visual')
        self.assertAlmostEqual(fit['radius_mm'],2.4,places=6)
        self.assertGreater(abs(fit['axis'][0]),.99999)

    def test_oval_surface_is_not_accepted_as_a_round_nail_bore(self):
        theta=np.linspace(0,2*np.pi,48,endpoint=False)
        xyz=np.array([[x,3.5*np.cos(t),2*np.sin(t)] for x in (-3,-1,1,3) for t in theta])
        fit=single_cylinder(xyz,None)
        self.assertEqual(fit['fit_status'],'rejected_non_circular_or_incomplete_surface')

    def test_round_bore_contact_rim_is_recorded_without_accepting_a_slot(self):
        theta=np.linspace(0,2*np.pi,48,endpoint=False)
        bore=np.array([[x,2.5*np.cos(t),2.5*np.sin(t)] for x in (-3,-1,1,3) for t in theta])
        rim=np.array([[x,2.8*np.cos(t),2.8*np.sin(t)] for x in (-3,3) for t in theta[::2]])
        fit=single_cylinder(np.vstack([bore,rim]),None)
        self.assertEqual(fit['fit_status'],'candidate_pass_review_visual')
        self.assertEqual(fit['fit_region'],'dominant_circular_band_excluding_contact_rim')
        self.assertGreater(fit['cylindrical_band_fraction'],.7)
        self.assertAlmostEqual(fit['radius_mm'],2.5,places=6)
        slot=np.array([[x,y,z] for x in (-3,-1,1,3) for y in np.linspace(-4,4,30) for z in (-2.5,2.5)])
        self.assertEqual(single_cylinder(slot,None)['fit_status'],'rejected_non_circular_or_incomplete_surface')

    def test_simplex_projection_and_quadratic_interpolation(self):
        for uv in ([-1,2],[2,2],[-1,-1],[.2,.3]):
            q=project_triangle(uv);self.assertGreaterEqual(q.min(),0);self.assertLessEqual(q.sum(),1+1e-12)
        distance,N,xyz,normal=closest_quadratic_triangle(triangle(),[.5,.5,.1])
        self.assertAlmostEqual(distance,.1,places=10)
        np.testing.assert_allclose(xyz,[.5,.5,0],atol=1e-10)
        self.assertAlmostEqual(N.sum(),1.)

    def test_back_facing_nearby_surface_is_rejected(self):
        forward=triangle();reverse=forward[[0,2,1,5,4,3]]
        surface=OpposingSurface3D(np.array([forward,reverse]),[10,20])
        target,_,_=surface.pair([[.5,.5,.01]],[[0,0,1]],.1)
        self.assertEqual(target[0],1)
        rejected,_,_=OpposingSurface3D(np.array([forward]),[10]).pair([[.5,.5,.01]],[[0,0,1]],.1)
        self.assertEqual(rejected[0],-1)

    def test_vertical_dovetail_flank_is_paired_in_three_dimensions(self):
        # A vertical face collapses under a global X/Y projection.
        vertical=np.array([[0,0,0],[0,0,2],[0,2,0],[0,0,1],[0,1,1],[0,1,0]],float)
        horizontal=triangle()[[0,2,1,5,4,3]]
        surface=OpposingSurface3D(np.array([horizontal,vertical]),[10,20])
        target,N,distance=surface.pair([[.01,.4,.8]],[[1,0,0]],.1)
        self.assertEqual(target[0],1)
        self.assertAlmostEqual(distance[0],.01,places=10)
        np.testing.assert_allclose(N[0]@vertical,[0,.4,.8],atol=1e-10)

    def test_curved_patch_broad_phase_bounds_include_surface_bulging(self):
        from interface_pairing import tri6_shape
        curved=triangle();curved[3:,2]=1.
        surface=OpposingSurface3D(curved[None,:,:],[1])
        for r in np.linspace(0,1,15):
            for s in np.linspace(0,1-r,15):
                point=tri6_shape([r,s])[0]@curved
                self.assertLessEqual(np.linalg.norm(point-surface.centers[0]),surface.radius[0]+1e-12)

    def test_local_opening_and_common_rigid_translation(self):
        host_xyz=triangle();graft_xyz=host_xyz[[0,2,1,5,4,3]]
        host={'node_ids':np.arange(1,7),'tri_nodes':np.arange(1,7)[None,:],
              'coords_mm':host_xyz,'tri_coords_mm':host_xyz[None,:,:],'element_ids':np.array([1]),'body_ref':1,'real_id':10}
        graft={'node_ids':np.arange(11,17),'tri_nodes':np.arange(11,17)[None,:],
               'coords_mm':graft_xyz,'tri_coords_mm':graft_xyz[None,:,:],'element_ids':np.array([2]),'body_ref':2,'real_id':20}
        bodies={1:{'centroid':np.array([0,0,-1])},2:{'centroid':np.array([0,0,1])}}
        ids=np.r_[np.arange(1,7),np.arange(11,17)];zero=np.zeros((12,3));motion=np.tile([.1,.2,.3],(12,1))
        result=scatter_data_surface('A','proximal',host,graft,bodies,ids,zero,ids,motion)
        np.testing.assert_allclose(result['normal_mm'],0,atol=1e-12)
        np.testing.assert_allclose(result['tangent_mm'],0,atol=1e-12)
        motion[6:,2]+=.02
        result=scatter_data_surface('A','proximal',host,graft,bodies,ids,zero,ids,motion)
        np.testing.assert_allclose(result['normal_mm'],.02,atol=1e-10)
        self.assertEqual(result['coverage'],1.)


if __name__=='__main__':unittest.main()
