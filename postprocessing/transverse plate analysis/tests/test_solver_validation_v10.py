"""Synthetic, solver-free unit tests for additive v10 input/log auditing."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from solver_validation_v10 import (
    parse_solver_messages, parse_monitor, parse_ds_evidence,
    reaction_and_section_check, cnd_contact_check, run,
)


def write_csv(p, rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


class ValidationTests(unittest.TestCase):
    def test_solver_warning_and_recovered_step_not_automatically_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'solve.out'
            p.write_text('*** WARNING *** CP 1 TIME 1\nAUTOMATIC BISECTION\nTHE SOLUTION IS DONE\n')
            r=parse_solver_messages(p)
            self.assertEqual(r['warning_count'],1)
            self.assertEqual(r['error_count'],0)
            self.assertTrue(r['completion_marker_found'])
            self.assertGreater(r['retry_or_iteration_mentions'],0)
            self.assertEqual(r['status'],'WARNINGS_REQUIRE_REVIEW')

    def test_solver_fatal_error_flag(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'file0.err'
            p.write_text('*** ERROR ***\nFATAL ERROR due to corrupted mesh\n')
            r=parse_solver_messages(p)
            self.assertTrue(r['failure_marker_found'])
            self.assertEqual(r['status'],'FATAL_OR_ERROR_MESSAGES')

    def test_monitor_history_no_global_support_claim(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'ds.dat').write_text('MONITOR,3,114,FZ\nF,114,FZ,-2000\n')
            mon=(root/'file.mntr')
            mon.write_text('''SOLUTION HISTORY INFORMATION FOR JOB: file.mntr
 LOAD SUB- NO. NO. TOTL INCREMENT TOTAL VARIAB 1 VARIAB 2 VARIAB 3 VARIAB 4
 STEP STEP ATTMP ITER ITER TIME/LFACT TIME/LFACT MONITOR MONITOR MONITOR MONITOR
 1 1 1 2 2 0.2 2.0 0 0 -10 0
 2 2 2 5 7 1.0 3.0 0 0 -210 0
''')
            ds=parse_ds_evidence(root/'ds.dat')
            r=parse_monitor(mon,2.,3.,ds['monitor_definitions'])
            self.assertEqual(r['records'],2)
            self.assertEqual(r['reaction_monitors'][0]['increment'],-200)
            self.assertIn('NOT_TOTAL_SUPPORT',r['reaction_monitors'][0]['comparison_scope'])
            self.assertTrue(any('multiple attempts' in s for s in r['warnings']))

    def test_monitor_reconfigured_channel_not_assigned(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'ds.dat';p.write_text('MONITOR,3,123,FZ\nMONITOR,3,456,MZ\n')
            m=Path(td)/'file.mntr';m.write_text('1 1 1 2 2 .5 2 0 0 -4 0\n1 2 1 2 4 1 3 0 0 -7 0\n')
            r=parse_monitor(m,2.,3.,parse_ds_evidence(p)['monitor_definitions'])
            self.assertEqual(r['reaction_monitors'],[])
            self.assertTrue(any('reconfigured' in x for x in r['warnings']))

    def test_equilibrium_comparisons_and_cnd(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            write_csv(p/'support_reaction_validation.csv', [{'model':'A',
                 'increment':json.dumps({'force_z_N':2000.,'torque_z_Nm':-10.})}])
            write_csv(p/'section_equilibrium.csv',[{'section':'graft_mid', 'increment_axial_force_N':-2000,
                  'increment_torque_z_Nm':10, 'status':'EXTRACTED_BUT_UNVERIFIED',
                  'section_vs_support_axial_error_percent':0,'section_vs_support_torque_error_percent':0}])
            r=reaction_and_section_check('A',p,-2000,10,5)
            self.assertTrue(all(x['status']=='EQUILIBRIUM_AGREEMENT_WITHIN_TOLERANCE' for x in r))
            self.assertEqual(r[0]['section_vs_support_percent_error'],0.)
            write_csv(p/'proximal_pressure_state_details.csv',[{'time':3,'normal_force_xyz_N':'[0, 0, -999]',
                 'cnd_normal_force_N':'[0, 0, -1000]', 'cnd_tangential_force_N':'[1, 2, 3]',
                 'cnd_contact_area_mm2':'51', 'contact_side_real_id':'14'}])
            c=cnd_contact_check('A',p,5)
            self.assertEqual(c[0]['status'],'ECT_CND_FORCE_AGREEMENT')
            self.assertAlmostEqual(c[0]['normal_force_relative_error_percent'],.1)
            self.assertEqual(c[1]['status'],'NO_ECT_STATE_DETAILS')

    def test_end_to_end_all_models_missing_logs_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for model in 'ABCD':
                (root/model/'output'/'load_sharing').mkdir(parents=True)
            r=run(root)
            self.assertEqual(len(r['quality']),4)
            self.assertTrue(all(q['status']=='REVIEW_REQUIRED' for q in r['quality']))
            self.assertTrue((root/'load_sharing'/'validation_v10'/'solver_quality_A_to_D.csv').is_file())
            self.assertTrue((root/'B'/'output'/'load_sharing'/'validation_v10'/'solver_validation_v10.json').is_file())


if __name__=='__main__':unittest.main()
