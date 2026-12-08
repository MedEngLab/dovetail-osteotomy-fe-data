"""Run the independent analyses; collect manuscript figures with make_manuscript_figures.py afterward."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

MODELS={'transverse_plate':'transverse plate analysis','dovetail_plate':'dovetail plate analysis',
        'transverse_nail':'transverse nail analysis','dovetail_nail':'dovetail nail analysis'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    parser.add_argument('--load-case',choices=['torsion','compression'],default='torsion')
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--torque-Nm',type=float)
    parser.add_argument('--axial-force-N',type=float)
    parser.add_argument('--preload-time',type=float)
    parser.add_argument('--final-time',type=float)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parent
    extra=['--load-case',args.load_case]
    for attr,flag in [('strict','--strict'),('prepare_only','--prepare-only')]:
        if getattr(args,attr):extra.append(flag)
    for attr,flag in [('torque_Nm','--torque-Nm'),('axial_force_N','--axial-force-N'),('preload_time','--preload-time'),('final_time','--final-time')]:
        if getattr(args,attr) is not None:extra.extend([flag,str(getattr(args,attr))])
    checks=[]
    # Check ALL requested inputs before launching any long analysis, preventing
    # an accidental rerun of the old 30+GB dataset while other cases are absent.
    for key in args.models:
        folder=root/MODELS[key]
        code=subprocess.run([sys.executable,str(folder/'run_analysis.py'),'--check-inputs','--load-case',args.load_case],cwd=folder).returncode
        row={'reconstruction':key,'input_check_returncode':code}
        if not code and not args.check_inputs:
            row['load_check_returncode']=subprocess.run([sys.executable,str(folder/'run_analysis.py'),'--check-loads','--load-case',args.load_case],cwd=folder).returncode
        checks.append(row)
    status_path=root/f'batch_status_{args.load_case}.json'
    if args.check_inputs or any(row['input_check_returncode'] or row.get('load_check_returncode',0) for row in checks):
        status={'load_case':args.load_case,'status':'INPUT_CHECK_ONLY' if args.check_inputs else 'INPUT_PREFLIGHT_FAILED_NO_ANALYSIS_LAUNCHED',
                'models':checks,'comparison_figures_generated':False}
        status_path.write_text(json.dumps(status,indent=2),encoding='utf-8')
        return 2 if any(row['input_check_returncode'] or row.get('load_check_returncode',0) for row in checks) else 0
    for row in checks:
        folder=root/MODELS[row['reconstruction']]
        row['analysis_returncode']=subprocess.run([sys.executable,str(folder/'run_analysis.py')]+extra,cwd=folder).returncode
    failed=any(row['analysis_returncode'] for row in checks)
    status_path.write_text(json.dumps({'load_case':args.load_case,'status':'FAILED_OR_INCOMPLETE' if failed else 'COMPLETED_REVIEW_QUALITY_FLAGS',
                                      'models':checks,'comparison_figures_generated':False},indent=2),encoding='utf-8')
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
