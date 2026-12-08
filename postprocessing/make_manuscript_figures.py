"""Build manuscript comparisons; optionally refresh requested source figures/ROIs."""
from pathlib import Path
import argparse,json,subprocess,sys
from study_support.study_profile import profile_for_load

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--load-case',choices=('torsion','compression','both'),default='both',help='Restrict source refresh and manuscript collection to the selected load')
parser.add_argument('--refresh-views',action='store_true')
parser.add_argument('--render-prepared-views',action='store_true',help='Explicitly redraw verified figure-only artifacts without rereading native results')
parser.add_argument('--figure-workers',type=int,choices=(1,2),default=2,help='Independent rendering subprocesses; native preparation remains sequential')
parser.add_argument('--refresh-nail-rois',action='store_true',help='Explicitly regenerate nail ROI reports from verified current stress exports')
args=parser.parse_args()
load_cases=('torsion','compression') if args.load_case=='both' else (args.load_case,)
models=('transverse_plate','dovetail_plate','transverse_nail','dovetail_nail')
prepared=[];jobs=[]
for key in models:
    folder=root/(key.replace('_',' ')+' analysis');profile=json.loads((folder/'analysis_config.json').read_text())
    for load in load_cases:
        active=profile_for_load(profile,load)
        studies=folder/profile['load_cases'][load]['studies']
        if not all((studies/c/'file.rst').is_file() for c in active['mesh_sizes_mm']):continue
        if args.refresh_nail_rois and profile['implant_kind']=='nail':
            code=subprocess.run([sys.executable,'-m','study_support.roi_refresh','--model-root',str(folder),'--load-case',load],cwd=root).returncode
            if code:sys.exit(code)
        if args.refresh_views or args.render_prepared_views:
            for case in active['mesh_sizes_mm']:
                command=[sys.executable,str(root/'study_support/figure_presentation.py'),'--model-root',str(folder),'--case',case,'--load-case',load]
                if args.refresh_views:
                    code=subprocess.run(command+['--action','prepare'],cwd=root).returncode
                    if code:sys.exit(code)
                prepared.append(studies/case/'output/figure_display_data');jobs.append(command)
if prepared:
    sys.path.insert(0,str(root/'study_support'))
    from figure_presentation import update_shared_style
    update_shared_style(root,prepared)
    from concurrent.futures import ThreadPoolExecutor
    def render(command):return subprocess.run(command+['--action','render'],cwd=root).returncode
    with ThreadPoolExecutor(max_workers=args.figure_workers) as executor:
        codes=list(executor.map(render,jobs))
    if any(codes):sys.exit(1)
    from figure_style import stamp_png
    # Native pixels in otherwise unchanged figures are preserved losslessly.
    for key in models:
        folder=root/(key.replace('_',' ')+' analysis');profile=json.loads((folder/'analysis_config.json').read_text())
        for load in load_cases:
            studies=folder/profile['load_cases'][load]['studies']
            if studies.exists():
                for png in studies.rglob('*.png'):
                    if 'run_history' not in png.parts:stamp_png(png)
from study_support.manuscript import build
build(root,load_cases)
