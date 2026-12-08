"""Load one model's explicit original-ID mapping before importing v13 modules."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--runtime',required=True)
parser.add_argument('--holes',required=True)
parser.add_argument('--root',required=True)
args,remaining=parser.parse_known_args()
root=Path(args.root);runtime=json.loads(Path(args.runtime).read_text(encoding='utf-8'))
os.environ['FEMUR_MODEL_RUNTIME']=args.runtime
sys.path.insert(0,str(root/'engine'))
load_path=next(item['studies'] for item in runtime['load_cases'].values()
               if Path(item['studies']).parts==Path(runtime['active_studies']).parts) if runtime.get('active_studies') else None
if load_path is None:
    load_path=runtime['load_cases'][runtime['active_load_case']]['studies']
state=Path(args.runtime).parent
sys.argv=[str(root/'engine'/'run_all.py'),'--studies',str(root/load_path),'--config',args.holes,
          '--reference',str(root/'config'/'reference_screw_regions.json'),
          '--plate-ref',str(runtime['body_refs']['implant']),
          '--hole',str(runtime['convergence_hole_id']),
          '--diameter',str(runtime['roi']['diameter_mm']),'--height',str(runtime['roi']['height_mm']),
          '--v11-geometry-config',str(state/'load_sharing_geometry.json')]+remaining
runpy.run_path(str(root/'engine'/'run_all.py'),run_name='__main__')
