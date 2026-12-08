"""Explicit figure-only refresh, shared by standalone model launchers."""
from pathlib import Path
import argparse,sys


def refresh(root,case,load_case,contact_only=False):
    root=Path(root).resolve()
    sys.path.insert(0,str(root/'engine'))
    from figure_presentation import prepare_case,render_case,sensitivity_figures
    import json
    prepare_case(root,case,load_case)
    render_case(root,case,load_case)
    profile=json.loads((root/'analysis_config.json').read_text(encoding='utf-8'))
    sensitivity_figures(root/profile['load_cases'][load_case]['studies']/case)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root',required=True);parser.add_argument('--case',required=True)
    parser.add_argument('--load-case',default='torsion',choices=('torsion','compression'))
    parser.add_argument('--contact-only',action='store_true',help='Compatibility option; shared presentation now refreshes all requested views')
    args=parser.parse_args();refresh(args.model_root,args.case,args.load_case,args.contact_only)
