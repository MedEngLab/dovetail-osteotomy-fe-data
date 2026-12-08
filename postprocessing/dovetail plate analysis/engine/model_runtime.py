"""Explicit, per-process model assignments for the configured v13 engine.

Original ANSYS IDs are retained. A separate process handles each reconstruction
and load case, so an imported module never changes mappings during a run.
"""
import json
import os
from pathlib import Path

SETTINGS=json.loads(Path(os.environ['FEMUR_MODEL_RUNTIME']).read_text(encoding='utf-8'))
CASES=tuple(SETTINGS['mesh_sizes_mm'])
SIZES=SETTINGS['mesh_sizes_mm']
ROLES=SETTINGS['body_refs']
PROXIMAL_REF=int(ROLES['proximal_host'])
DISTAL_REF=int(ROLES['distal_host'])
GRAFT_REF=int(ROLES['graft'])
IMPLANT_REF=int(ROLES['implant'])
BONE_REFS=(PROXIMAL_REF,DISTAL_REF,GRAFT_REF)
BODY_REFS=tuple(BONE_REFS)+(IMPLANT_REF,)+tuple(map(int,ROLES['screws']))
BODY_LABELS={PROXIMAL_REF:'proximal_host',DISTAL_REF:'distal_host',GRAFT_REF:'graft',
             IMPLANT_REF:SETTINGS['implant_kind'],
             **{int(ref):f'screw_{i}' for i,ref in enumerate(ROLES['screws'],1)}}
EXPECTED_HOLE_IDS=tuple(SETTINGS['hole_ids'])
INTERFACE_PAIRS={name:{'real_constant_ids':[int(v['host_real_id']),int(v['graft_real_id'])],
                      'host_body_ref':PROXIMAL_REF if name=='proximal' else DISTAL_REF,
                      'graft_body_ref':GRAFT_REF}
                 for name,v in SETTINGS['interfaces'].items()}
SELECTED_CONTACT_IDS={name:int(v['selected_real_id']) for name,v in SETTINGS['interfaces'].items()}
LOAD_DESCRIPTION=SETTINGS['load_description']


def refinement_text(text):
    """Use the active load's last mesh in report names and range captions."""
    return (text.replace('A_to_D', 'A_to_'+CASES[-1]).replace('A_D', 'A_'+CASES[-1])
            .replace('A–D', 'A–'+CASES[-1]).replace('A-D', 'A-'+CASES[-1]))


def selected_contact_ids(case):
    """Use that mesh's CND-verified active pass; never borrow A's active side."""
    mappings=SETTINGS.get('case_interfaces')
    if mappings is None:return dict(SELECTED_CONTACT_IDS)  # Older/synthetic runtimes.
    if case not in mappings:raise ValueError(f'Missing contact-side assignment for {case}')
    return {name:int(row['selected_real_id']) for name,row in mappings[case].items()}


def state_time(rst,index):
    if index == -1 and SETTINGS.get('reference_state')=='initial_unloaded':return 0.
    if index < 0:raise ValueError('Negative native result index is not permitted')
    return float(rst.time_values[index])
