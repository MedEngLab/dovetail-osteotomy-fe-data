"""Refresh v13 contact figures only; solver files and numerical CSVs are read-only.

Reuses the established pressure integration and displacement decoder. Saved
normal-force/torque/area values must agree before any figure is replaced. This
is a focused regeneration, not a new full pipeline or Mechanical validation.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from ansys.mapdl import reader
from interface_micromotion import body_node_lists, contact_surface, select_time
from interface_nsl import load_translations
from loadshare_contact import cnd_read, compute_contact
from loadshare_run import plot_contact_maps, plot_contact_area, plot_contact_contributions


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_saved_states(states, saved_rows):
    """Fail before overwriting figures if a scalar or vector result has changed.

    Accept the existing flattened CSVs or original vector-valued CSVs. Text
    fields and display samples are deliberately outside this numeric comparison.
    """
    for state in states:
        matches=[r for r in saved_rows if abs(float(r['time'])-state['time'])<1e-6]
        if len(matches)!=1:
            raise ValueError('Expected exactly one saved contact state per time')
        saved=matches[0]
        for field,value in state.items():
            if value is None:
                if saved.get(field,'').strip() or any(saved.get(field+'_'+a,'').strip() for a in 'xyz'):
                    raise ValueError(f'Saved numerical result became unavailable: {field}')
                continue
            if isinstance(value,str) or field=='limitations':
                continue
            array=np.asarray(value)
            if array.dtype.kind not in 'fiu':
                continue
            if field in saved:
                text=saved[field]
                expected=json.loads(text) if array.ndim else float(text)
            elif array.shape==(3,) and all(field+'_'+a in saved for a in 'xyz'):
                expected=[float(saved[field+'_'+a]) for a in 'xyz']
            else:
                raise ValueError(f'Missing saved numeric field: {field}')
            if not np.allclose(array,np.asarray(expected),rtol=1e-10,atol=1e-10,equal_nan=False):
                raise ValueError(f'Saved numerical result changed: t={state["time"]}, {field}')


def refresh(studies='load_cases/torsion/studies', models='ABCD'):
    """Regenerate the requested plots without section/stress/sensitivity runs."""
    for model in models:
        case=Path(studies)/model
        out=case/'output'/'load_sharing'
        audit=json.loads((out/'load_sharing_audit.json').read_text(encoding='utf-8'))
        metadata=json.loads((case/'plate_results.metadata.json').read_text(encoding='utf-8'))
        fac={'m':1000.,'mm':1.}[metadata['input_length_unit']]
        sf={'Pa':1e-6,'MPa':1.}[metadata['input_stress_unit']]
        origin=np.asarray(audit['origin_global_mm'],float)
        axis=np.asarray(audit['axis_global'],float)
        if not np.array_equal(axis,[0.,0.,1.]):
            raise ValueError('These figure labels require the global +Z torque axis')
        print(f'{model}: reading contact geometry and the two saved states only ...',flush=True)
        rst=reader.read_binary(case/'file.rst',read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
        mesh=rst.mesh;offsets=mesh._elem_off[:-1]
        k0=select_time(rst,audit['locked_preload_time'],model)
        k1=select_time(rst,audit['final_time'],model)
        bodies=body_node_lists(mesh,offsets)
        sides={name:contact_surface(mesh,offsets,real,bodies,fac)
               for name,real in (('proximal',14),('distal',23))}
        for name,body_ref in (('proximal',3),('distal',2)):
            if sides[name]['body_ref']!=body_ref:
                raise ValueError(f'{model} {name}: unexpected contact-side body assignment')
        needed=np.unique(np.concatenate([s['node_ids'] for s in sides.values()]))
        displacements={}
        for k in (k0,k1):
            ids,u,_=load_translations(rst,k,fac,required_nodes=needed)
            displacements[k]=(ids,u)
        cnd,_=cnd_read(case/'file.cnd',tuple(float(rst.time_values[k]) for k in (k0,k1)),(14,23),fac)
        interfaces={}
        for name,side in sides.items():
            states,maps=compute_contact(rst,mesh,offsets,model,name,side,k0,k1,fac,sf,
                                       displacements,origin,axis,cnd)
            verify_saved_states(states,read_rows(out/f'{name}_pressure_state_details.csv'))
            interfaces[name]={'state':states[-1],'samples':maps[-1]}
        rows=read_rows(out/'interface_contact_integrals.csv')
        numeric_fields=('normal_torque_increment_Nm','friction_torque_increment_Nm',
                        'nominal_geometric_interface_area_mm2','cnd_active_contact_area_final_mm2')
        for row in rows:
            for key in numeric_fields:
                row[key]=None if not row.get(key) else float(row[key])
        plot_contact_maps(model,interfaces,out)
        plot_contact_area(model,rows,out)
        plot_contact_contributions(model,rows,out)
        print(f'{model}: contact figures refreshed; saved numeric states agree within 1e-10.',flush=True)
        del rst,mesh,bodies,displacements,sides,interfaces,maps


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies',default='load_cases/torsion/studies')
    parser.add_argument('--models',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    args=parser.parse_args()
    refresh(args.studies,args.models)
