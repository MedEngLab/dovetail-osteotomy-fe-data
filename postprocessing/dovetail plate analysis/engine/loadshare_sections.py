"""Recover component-wise load paths from SOLID187 stress cross-sections.

Derived from Subbu's section_load_sharing numerical kernel, generalized to
A–D and to BOTH axial forces and torsional moments at every chosen plane.
Cuts are selected OUTSIDE the actual screw solid envelopes, with a configurable
axial clearance. If a clean section cannot be found the analysis refuses to
manufacture a load-sharing fraction at that position.

The exact saved Gauss-point solver traction integral is unavailable. Here we
integrate recovered four-corner ENS tensors over subdivided quadratic SOLID187
geometry in the CURRENT configuration. Subdivision 1 and 2 are compared.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)
import numpy as np
from loadshare_section_kernel import candidate, integrate_tet_levels
from interface_micromotion import lookup
from initial_reference import load_translations


def body_reference(mesh,off):
    return np.asarray(mesh._elem[off+1],dtype=np.int64)


def screw_intervals(mesh, off, length_factor, excluded=(*BONE_REFS,IMPLANT_REF)):
    """Projection of ACTUAL screw geometry onto global Z; combines all screw bodies."""
    references=body_reference(mesh,off)
    ids=np.flatnonzero((np.asarray(mesh.etype)==187) & (~np.isin(references,excluded)))
    result=[]
    for start in range(0,len(ids),4096):
        chunk=ids[start:start+4096]
        conn=mesh._elem[off[chunk,None]+np.arange(10,20)]
        xyz=lookup(mesh.nnum,mesh.nodes,conn)*length_factor
        zz=xyz[:,:,2]
        result.extend(zip(zz.min(axis=1).tolist(), zz.max(axis=1).tolist()))
    return np.asarray(result).reshape(-1,2)


def pick_cut_positions(interfaces, screw_z, specimen_bounds, *, clearance_mm=3.0, attempts=None):
    """Find screw-free cuts near the junctions and at graft midshaft.

    Sections are chosen from reference geometry ONLY. No stress or load data
    are involved, avoiding stress-based cherry-picking of regions.
    """
    if attempts is None:attempts=(3,5,8,12,16,20,25,30,40,55)
    ip={k:np.asarray(interfaces[k]['host']['coords_mm']) for k in ('proximal','distal')}
    zc={k:float(np.median(v[:,2])) for k,v in ip.items()}
    candidates=[]
    for key in ('proximal','distal'):
        host=interfaces[key]['host'];graft=interfaces[key]['graft']
        zh=float(np.median(host['coords_mm'][:,2])); zg=float(np.median(graft['coords_mm'][:,2]))
        # Infer host/graft side of junction using the HOST/GRAFT SOLID centroids,
        # passed in by caller as part of interface metadata.
        host_center=float(interfaces[key]['host_body_centroid_mm'][2]);graft_center=float(interfaces[key]['graft_body_centroid_mm'][2])
        side=1 if host_center>graft_center else -1
        # Avoid cutting through an oblique / interlocking osteotomy envelope.
        jext=np.r_[host['coords_mm'][:,2], graft['coords_mm'][:,2]]
        extreme=float(jext.max() if side>0 else jext.min())
        candidates.append((key+'_host', [(extreme+side*d) for d in attempts]))
    zmid=.5*(zc['proximal']+zc['distal'])
    candidates.append(('graft_midshaft',[zmid]+[zmid+s*d for d in (3,6,10,15,20,25) for s in (-1,1)]))
    cuts=[];errors=[]
    for name,positions in candidates:
        clean=[]
        for z in positions:
            if z<specimen_bounds[0]+1 or z>specimen_bounds[1]-1:continue
            if len(screw_z) and np.any((z>=screw_z[:,0]-clearance_mm)&(z<=screw_z[:,1]+clearance_mm)):
                continue
            clean.append(float(z))
        if not clean:
            errors.append(name+': NO_SCREW_FREE_SECTION')
        else:
            cuts.append({'name':name,'z_mm':clean[0], 'screw_clearance_mm':float(clearance_mm),
                         'candidate_count_without_screws':len(clean)})
    return cuts,errors


def get_stress4(rst,k,selected_element,stress_factor,header=None):
    """Read original four recovered corner stresses: XX YY ZZ XY YZ XZ."""
    if k == -1:
        from initial_reference import require_initial
        require_initial();return np.zeros((4,6))
    ix,_,base=header if header is not None else rst._element_solution_header(k)
    if ix[selected_element]<=0:raise ValueError('Missing ENS solution pointer on SOLID187')
    p=rst.read_record(int(base)+int(ix[selected_element]))
    offset=int(p[rst.ELEMENT_INDEX_TABLE_KEYS.index('ENS')])
    if offset<=0:raise ValueError('Missing SOLID187 ENS record for section')
    values=np.asarray(rst.read_record(int(base)+int(ix[selected_element])+offset),float)
    if len(values)!=24 or not np.all(np.isfinite(values)):
        raise ValueError('Expected 4*6 finite corner stresses in ENS')
    return values.reshape(4,6)*stress_factor


def recover_sections(rst, mesh, off, cuts, k0,k1, length_factor, stress_factor, origin_mm,
                     *, subdivision=2, max_move_mm=3.0):
    """Integrate each body's current stress-based section force & moment.

    For performance, select all candidates by reference Z bounding boxes with
    a conservative displacement margin. Then use actual current-coordinate
    intersection after loading the selected nodes only.
    """
    if not cuts:return [],{}
    refs=body_reference(mesh,off)
    ids=np.flatnonzero(np.asarray(mesh.etype)==187)
    bounds=np.asarray([c['z_mm'] for c in cuts],float)
    selected=[];cut_matches=[];conn_chunks=[]
    for start in range(0,len(ids),8192):
        chunk=ids[start:start+8192]
        con=mesh._elem[off[chunk,None]+np.arange(10,20)]
        xyz=lookup(mesh.nnum,mesh.nodes,con)*length_factor
        zlow=xyz[:,:,2].min(axis=1);zhigh=xyz[:,:,2].max(axis=1)
        near=(zlow[:,None]-max_move_mm<=bounds[None,:]) & (zhigh[:,None]+max_move_mm>=bounds[None,:])
        keep=near.any(axis=1)
        if keep.any():
            selected.extend(chunk[keep].tolist());cut_matches.extend(near[keep].tolist());conn_chunks.append(con[keep])
    if not selected:raise ValueError('No SOLID187 elements intersect any chosen section')
    selected=np.asarray(selected,dtype=np.int64);possible=np.asarray(cut_matches,bool)
    con=np.vstack(conn_chunks);needed=np.unique(con)
    nodes={};decoders={}
    for k in (k0,k1):
        nn,u,source=load_translations(rst,k,length_factor,required_nodes=needed)
        nodes[k]=(nn,u);decoders[str(k)]=source
    orig=lookup(mesh.nnum,mesh.nodes,con)*length_factor
    accum={}
    for cut in cuts:
        for k in (k0,k1):
            for body in BODY_REFS:accum[(cut['name'],k,body)]={d:{'F':np.zeros(3),'M':np.zeros(3),'area':0.0,'elements':0} for d in (1,subdivision)}
    # RST result headers include an element index table for the entire mesh.
    # Cache them once per state, not once per selected FE element.
    headers={k:(None if k==-1 else rst._element_solution_header(k)) for k in (k0,k1)}
    for j,idx in enumerate(selected):
        body=int(refs[idx]);
        if body not in BODY_REFS:raise ValueError('Unclassified solid body in section')
        candidates=np.flatnonzero(possible[j])
        if not len(candidates):continue
        stress={}
        for k in (k0,k1):stress[k]=get_stress4(rst,k,int(idx),stress_factor,header=headers[k])
        for k in (k0,k1):
            nn,u=nodes[k]
            coords=orig[j]+lookup(nn,u,con[j])
            if np.max(np.linalg.norm(coords-orig[j],axis=1))>max_move_mm:
                raise ValueError('Section displacement exceeded candidate-selection margin; rerun with larger --v9-max-move-mm')
            for ci in candidates:
                cut=cuts[ci];point=np.asarray([0.,0.,cut['z_mm']]);n=np.asarray([0.,0.,1.])
                if not candidate(coords,point,n):continue
                vals=integrate_tet_levels(coords,stress[k],point,n,np.asarray(origin_mm),max_depth=subdivision)
                for depth in (1,subdivision):
                    val=vals[depth];a=accum[(cut['name'],k,body)][depth]
                    a['F']+=val['F'];a['M']+=val['M']/1000.0;a['area']+=val['area']
                    if val['area']>0:a['elements']+=1
    rows=[]
    labels=BODY_LABELS
    for cut in cuts:
        for k in (k0,k1):
            for body in BODY_REFS:
                for depth in (1,subdivision):
                    a=accum[(cut['name'],k,body)][depth]
                    rows.append({'section':cut['name'],'section_z_mm':cut['z_mm'],
                                 'state_index':int(k),'state_time':state_time(rst,k),
                                 'body_ref':body,'body':labels[body],
                                 'group':'bone_or_graft' if body in BONE_REFS else 'implant',
                                 'subdivision_depth':depth,'F_N':a['F'],'M_Nm':a['M'],
                                 'axial_force_N':float(a['F'][2]),'torque_z_Nm':float(a['M'][2]),
                                 'area_mm2':float(a['area']),'cut_elements':int(a['elements'])})
    return rows,decoders
