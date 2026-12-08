"""Input inventory and geometry preparation for independent reconstruction studies.

Model roles are inferred only from unambiguous body names/axial ordering and
contact/target node membership. Ambiguous assignments stop with an inventory;
no stresses or desired load fractions are used to choose anatomy or hole axes.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
if __package__:
    from .study_profile import mesh_sizes_for_load, unconfirmed_mesh_sizes, validate_load_meshes
else:
    from study_profile import mesh_sizes_for_load, unconfirmed_mesh_sizes, validate_load_meshes

REQUIRED=('file.rst','ds.dat')
DIAGNOSTICS=('file.cnd','file.mntr','file0.err')
OPTIONAL_DIAGNOSTICS=('solve.out',)


def validate_profile(profile):
    """Reject accidental missing refinements, wrong ROI IDs and invalid settings."""
    prescribed={'transverse_plate':{'A':1.5,'B':.75,'C':.375,'D':.28},
                'dovetail_plate':{'A':1.5,'B':.75,'C':.375},
                'transverse_nail':{'A':1.5,'B':.75,'C':.375,'D':.1875,'E':.09375},
                'dovetail_nail':{'A':1.5,'B':.75,'C':.375,'D':.1875}}
    expected=prescribed[profile['reconstruction_id']]
    if profile['mesh_sizes_mm']!=expected or list(profile['mesh_sizes_mm'])!=list(expected):
        raise ValueError('Refinement labels/sizes/order do not match the prescribed reconstruction study')
    ids=[2,3] if profile['implant_kind']=='nail' else list(range(1,9))
    if profile['hole_ids']!=ids or profile['convergence_hole_id']!=3:raise ValueError('Required implant hole IDs or convergence hole 3 changed')
    for value in (profile['roi']['diameter_mm'],profile['roi']['height_mm'],profile['host_plane_distance_mm'],profile['pairing_max_gap_mm']):
        if not math.isfinite(value) or value<=0:raise ValueError('ROI and geometry distances must be finite and positive')
    if not all(math.isfinite(profile[k]) for k in ('preload_time','final_time')) or profile['preload_time']>=profile['final_time']:
        raise ValueError('Saved times must be finite and ordered preload before final')
    if profile.get('reference_state','saved_preload') not in ('saved_preload','initial_unloaded'):
        raise ValueError('Unknown reference_state')
    if profile.get('reference_state')=='initial_unloaded' and profile['preload_time']!=0:
        raise ValueError('An initial unloaded reference must have preload_time=0; it is not a saved RST set')
    for name,load in profile['load_cases'].items():
        validate_load_meshes(profile,name)
        if not all(math.isfinite(load[k]) for k in ('torque_Nm','axial_force_N')):raise ValueError('Applied-load references must be finite')


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(data,indent=2,default=convert,allow_nan=False)+'\n',encoding='utf-8')


def input_check(root,profile,load_case):
    """Inventory every prescribed refinement before an expensive RST read."""
    studies=Path(root)/profile['load_cases'][load_case]['studies']
    sizes=mesh_sizes_for_load(profile,load_case)
    unconfirmed=unconfirmed_mesh_sizes(profile,load_case)
    records=[];missing=[];warnings=[];optional_missing=[]
    for case in sizes:
        for name in REQUIRED+DIAGNOSTICS+OPTIONAL_DIAGNOSTICS:
            path=studies/case/name
            present=path.is_file() and path.stat().st_size>0
            records.append({'mesh':case,'file':str(path),'present_nonempty':present,
                            'required':name in REQUIRED,'bytes':path.stat().st_size if path.is_file() else None})
            if not present:
                (missing if name in REQUIRED else warnings if name in DIAGNOSTICS else optional_missing).append(str(path))
    extra=sorted(p.name for p in studies.iterdir() if p.is_dir() and re.fullmatch('[A-Z]',p.name)
                 and p.name not in sizes) if studies.is_dir() else []
    return {'reconstruction':profile['name'],'load_case':load_case,'studies':str(studies),
            'mesh_sizes_mm':sizes,'unconfirmed_mesh_sizes':unconfirmed,
            'convergence_hole_id':profile['load_cases'][load_case].get('convergence_hole_id',profile.get('convergence_hole_id')),
            'unconfigured_case_directories':extra,
            'files':records,'missing_required':missing,'missing_diagnostics':warnings,
            'missing_optional_diagnostics':optional_missing,
            'status':'MISSING_REQUIRED_INPUTS' if missing else ('MESH_SIZES_UNCONFIRMED' if unconfirmed else 'INPUT_FILES_PRESENT_NOT_YET_VALIDATED')}


def body_names(dat):
    """Link Workbench body comments to the following SOLID187 type reference."""
    result={};name=None
    with Path(dat).open(encoding='latin-1',errors='replace') as stream:
        for line in stream:
            match=re.search(r'Elements for Body\s+\d+\s+"([^"]+)"',line,re.I)
            if match:name=match.group(1)
            match=re.match(r'\s*et\s*,\s*(\d+)\s*,\s*187\b',line,re.I)
            if match and name is not None:result[int(match.group(1))]=name;name=None
    return result


def geometry_input(folder):
    """A restart DAT contains no original bodies/units; use its supplied base DAT."""
    folder=Path(folder);current=folder/'ds.dat'
    with current.open(encoding='latin-1') as stream:header=stream.read(8192)
    if re.search(r'(?im)^\s*antype\s*,\s*0\s*,\s*rest\b',header):
        base=folder/'ds_0_0.dat'
        if not base.is_file():raise ValueError(f'{folder.name}: restart ds.dat needs its original ds_0_0.dat for body names and units')
        return base
    return current


def load_case_check(root,profile,load_case):
    """Find explicit input/load-case conflicts before expensive result processing.

    This inventories evidence; it cannot prove every APDL expression, surface
    load or restart history. Unknown evidence is left unverified, never passed
    off as an independently validated applied resultant.
    """
    records=[];errors=[]
    for case in mesh_sizes_for_load(profile,load_case):
        folder=Path(root)/profile['load_cases'][load_case]['studies']/case
        try:base=geometry_input(folder)
        except ValueError as exc:errors.append(str(exc));continue
        with base.open(encoding='latin-1') as stream:header=stream.read(8192)
        title=re.search(r'(?im)^\s*/title\s*,(.*)',header)
        title=title.group(1).strip() if title else ''
        evidence=[]
        with (folder/'ds.dat').open(encoding='latin-1') as stream:
            for i,line in enumerate(stream,1):
                if re.match(r'\s*(?:time\s*,|f\s*,|sfe\s*,|sload\s*,)',line,re.I):
                    evidence.append({'line':i,'command':line.strip()})
        mentions={word for word in ('compression','torsion') if re.search(r'\b'+word+r'\b',title.replace('_',' '),re.I)}
        conflict=bool(mentions and load_case not in mentions)
        if conflict:errors.append(f'{case}: requested {load_case}, but original input title identifies {sorted(mentions)}. Supply matching solver files; changing Python load references does not change the solved loading.')
        records.append({'mesh':case,'geometry_input':str(base),'title':title,'commands':evidence,
                        'status':'LOAD_CASE_CONFLICT' if conflict else 'NO_EXPLICIT_TITLE_CONFLICT_LOAD_HISTORY_REQUIRES_REVIEW'})
    return {'load_case':load_case,'records':records,'errors':errors,
            'status':'LOAD_CASE_CONFLICT' if errors else 'NO_EXPLICIT_INPUT_CONFLICT_NOT_FULL_LOAD_VALIDATION'}


def mesh_inventory(mesh,dat,factor):
    """Inventory actual solid bodies and contact/target memberships, without VTK."""
    off=mesh._elem_off[:-1];refs=np.asarray(mesh._elem[off+1],np.int64)
    types=np.asarray(mesh.etype);names=body_names(dat);bodies={}
    owner=np.full(len(mesh.nnum),-1,np.int64)
    for ref in np.unique(refs[types==187]):
        indices=np.flatnonzero((refs==ref)&(types==187));parts=[]
        for start in range(0,len(indices),8192):
            chunk=indices[start:start+8192]
            parts.append(np.unique(mesh._elem[off[chunk,None]+np.arange(10,20)]))
        nodes=np.unique(np.concatenate(parts));idx=np.searchsorted(mesh.nnum,nodes)
        xyz=np.asarray(mesh.nodes[idx],float)*factor
        conflict=(owner[idx]==-2)|((owner[idx]>=0)&(owner[idx]!=ref))
        owner[idx[~conflict]]=int(ref);owner[idx[conflict]]=-2
        bodies[int(ref)]={'ref':int(ref),'name':names.get(int(ref),''),'solid_elements':len(indices),
                          'nodes':nodes,'centroid_mm':xyz.mean(axis=0),'min_mm':xyz.min(axis=0),'max_mm':xyz.max(axis=0)}
    contacts={}
    for element in np.flatnonzero(np.isin(types,[170,174])):
        record=mesh._elem[off[element]:mesh._elem_off[element+1]]
        # RST contact records can append opposing-body reference nodes after
        # the eight surface connectivity slots. They are not contact-face nodes.
        nodes=np.unique(record[10:18]);nodes=nodes[nodes>0]
        if not len(nodes):continue
        idx=np.searchsorted(mesh.nnum,nodes)
        if np.any(idx>=len(mesh.nnum)) or not np.array_equal(mesh.nnum[idx],nodes):raise ValueError('Contact node absent')
        owners=np.unique(owner[idx]);body=int(owners[0]) if len(owners)==1 and owners[0]>=0 else None
        real=int(mesh.elem_real_constant[element]);kind='contact' if types[element]==174 else 'target'
        entry=contacts.setdefault(real,{'real_id':real,'contact':set(),'target':set(),'contact_faces':0})
        if body is not None:entry[kind].add(body)
        else:entry.setdefault('unresolved_membership',True)
        if kind=='contact':entry['contact_faces']+=1
    clean=[{**row,'contact':sorted(row['contact']),'target':sorted(row['target'])} for row in contacts.values()]
    serial_bodies=[{k:v for k,v in row.items() if k!='nodes'} for row in bodies.values()]
    return bodies,contacts,{'solid_bodies':serial_bodies,'contact_regions':clean,
                           'element_types':sorted(map(int,np.unique(types)))}


def resolve_roles(bodies,explicit,implant_kind):
    if explicit:
        roles={key:int(explicit[key]) for key in ('proximal_host','distal_host','graft','implant')}
        roles['screws']=list(map(int,explicit['screws']))
    else:
        screws=[k for k,b in bodies.items() if re.search(r'screw|schraub',b['name'],re.I)]
        implants=[k for k,b in bodies.items() if implant_kind in b['name'].lower()
                  and not re.search(r'osteotomy|screw',b['name'],re.I)]
        if len(implants)!=1:raise ValueError('Set body_refs explicitly: implant name is ambiguous; inspect inventory.json')
        bones=[k for k in bodies if k not in screws+implants]
        if len(bones)!=3 or not screws:raise ValueError('Set body_refs explicitly: expected three bone/graft bodies and named screws')
        bones.sort(key=lambda k:bodies[k]['centroid_mm'][2])
        roles={'distal_host':bones[0],'graft':bones[1],'proximal_host':bones[2],
               'implant':implants[0],'screws':sorted(screws)}
    assigned=[roles[k] for k in ('proximal_host','distal_host','graft','implant')]+roles['screws']
    if len(assigned)!=len(set(assigned)) or set(assigned)!=set(bodies):
        raise ValueError('body_refs must classify every SOLID187 body exactly once; omitted load paths are not allowed')
    if not bodies[roles['distal_host']]['centroid_mm'][2]<bodies[roles['graft']]['centroid_mm'][2]<bodies[roles['proximal_host']]['centroid_mm'][2]:
        raise ValueError('Anatomical role ordering conflicts with the configured global +Z proximal direction')
    return roles


def resolve_interfaces(contacts,roles,explicit,cnd):
    result={}
    for junction in ('proximal','distal'):
        host=roles[junction+'_host'];graft=roles['graft']
        candidates={}
        for side,body,other in [('host',host,graft),('graft',graft,host)]:
            candidates[side]=[real for real,row in contacts.items()
                if row['contact']=={body} and row['target']=={other}]
        if explicit:
            selected={k:int(explicit[junction][k]) for k in ('host_real_id','graft_real_id','selected_real_id')}
        else:
            if any(len(candidates[side])!=1 for side in ('host','graft')):
                raise ValueError(f'{junction}: cannot infer exactly one host and graft CONTA174 region. '
                                 'Inspect inventory and set interfaces; multi-region or target-only layouts require verified mapping.')
            selected={'host_real_id':candidates['host'][0],'graft_real_id':candidates['graft'][0]}
            active=[]
            for real in selected.values():
                rows=[v for (time,r),v in cnd.items() if r==real]
                if not rows:raise ValueError(f'{junction}: CND cannot determine physical active side; set selected_real_id after verification')
                if any(v['area_mm2']>1e-6 or np.linalg.norm(v['normal_force_N'])>1e-6 or np.linalg.norm(v['tangential_force_N'])>1e-6 for v in rows):active.append(real)
            if len(active)>1:raise ValueError(f'{junction}: both symmetric passes transmit load; verify the pressure/side convention explicitly')
            selected['selected_real_id']=active[0] if active else selected['host_real_id']
        for side in ('host','graft'):
            real=selected[side+'_real_id'];body=host if side=='host' else graft;other=graft if side=='host' else host
            if real not in contacts or contacts[real]['contact']!={body} or contacts[real]['target']!={other}:
                raise ValueError(f'{junction} {side}: configured original real ID does not join the intended bodies')
        if selected['selected_real_id'] not in (selected['host_real_id'],selected['graft_real_id']):raise ValueError('Selected contact side is outside its junction')
        result[junction]=selected
    return result


def single_cylinder(points,normals,_allow_rim=True):
    """Fit ONE radius for a round nail bore; reject slotted/two-center surfaces."""
    from scipy.optimize import least_squares
    from fit_hole_axes import principal_axis_candidates,basis,normalize
    points=np.asarray(points,float);anchor=(points.min(axis=0)+points.max(axis=0))/2
    if len(points)<12:raise ValueError('Too few points for a cylindrical bore fit')
    trials=[]
    for w in principal_axis_candidates(points,normals):
        u,v,w=basis(w)
        def geometry(q):
            axis=normalize(w+q[2]*u+q[3]*v);center=anchor+q[0]*u+q[1]*v
            dx=points-center;rad=np.linalg.norm(dx-np.outer(dx@axis,axis),axis=1)
            return axis,center,rad
        start=np.array([0.,0.,0.,0.,1.]);start[4]=np.median(geometry(start)[2])
        fit=least_squares(lambda q:geometry(q)[2]-q[4],start,loss='soft_l1',f_scale=.03,
                          bounds=([-10,-10,-.8,-.8,.2],[10,10,.8,.8,15]),max_nfev=350)
        axis,center,rad=geometry(fit.x);err=np.abs(rad-fit.x[4])
        uu,vv,_=basis(axis);angles=np.sort(np.mod(np.arctan2((points-center)@vv,(points-center)@uu),2*np.pi))
        coverage=2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi]))
        trials.append({'center_mm':center.tolist(),'axis':axis.tolist(),'radius_mm':float(fit.x[4]),
                       'median_radial_residual_mm':float(np.median(err)),'p90_radial_residual_mm':float(np.quantile(err,.9)),
                       'angular_coverage_degrees':float(np.degrees(coverage)),'success':bool(fit.success)})
    best=min(trials,key=lambda t:t['p90_radial_residual_mm'])
    best['fit_status']='candidate_pass_review_visual' if best['success'] and best['p90_radial_residual_mm']<=.15 and best['angular_coverage_degrees']>=240 else 'rejected_non_circular_or_incomplete_surface'
    if best['fit_status']!='candidate_pass_review_visual' and _allow_rim:
        # A screw-contact region can contain the outer lip as well as the
        # cylindrical bore. Require a dominant, almost complete circular band;
        # do not relax the cylinder residual threshold to admit a slot/oval.
        axis=np.asarray(best['axis']);delta=points-np.asarray(best['center_mm'])
        radial=np.linalg.norm(delta-np.outer(delta@axis,axis),axis=1)
        inliers=np.abs(radial-best['radius_mm'])<=.05
        if inliers.mean()>=.70:
            uu,vv,_=basis(axis);angles=np.sort(np.mod(np.arctan2(delta[inliers]@vv,delta[inliers]@uu),2*np.pi))
            coverage=np.degrees(2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
            if coverage>=300:
                refined=single_cylinder(points[inliers],None,_allow_rim=False)
                if refined['fit_status']=='candidate_pass_review_visual':
                    center=np.asarray(refined['center_mm']);axis=np.asarray(refined['axis'])
                    # Preserve the whole contact region's axial midpoint.
                    refined['center_mm']=(center+np.dot(anchor-center,axis)*axis).tolist()
                    refined.update(fit_region='dominant_circular_band_excluding_contact_rim',
                                   cylindrical_band_fraction=float(inliers.mean()),
                                   full_surface_p90_radial_residual_mm=best['p90_radial_residual_mm'],
                                   excluded_rim_nodes=int((~inliers).sum()),
                                   review_note='Noncylindrical contact rim excluded geometrically; inspect bore overlay before interpretation')
                    return refined
    return best


def prepare_holes(mesh,contacts,roles,profile,factor,seed_file=None,diagnostic_path=None):
    from export_plate_and_axes import get_plate_contact_points
    from fit_hole_axes import fit_two_coaxial_cylinders
    off=mesh._elem_off[:-1];refs=np.asarray(mesh._elem[off+1]);impl=np.flatnonzero((refs==roles['implant'])&(mesh.etype==187))
    candidate_ids=[real for real,row in contacts.items() if row['contact']=={roles['implant']}
                   and len(row['target'])==1 and next(iter(row['target'])) in roles['screws']]
    if not candidate_ids:raise ValueError('No implant-side screw contact surfaces: supply explicit holes with verified center_mm and axis')
    surfaces=get_plate_contact_points(mesh,impl,[[real] for real in candidate_ids],factor)
    candidates=[];all_fits=[]
    for i,real in enumerate(candidate_ids,1):
        xyz,normals,count=surfaces[i]
        if profile['implant_kind']=='nail':
            fit=single_cylinder(xyz,normals)
            all_fits.append({**fit,'real_id':real,'number_contact_faces':count})
            if fit['fit_status']!='candidate_pass_review_visual':continue
        else:
            fit=fit_two_coaxial_cylinders(xyz,normals)
        candidates.append({**fit,'real_id':real,'number_contact_faces':count})
    if diagnostic_path:write_json(diagnostic_path,all_fits if profile['implant_kind']=='nail' else candidates)
    expected=profile['hole_ids']
    if len(candidates)!=len(expected):
        raise ValueError(f'Found {len(candidates)} acceptable implant screw-hole regions, expected {len(expected)}. '
                         'Use explicit verified hole centers/axes; non-round nail slots must be excluded.')
    candidates.sort(key=lambda c:c['center_mm'][2],reverse=True)
    seeds=json.loads(Path(seed_file).read_text(encoding='utf-8'))['holes'] if seed_file and Path(seed_file).is_file() else []
    if seeds and profile['implant_kind']=='plate':
        # The user states plate-hole positions are shared. Keep the established
        # ROI axial position while validating it against the new contact mesh.
        for hole,candidate in zip(sorted(seeds,key=lambda h:h['id']),candidates):
            delta=np.asarray(hole['center_mm'])-candidate['center_mm'];axis=np.asarray(candidate['axis'])
            if np.linalg.norm(delta-np.dot(delta,axis)*axis)>.5 or abs(np.dot(hole['axis'],axis))<.98:
                raise ValueError('New plate hole axis does not match the shared plate reference; inspect registration')
            candidate['center_mm']=hole['center_mm'];candidate['axis']=hole['axis']
    holes=[]
    for hole_id,candidate in zip(expected,candidates):
        if candidate['fit_status']!='candidate_pass_review_visual':raise ValueError(f'Hole {hole_id}: axis fit needs investigation')
        holes.append({'id':hole_id,'center_mm':candidate['center_mm'],'axis':candidate['axis'],
                      'diameter_mm':profile['roi']['diameter_mm'],'height_mm':profile['roi']['height_mm'],
                      'fit_status':candidate['fit_status'],'reference_contact_pair':[candidate['real_id']]})
    labels=[]
    if profile['implant_kind']=='nail':
        labels=label_nail_holes(holes,all_fits)
    return {'hole_labels':labels,'holes':holes,'fit_diagnostics':[{**c,'id':i} for i,c in zip(expected,candidates)],
            'default_diameter_mm':profile['roi']['diameter_mm'],'default_height_mm':profile['roi']['height_mm'],
            'default_axis':[0,0,1],'review_approved':True,
            'approval_mode':'AUTOMATIC_GEOMETRY_CHECK_NOT_HUMAN_APPROVAL',
            'method':'single-radius round-bore fit' if profile['implant_kind']=='nail' else 'v13 coaxial plate-hole fit with shared reference axes',
            'warning':'Check actual geometry overlays before interpretation; only round nail bores 2 and 3 are averaged; oval holes 1 and 4 are labelled only.'}


def label_nail_holes(holes,diagnostics):
    """Label round bores 2/3 and excluded oval regions 1/4 by anatomy."""
    labels=[{'id':h['id'],'shape':'round','averaged':True,'center_mm':h['center_mm'],
             'real_id':h['reference_contact_pair'][0]} for h in holes]
    excluded=[f for f in diagnostics if f.get('fit_status')!='candidate_pass_review_visual']
    excluded.sort(key=lambda f:f['center_mm'][2],reverse=True)
    if len(excluded)!=2:
        raise ValueError('Nail numbering requires exactly two verified round bores and two excluded oval contact regions')
    labels.extend({'id':i,'shape':'oval','averaged':False,'center_mm':f['center_mm'],
                   'real_id':f['real_id'],'note':'Noncircular fit rejected; label only, no cylindrical average'} for i,f in zip((1,4),excluded))
    return sorted(labels,key=lambda row:row['id'])
