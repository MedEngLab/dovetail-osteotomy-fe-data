"""V12 read-only geometry preview: two osteotomy contact sides and three section planes.

No load-dependent quantity is used to choose sections. A's approved global-Z
positions are applied unchanged to B–D. The preview is still produced on every run, but the old approval stop has been bypassed so the workflow can execute end-to-end in a fresh folder without manual editing.
The default symmetric host-plane offset is 120 mm from the graft midshaft.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)

import csv, hashlib, json
from pathlib import Path
import numpy as np

INTERFACE_NAMES=('proximal','distal')
SECTION_NAMES=('proximal_host','graft_midshaft','distal_host')


def screw_free(z, intervals, clearance):
    a=np.asarray(intervals,float).reshape(-1,2)
    if not len(a):return True
    return not bool(np.any((z>=a[:,0]-clearance)&(z<=a[:,1]+clearance)))


def section_plan(surfaces, bodies, screws, *, length_factor=1.0, clearance=3., distance_mm=None):
    """Graft midpoint and equal offsets into anatomically designated host bodies.

    The reference is fixed at the geometric mid-Z of the graft, not moved to
    obtain favorable stresses or evade screw bodies. Invalid cuts are rejected.
    """
    graftz=np.asarray(bodies[GRAFT_REF]['nodes_xyz_mm'])[:,2]
    midpoint=float((np.min(graftz)+np.max(graftz))/2)
    proximal_z=float(np.mean(np.asarray(bodies[PROXIMAL_REF]['nodes_xyz_mm'])[:,2]))
    distal_z=float(np.mean(np.asarray(bodies[DISTAL_REF]['nodes_xyz_mm'])[:,2]))
    sign=1. if proximal_z>midpoint else -1.
    if (proximal_z-midpoint)*(distal_z-midpoint)>=0:
        raise ValueError('Proximal/distal host centroids do not lie on opposite sides of graft midpoint')
    prox_face=np.asarray(surfaces['proximal']['host']['coords_mm'])[:,2]
    dist_face=np.asarray(surfaces['distal']['host']['coords_mm'])[:,2]
    # Each host cut must clear all host-graft contact face geometry plus a 2 mm margin.
    needed=max(np.max(sign*(prox_face-midpoint)),np.max(-sign*(dist_face-midpoint)))+2.0
    zmin1,zmax1=np.min(bodies[PROXIMAL_REF]['nodes_xyz_mm'][:,2]),np.max(bodies[PROXIMAL_REF]['nodes_xyz_mm'][:,2])
    zmin2,zmax2=np.min(bodies[DISTAL_REF]['nodes_xyz_mm'][:,2]),np.max(bodies[DISTAL_REF]['nodes_xyz_mm'][:,2])
    def valid(d):
        if d<=0:return False
        zp=midpoint+sign*d;zd=midpoint-sign*d
        return (d>=needed and zmin1+1<zp<zmax1-1 and zmin2+1<zd<zmax2-1 and
                screw_free(zp,screws,clearance) and screw_free(zd,screws,clearance))
    if distance_mm is None:
        # Automatically propose the earliest screw-free pair. Save for approval.
        options=np.arange(max(needed,1.),max(needed,1.)+190.1,1.0)
        good=next((float(d) for d in options if valid(float(d))),None)
        distance_mm=good if good is not None else float(np.ceil(needed))
    distance_mm=float(distance_mm)
    cuts=[{'name':'proximal_host','z_mm':midpoint+sign*distance_mm},
          {'name':'graft_midshaft','z_mm':midpoint},
          {'name':'distal_host','z_mm':midpoint-sign*distance_mm}]
    flags=[]
    if not screw_free(midpoint,screws,clearance):flags.append('GRAFT_MIDSHAFT_INTERSECTS_SCREW_ENVELOPE')
    if not valid(distance_mm):flags.append('HOST_PLANES_NOT_BOTH_IN_SCREW_FREE_HOST_REGIONS')
    if not zmin1 < cuts[0]['z_mm'] < zmax1:flags.append('PROXIMAL_HOST_PLANE_OUTSIDE_HOST')
    if not zmin2 < cuts[2]['z_mm'] < zmax2:flags.append('DISTAL_HOST_PLANE_OUTSIDE_HOST')
    for cut in cuts:cut['screw_clearance_mm']=float(clearance)
    return cuts,flags,dict(graft_midpoint_global_z_mm=midpoint,
                            symmetric_distance_mm=distance_mm,
                            proximal_host_direction_global_z=sign,
                            required_minimum_host_offset_mm=float(needed),
                            axial_axis=[0,0,1])


def csv_write(path,rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def _patch_mesh(surface):
    import pyvista as pv
    xyz=np.asarray(surface['tri_coords_mm'],float)
    n=len(xyz)
    cells=np.column_stack((np.full(n,6,dtype=np.int64),np.arange(n*6).reshape(-1,6))).ravel()
    return pv.UnstructuredGrid(cells,np.full(n,pv.CellType.QUADRATIC_TRIANGLE,dtype=np.uint8),xyz.reshape(-1,3))


def _images(reference_plate, surfaces, bodies, cuts, out):
    """True plate/CONTA174 geometry + sampled SOLID187 bone/graft nodes.

    Cloud points provide nonfictitious geometric context without constructing
    multi-million-tet full-body VTK grids. Face meshes are actual ANSYS contacts.
    """
    import pyvista as pv
    pv.global_theme.font.family='arial'
    plate=pv.read(str(reference_plate))
    cloudcolors={PROXIMAL_REF:'#b7b6a9',DISTAL_REF:'#b7b6a9',GRAFT_REF:'#e8cba5'}
    for kind in ('sections','contacts'):
        p=pv.Plotter(off_screen=True,window_size=(1750,1280))
        p.set_background('white')
        p.add_mesh(plate,color='#909fac',opacity=.23)
        for key in BONE_REFS:
            xyz=np.asarray(bodies[key]['nodes_xyz_mm'],float)
            step=max(1,int(np.ceil(len(xyz)/18000)))
            p.add_mesh(pv.PolyData(xyz[::step]),color=cloudcolors[key],point_size=2.2,
                       render_points_as_spheres=False,opacity=.24)
        for name,color in [('proximal','#c83d23'),('distal','#1d78a3')]:
            for side in ('host','graft'):
                mesh=_patch_mesh(surfaces[name][side])
                p.add_mesh(mesh,color=color,opacity=1. if side=='host' else .45,
                           show_edges=True,line_width=.4)
        y_low=float(min(plate.bounds[2],*(np.min(b['nodes_xyz_mm'][:,1]) for b in bodies.values())))
        y_high=float(max(plate.bounds[3],*(np.max(b['nodes_xyz_mm'][:,1]) for b in bodies.values())))
        x_min=float(min(plate.bounds[0],*(np.min(b['nodes_xyz_mm'][:,0]) for b in bodies.values())))
        x_max=float(max(plate.bounds[1],*(np.max(b['nodes_xyz_mm'][:,0]) for b in bodies.values())))
        if kind=='sections':
            for cut,color in zip(cuts,('#b24e1c','#b45baf','#2f729f')):
                center=((x_min+x_max)/2,(y_low+y_high)/2,cut['z_mm'])
                plane=pv.Plane(center=center,direction=(0,0,1),
                               i_size=(x_max-x_min)*1.07,j_size=(y_high-y_low)*1.07)
                p.add_mesh(plane,color=color,opacity=.31,show_edges=True)
                pt=np.array([x_max+4,y_high+20,cut['z_mm']]);end=np.array(center)
                p.add_lines(np.array([pt,end]),color=color,width=1.5)
                p.add_point_labels(pt[None,:],[f"{cut['name']}  Z={cut['z_mm']:.1f} mm"],
                                   font_family='arial',font_size=17,point_size=0,
                                   shape=None,text_color=color,always_visible=True)
            text='SECTION GEOMETRY REVIEW | Global-Z normal | approve only if screw-free'
        else:
            for name,color in [('proximal','#c83d23'),('distal','#1d78a3')]:
                pt=np.mean(surfaces[name]['host']['coords_mm'],axis=0)
                label=np.array([x_max+4,y_high+20,pt[2]])
                p.add_lines(np.array([pt,label]),color=color,width=2)
                p.add_point_labels(label[None,:],[f'{name.upper()} HOST–GRAFT INTERFACE'],
                                   font_family='arial',font_size=17,point_size=0,
                                   shape=None,text_color=color,always_visible=True)
            text='CONTACT GEOMETRY REVIEW | Actual host and graft CONTA174 faces'
        p.add_axes()
        p.add_text(text,position='upper_left',font_size=16,font='arial',color='black')
        p.view_isometric();p.reset_camera();p.screenshot(str(out/f'v11_{kind}_isometric.png'));p.close()
    # Enlarged interface patches make it possible to verify the correct local
    # contact faces and understand which side contributes to the integration.
    for name,color in (('proximal','#c83d23'),('distal','#1d78a3')):
        p=pv.Plotter(off_screen=True,window_size=(1450,1100))
        p.set_background('white')
        host=_patch_mesh(surfaces[name]['host'])
        graft=_patch_mesh(surfaces[name]['graft'])
        p.add_mesh(graft,color='#979797',opacity=.30,show_edges=True)
        p.add_mesh(host,color=color,opacity=.93,show_edges=True)
        p.add_axes()
        p.add_text(f'{name.upper()} interface | Physical side RC={surfaces[name]["physical_real_constant"]}',
                   font='arial',font_size=16,position='upper_left',color='black')
        p.view_isometric();p.reset_camera();p.screenshot(str(out/f'v11_contact_{name}_closeup.png'));p.close()


def preview(studies='load_cases/torsion/studies',config_path='config/load_sharing_geometry_v11.json',
            *,distance_mm=None,clearance_mm=3.0):
    """Regenerate previews and return geometry for downstream use.

    V12 bypasses the manual acceptance gate but still writes the same visual
    review figures and CSV files so the user can check the chosen interfaces
    and cross-sectional planes.
    """
    from ansys.mapdl import reader
    from interface_micromotion import body_node_lists,contact_surface,DEFAULT_INTERFACE_PAIRS
    from loadshare_sections import screw_intervals
    root=Path(studies);folder=root/'A';rstpath=folder/'file.rst'
    meta=json.loads((folder/'plate_results.metadata.json').read_text(encoding='utf-8'))
    factor=1000. if meta['input_length_unit']=='m' else 1.
    r=reader.read_binary(str(rstpath),read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
    mesh=r.mesh;off=mesh._elem_off[:-1]
    body=body_node_lists(mesh,off)
    surfaces={}
    for name,pair in DEFAULT_INTERFACE_PAIRS.items():
        found=[contact_surface(mesh,off,real,body,factor) for real in pair['real_constant_ids']]
        host=[s for s in found if s['body_ref']==pair['host_body_ref']]
        graft=[s for s in found if s['body_ref']==pair['graft_body_ref']]
        if len(host)!=1 or len(graft)!=1:raise ValueError(f'{name}: exactly one host/graft contact side required')
        chosen=selected_contact_ids('A')[name]
        if chosen not in [s['real_id'] for s in found]:raise ValueError(f'{name}: physical contact side {chosen} unavailable')
        surfaces[name]={'host':host[0],'graft':graft[0],'physical_real_constant':chosen}
    for k in BONE_REFS:
        from interface_micromotion import lookup
        body[k]['nodes_xyz_mm']=lookup(mesh.nnum,mesh.nodes,body[k]['nodes'])*factor
    screw=screw_intervals(mesh,off,factor)
    path=Path(config_path);path.parent.mkdir(parents=True,exist_ok=True)
    old=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if distance_mm is None and old.get('symmetric_distance_mm') is not None:
        distance_mm=old['symmetric_distance_mm']
    cuts,flags,info=section_plan(surfaces,body,screw,length_factor=factor,
                                 clearance=clearance_mm,distance_mm=distance_mm)
    rststat=rstpath.stat()
    datpath=folder/'ds.dat'
    datstat=datpath.stat() if datpath.exists() else None
    # One fixed global reference origin for all A-D torque resultants. This
    # prevents the centroid estimate from drifting with interface mesh density.
    origin_mm=np.mean([np.mean(surfaces[name]['host']['coords_mm'],axis=0)
                       for name in INTERFACE_NAMES],axis=0)
    manifest=dict(
        signature_source={'rst_size':rststat.st_size,'rst_mtime_ns':rststat.st_mtime_ns,
                          'ds_size':None if datstat is None else datstat.st_size,
                          'ds_mtime_ns':None if datstat is None else datstat.st_mtime_ns},
        origin_global_mm=[float(x) for x in origin_mm],
        contact_pair_ids={j:{s:int(surfaces[j][s]['real_id']) for s in ('host','graft')}
                          for j in INTERFACE_NAMES},
        interface_z_ranges_mm={j:[float(np.min(surfaces[j]['host']['coords_mm'][:,2])),
                                 float(np.max(surfaces[j]['host']['coords_mm'][:,2]))]
                               for j in INTERFACE_NAMES},
        physical_contact_side=selected_contact_ids('A'), physical_contact_side_by_mesh={case:selected_contact_ids(case) for case in CASES},
        cut_positions=[{'name':c['name'],'z_mm':round(c['z_mm'],7)} for c in cuts],
        screw_clearance_mm=float(clearance_mm),
    )
    sig=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    same=sig==old.get('geometry_signature')
    out=folder/'geometry_review_v11';out.mkdir(parents=True,exist_ok=True)
    _images(folder/'plate_results.vtu',surfaces,body,cuts,out)
    from publication_views import write_midshaft_geometry
    write_midshaft_geometry(folder/'plate_results.vtu',surfaces,body,cuts,out)
    csv_write(out/'cross_section_positions.csv',[{**c,'symmetric_offset_mm':info['symmetric_distance_mm'],
                 'clearance_ok':screw_free(c['z_mm'],screw,clearance_mm)} for c in cuts])
    csv_write(out/'contact_interface_selection.csv',[
        {'junction':name,'side':side,'real_constant':s['real_id'],'body_ref':s['body_ref'],
         'face_count':len(s['element_ids']),'unique_nodes':len(s['node_ids']),
         'zmin_mm':float(np.min(s['coords_mm'][:,2])),'zmax_mm':float(np.max(s['coords_mm'][:,2]))}
        for name in INTERFACE_NAMES for side,s in ((ss,surfaces[name][ss]) for ss in ('host','graft'))])
    # V12: manual approval is no longer a precondition. Keep the historical
    # JSON approval fields as false unless a user explicitly set them; their
    # values are therefore not misrepresented as a human geometry inspection.
    # All preview figures and integrity flags are still produced. A geometric
    # failure (e.g. a host cut intersecting screws) remains a *hard* failure.
    data={**info,'cuts':cuts,'origin_global_mm':[float(x) for x in origin_mm],
          'contact_regions_approved':bool(old.get('contact_regions_approved',False)) if same else False,
          'cross_sections_approved':bool(old.get('cross_sections_approved',False)) if same else False,
          'approval_mode_v12':'AUTO_CONTINUE_WITH_PREVIEW_NOT_HUMAN_APPROVAL',
          'geometry_signature':sig,'geometry_flags':flags,'signature_sources':manifest,
          'reference_model':'A','applies_to_models':['A','B','C','D'],
          'method':refinement_text('fixed global-Z sections; same positions and same contact-pair selection for A–D; no stress-based placement')}
    path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    approved=not flags  # geometric validity, NOT a record of manual approval
    pending=root/'load_sharing'/'V11_GEOMETRY_APPROVAL_PENDING.txt'
    pending.unlink(missing_ok=True)
    note=root/'load_sharing'/'V12_GEOMETRY_PREVIEW_REVIEW_RECOMMENDED.txt'
    note.parent.mkdir(parents=True,exist_ok=True)
    note.write_text('V12: manual approval is bypassed. Review generated figures, '
                    'contact selection, cross-sectional positions, and quality '
                    'flags before using results in the manuscript.\n',encoding='utf-8')
    print(f'v12 geometry preview: {out} | symmetric host offset={info["symmetric_distance_mm"]:.2f} mm')
    if flags:
        print('V12 GEOMETRY VALIDATION FAILED: '+'; '.join(flags),flush=True)
    else:
        print('V12: contact and section previews written; no manual approval required.',flush=True)
    del r
    return approved,cuts,data


def verify_cut_positions(cuts, mesh, off, factor, clearance, specimen_z, bodies=None):
    """Ensure reference A's fixed global-Z planes are screw-free in every study."""
    from loadshare_sections import screw_intervals
    screws=screw_intervals(mesh,off,factor)
    for c in cuts:
        z=float(c['z_mm'])
        if not (specimen_z[0]+1<z<specimen_z[1]-1):
            raise ValueError(f'{c["name"]}: section Z={z:.2f} mm lies outside current specimen')
        if not screw_free(z,screws,clearance):
            raise ValueError(f'{c["name"]}: approved cut intersects screw geometry in this model; '
                             'cannot silently shift it for load-sharing comparison')
    if bodies:
        from interface_micromotion import lookup
        for name,body_ref in (('proximal_host',PROXIMAL_REF),('graft_midshaft',GRAFT_REF),('distal_host',DISTAL_REF)):
            z=float(next(c['z_mm'] for c in cuts if c['name']==name))
            xyz=lookup(mesh.nnum,mesh.nodes,bodies[body_ref]['nodes'])*factor
            if not (np.min(xyz[:,2])+1 < z < np.max(xyz[:,2])-1):
                raise ValueError(f'{name}: approved section at {z:.2f} mm does not pass through expected body {body_ref}')
    return True


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--studies',default='load_cases/torsion/studies');p.add_argument('--config',default='config/load_sharing_geometry_v11.json')
    p.add_argument('--distance-mm',type=float,default=None);p.add_argument('--screw-clearance-mm',type=float,default=3.)
    a=p.parse_args();ok,_,_=preview(a.studies,a.config,distance_mm=a.distance_mm,clearance_mm=a.screw_clearance_mm)
    raise SystemExit(0 if ok else 2)
