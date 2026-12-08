"""Additional true-surface views. Numerical samples and original PNGs are retained.

Display triangles split each native six-node face into four triangles. Scalar
colours interpolate linearly between its original corner/midside samples; no
new micromotion extrema or pressure resultants are calculated from the display.
"""
from pathlib import Path
import json,shutil
import numpy as np

_SPLIT=np.array([[0,3,5],[3,1,4],[5,4,2],[3,4,5]])


def surface_mesh(xyz,values=None):
    import pyvista as pv
    xyz=np.asarray(xyz,float)
    if xyz.ndim!=3 or xyz.shape[1:]!=(6,3):raise ValueError('Expected native six-node face coordinates')
    index=(np.arange(len(xyz))[:,None,None]*6+_SPLIT[None,:,:]).reshape(-1,3)
    mesh=pv.PolyData(xyz.reshape(-1,3),np.column_stack([np.full(len(index),3),index]).ravel())
    if values is not None:
        values=np.asarray(values,float)
        if values.shape!=(len(xyz),6) or not np.isfinite(values).all():raise ValueError('Display samples must be finite at all six face nodes')
        mesh.point_data['value']=values.ravel()
    return mesh


def normal_direction(xyz):
    points=np.asarray(xyz,float).reshape(-1,3)
    _,_,vt=np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
    n=vt[-1]
    # Deterministic outward viewing direction; this is the mean-plane camera,
    # never a replacement for the local normals in the numerical calculation.
    if n[np.argmax(np.abs(n))]<0:n=-n
    return n


def _render(mesh,path,title,*,mode='isometric',normal=None,scalar=False,clim=None,cmap='viridis',bar='',background_mesh=None,footer=''):
    from figure_presentation import render_surface
    xyz=np.asarray(mesh.points).reshape(-1,6,3)
    values=np.asarray(mesh.point_data['value']).reshape(-1,6) if scalar else None
    metric=('positive' if 'proxy' in bar.lower() else 'pressure' if 'pressure' in bar.lower() else
            'normal' if 'normal' in bar.lower() else 'tangent') if scalar else None
    background=np.asarray(background_mesh.points).reshape(-1,6,3) if background_mesh is not None else None
    render_surface(xyz,path,title,mode,values,metric,background)



def write_micromotion_views(model,interfaces,out,settings):
    dovetail=settings['osteotomy']=='dovetail'
    if not dovetail and model!='A':return []
    out=Path(out);files=[]
    normal_max=max(float(np.max(np.abs(d['normal_mm']))) for d in interfaces.values())
    tangent_max=max(float(np.max(d['tangent_mm'])) for d in interfaces.values())
    for name,d in interfaces.items():
        host=d['host'];nodes=np.asarray(d['host_node_ids']);order=np.argsort(nodes)
        nodes=nodes[order];tri=np.asarray(host['tri_nodes']);positions=np.searchsorted(nodes,tri)
        safe=np.minimum(positions,len(nodes)-1)
        valid=((positions<len(nodes))&(nodes[safe]==tri)).all(axis=1)
        if not valid.any():raise ValueError('No fully paired native face for a surface display')
        xyz=np.asarray(host['tri_coords_mm'])[valid];positions=positions[valid]
        n=normal_direction(xyz)
        modes=('isometric','normal') if dovetail else ('normal',)
        if dovetail:
            geometry=surface_mesh(xyz)
            graft=surface_mesh(d['graft']['tri_coords_mm'])
            for mode in modes:
                path=out/f'interface_geometry_{name}_{mode}.png'
                _render(geometry,path,f'{settings["name"]} {model} | {name.capitalize()} interface',mode=mode,normal=n,background_mesh=graft,
                        footer='Original host/graft CONTA174 geometry. Normal view is normal to the mean reference plane.')
                files.append(path.name)
        for key,prefix,label,clim,cmap in (
            ('normal_mm','normal_opening_increment','Signed normal increment (mm)',(-max(normal_max,1e-12),max(normal_max,1e-12)),'coolwarm'),
            ('tangent_mm','tangential_displacement_increment','Tangential increment (mm)',(0,max(tangent_max,1e-12)),'viridis')):
            values=np.asarray(d[key])[order][positions]
            mesh=surface_mesh(xyz,values)
            for mode in modes:
                suffix=f'{name}_{mode}' if dovetail else f'surface_{name}'
                path=out/f'{prefix}_{suffix}.png'
                _render(mesh,path,f'{settings["name"]} {model} | {name.capitalize()} | {label}',mode=mode,normal=n,scalar=True,clim=clim,cmap=cmap,bar=label,
                    footer=f'Visual interpolation of original paired nodal samples; numerical extrema unchanged. Pairing coverage {d["coverage"]:.2%}.')
                files.append(path.name)
    # Keep a convenient two-junction companion beside each original A PNG.
    if not dovetail:
        import matplotlib.pyplot as plt
        for prefix in ('normal_opening_increment','tangential_displacement_increment'):
            fig,axes=plt.subplots(1,2,figsize=(14,7))
            for ax,name in zip(axes,('proximal','distal')):
                ax.imshow(plt.imread(out/f'{prefix}_surface_{name}.png'));ax.axis('off')
            fig.tight_layout();path=out/f'{prefix}_surface.png';fig.savefig(path,dpi=300);plt.close(fig);files.append(path.name)
    (out/'additional_surface_views.json').write_text(json.dumps({'files':files,'display_only':True,'original_samples_and_extrema_unchanged':True,
        'surface':'four triangles per native tri6 face; all original corner/midside sample values retained',
        'unpaired_faces':'faces containing any unpaired node omitted; numerical pairing coverage retained'},indent=2)+'\n',encoding='utf-8')
    return files


def write_midshaft_geometry(implant_file,surfaces,bodies,cuts,out):
    import pyvista as pv
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cut=next(c for c in cuts if c['name']=='graft_midshaft')
    implant=pv.read(implant_file)
    p=pv.Plotter(off_screen=True,window_size=(1600,1250));p.set_background('white')
    p.add_mesh(implant,color='#8c9eae',opacity=.65)
    allxyz=[]
    for body in bodies.values():
        if 'nodes_xyz_mm' not in body:continue
        xyz=np.asarray(body['nodes_xyz_mm']);allxyz.append(xyz)
        p.add_mesh(pv.PolyData(xyz[::max(1,int(np.ceil(len(xyz)/18000)))]),color='#d9cba7',opacity=.2,point_size=2)
    xyz=np.vstack(allxyz) if allxyz else np.asarray(implant.points)
    bounds=np.vstack([xyz.min(axis=0),xyz.max(axis=0)])
    center=np.r_[bounds.mean(axis=0)[:2],cut['z_mm']]
    plane=pv.Plane(center=center,direction=(0,0,1),i_size=np.ptp(xyz[:,0])*1.07,j_size=np.ptp(xyz[:,1])*1.07)
    p.add_mesh(plane,color='#a9419d',opacity=.45,show_edges=True)
    p.add_axes();p.add_text(f'Graft midshaft section only | Z={cut["z_mm"]:.2f} mm',font_size=15,position='upper_left',color='black')
    from figure_style import camera
    camera(p);p.camera.zoom(.9)
    target=out/'V11_section_isometric.png';p.screenshot(str(target));p.close()
    from figure_style import stamp_png
    stamp_png(target)
    shutil.copy2(target,out/'v11_graft_midshaft_section_isometric.png')
    return target


def write_nail_numbering(mesh,config,out):
    import pyvista as pv
    labels=config.get('hole_labels',[])
    if not labels:return
    p=pv.Plotter(off_screen=True,window_size=(1500,1300));p.set_background('white')
    p.add_mesh(mesh,color='#b5c1cc',opacity=.8)
    points=[];text=[]
    for label in labels:
        center=np.asarray(label['center_mm']);position=center.copy();position[1]=mesh.bounds[3]+25
        p.add_lines(np.asarray([center,position]),color='#444444',width=1.5)
        points.append(position);text.append(f'{label["id"]} ({label["shape"]})')
    p.add_point_labels(np.asarray(points),text,font_size=17,point_size=0,shape=None,text_color='black',always_visible=True)
    for h in config['holes']:
        cylinder=pv.Cylinder(center=h['center_mm'],direction=h['axis'],radius=h['diameter_mm']/2,height=h['height_mm'])
        p.add_mesh(cylinder,color='#bd3b29',style='wireframe',line_width=2)
    center=np.asarray(mesh.center);p.camera_position=[center+[mesh.length*3,0,0],center,(0,0,1)]
    p.enable_parallel_projection();p.add_axes();p.reset_camera();p.camera.zoom(.85)
    p.add_text('Nail hole numbering | Round holes 2 and 3 averaged; oval holes 1 and 4 labelled only',font_size=13,color='black',position='upper_left')
    target=Path(out)/'nail_hole_numbering.png'
    p.screenshot(str(target));p.close()
    from figure_style import stamp_png
    stamp_png(target)


def write_contact_views(model,surfaces,maps,out,settings,rst,mesh,k1,factor,stress_factor,displacements):
    from interface_micromotion import lookup
    from loadshare_contact import read_ect
    out=Path(out);display={};header=rst._element_solution_header(k1)
    for name,parts in surfaces.items():
        state=maps.get(name,{}).get('state')
        if not state:continue
        side=parts['selected'];tri=np.asarray(side['tri_nodes'])
        nodes,u=displacements[k1]
        xyz=lookup(mesh.nnum,mesh.nodes,tri)*factor+lookup(nodes,u,tri)
        ids=np.flatnonzero((np.asarray(mesh.etype)==174)&(np.asarray(mesh.elem_real_constant)==side['real_id']))
        if len(ids)!=len(tri):raise ValueError('Contact display element order/count mismatch')
        p3=np.zeros((len(ids),3)) # User-requested display zero; numerical ECT recovery is unchanged.
        if state['status']=='CND_CONFIRMED_INACTIVE_ECT_MISSING':p3[:]=0.
        else:
            for j,idx in enumerate(ids):
                record=read_ect(rst,k1,int(idx),header=header)
                if record is not None:
                    pressure=record['pressure_native']*stress_factor
                    if (pressure< -1e-8).any():raise ValueError('Negative recorded contact pressure')
                    p3[j]=np.maximum(pressure,0)
        valid=np.isfinite(p3).all(axis=1)
        display[name]=(side,xyz,p3,valid,state)
    upper=max([float(np.nanmax(v[2])) for v in display.values() if v[3].any()] or [1.])
    files=[]
    for name,(side,xyz,p3,valid,state) in display.items():
        if not valid.any():continue
        p3=p3[valid];six=np.column_stack([p3,(p3[:,0]+p3[:,1])/2,(p3[:,1]+p3[:,2])/2,(p3[:,2]+p3[:,0])/2])
        n=normal_direction(xyz)
        area=state.get('cnd_contact_area_mm2');nominal=state.get('nominal_quadrature_area_mm2')
        areas=f'Nominal {nominal:.2f} mm² | active CND '+('unavailable' if area is None else f'{area:.2f} mm²')
        # Only missing faces need a grey background. Drawing coincident grey
        # and coloured versions of every valid face can cause depth fighting.
        background=surface_mesh(xyz[~valid]) if (~valid).any() else None
        for positive,prefix in ((False,'final_interface_contact_pressure_map'),(True,'final_pressure_positive_contact_map')):
            values=(np.repeat((p3.max(axis=1)>0)[:,None],6,axis=1).astype(float) if positive else six)
            colored=surface_mesh(xyz[valid],values)
            for mode in ('isometric','normal'):
                path=out/f'{prefix}_{name}_{mode}.png'
                _render(colored,path,f'{settings["name"]} | {name.capitalize()}',mode=mode,normal=n,scalar=True,
                    clim=(0,1) if positive else (0,max(upper,1e-12)),cmap=['#d3d3d3','#236c99'] if positive else 'viridis',
                    bar='Positive face proxy' if positive else 'Normal pressure (MPa)',background_mesh=background,
                    footer=('Whole-face positive-pressure proxy; actual contact area is from CND. ' if positive else 'Linear recorded corner-pressure reconstruction on current six-node geometry. ')+
                        f'{int((~valid).sum())} faces without ECT remain unavailable. Normal camera is normal to the mean interface plane.')
                files.append(path.name)
    (out/'additional_contact_views.json').write_text(json.dumps({'files':files,'force_and_moment_integration_unchanged':True,
        'normal_view':'normal to mean reference interface plane; nonplanar faces have varying local normals'},indent=2)+'\n',encoding='utf-8')
    return files
