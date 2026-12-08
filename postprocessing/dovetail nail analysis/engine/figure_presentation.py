"""Explicit figure-only refresh from native geometry and verified saved results.

The four receiver surfaces are distinct. Graft motion is independently paired
back to the host with the established quadratic displacement interpolation.
Original host samples, resultants, stress fields and quality flags are retained.
Prepared NPZs are display artifacts, never inputs to the analysis pipeline.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys, tempfile
import numpy as np
if __package__:
    from .study_profile import profile_for_load
else:
    from study_profile import profile_for_load
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family':'Arial','font.size':11})

MODELS = ('transverse_plate', 'dovetail_plate', 'transverse_nail', 'dovetail_nail')


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def provenance(folder):
    paths = [folder/'file.rst', folder/'plate_results.metadata.json']
    paths += sorted((folder/'output/interface_micromotion').glob('*_host_projection_micromotion.csv'))
    result = {}
    for path in paths:
        stat = path.stat()
        result[str(path.relative_to(folder))] = {'bytes':stat.st_size, 'mtime_ns':stat.st_mtime_ns}
        if path.suffix != '.rst':
            result[str(path.relative_to(folder))]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def display_pressures(indexes,read_record,stress_factor):
    """Display zero for absent ECT while retaining an explicit provenance mask."""
    pressure=np.zeros((len(indexes),3));missing=np.zeros(len(indexes),bool)
    for j,index in enumerate(indexes):
        record=read_record(int(index))
        if record is None:missing[j]=True;continue
        p=np.asarray(record['pressure_native'])*stress_factor
        if p.shape!=(3,) or not np.isfinite(p).all() or (p< -1e-8).any():
            raise ValueError('Invalid recorded pressure')
        pressure[j]=np.maximum(p,0.)
    return pressure,missing


def prepare_case(root, case, load):
    root = Path(root).resolve()
    profile = profile_for_load(json.loads((root/'analysis_config.json').read_text(encoding='utf-8')),load)
    state = root/'run_state'/load
    runtime = json.loads((state/'runtime.json').read_text(encoding='utf-8')) if (state/'runtime.json').exists() else dict(profile)
    runtime['load_description'] = load.capitalize()
    folder = root/profile['load_cases'][load]['studies']/case
    meta = json.loads((folder/'plate_results.metadata.json').read_text(encoding='utf-8'))
    if meta['export_length_unit'] != 'mm' or meta['export_stress_unit'] != 'MPa':
        raise ValueError('Display requires verified mm/MPa export')
    if abs(meta['time_value']-runtime['final_time'])>1e-6:
        raise ValueError('Stress export time differs from the requested final state')
    if (folder/'plate_results.vtu').stat().st_mtime_ns<(folder/'file.rst').stat().st_mtime_ns:
        raise ValueError('Saved stress export predates the native result')
    fac = 1000. if meta['input_length_unit'] == 'm' else 1.
    sf = 1e-6 if meta['input_stress_unit'] == 'Pa' else 1.
    arrays = {}; report = {'model':profile['name'], 'case':case, 'load_case':load, 'display_only':True,
        'source':provenance(folder), 'surfaces':{}, 'original_numerical_outputs_unchanged':True,
        'missing_ECT_display':'zero pressure by explicit user instruction; unavailable numerical states remain unchanged',
        'graft_motion':'receiver-specific reverse pairing; same reference states, quadratic displacements and local receiver normals; no replacement of original host extrema'}
    with tempfile.TemporaryDirectory(prefix='figure_runtime_') as temporary:
        runtime_path = Path(temporary)/'runtime.json'
        runtime_path.write_text(json.dumps(runtime), encoding='utf-8')
        os.environ['FEMUR_MODEL_RUNTIME'] = str(runtime_path)
        sys.path.insert(0, str(root/'engine'))
        from ansys.mapdl import reader
        from interface_micromotion import body_node_lists, contact_surface, DEFAULT_INTERFACE_PAIRS, lookup, scatter_data, select_time
        from initial_reference import load_translations
        from model_runtime import selected_contact_ids, BONE_REFS
        from loadshare_contact import read_ect
        print(profile['name'], case, load, 'reading native geometry and pressure', flush=True)
        rst = reader.read_binary(folder/'file.rst', read_mesh=True, parse_vtk=False, flag_vtk_parse=False)
        mesh = rst.mesh; offsets = mesh._elem_off[:-1]
        bodies = body_node_lists(mesh, offsets); surfaces = {}
        for junction, pair in DEFAULT_INTERFACE_PAIRS.items():
            sides = [contact_surface(mesh, offsets, rc, bodies, fac) for rc in pair['real_constant_ids']]
            host = next(s for s in sides if s['body_ref'] == pair['host_body_ref'])
            graft = next(s for s in sides if s['body_ref'] == pair['graft_body_ref'])
            surfaces[junction] = {'host':host, 'graft':graft}
        needed = np.unique(np.concatenate([s['node_ids'] for v in surfaces.values() for s in v.values()]))
        k1 = select_time(rst, profile['final_time'], case)
        k0 = -1 if profile.get('reference_state') == 'initial_unloaded' else select_time(rst, profile['preload_time'], case)
        n0,u0,_ = load_translations(rst,k0,fac,required_nodes=needed)
        n1,u1,_ = load_translations(rst,k1,fac,required_nodes=needed)
        header = rst._element_solution_header(k1)
        quality = json.loads((folder/'output/interface_micromotion/micromotion_quality_and_methods.json').read_text(encoding='utf-8'))
        for junction, parts in surfaces.items():
            samples = np.loadtxt(folder/'output/interface_micromotion'/f'{junction}_host_projection_micromotion.csv', delimiter=',', skiprows=1, ndmin=2)
            host_ids = samples[:,0].astype(np.int64)
            np.testing.assert_array_equal(host_ids, samples[:,0])
            np.testing.assert_allclose(lookup(mesh.nnum,mesh.nodes,host_ids)*fac,samples[:,2:5],rtol=0,atol=1e-6)
            motion_host = {'host_node_ids':host_ids, 'normal_mm':samples[:,7], 'tangent_mm':samples[:,8],
                           'coverage':quality['interfaces'][junction]['coverage_fraction']}
            print(profile['name'],case,junction,'pairing graft receiver for additional figures',flush=True)
            motion_graft = scatter_data(case,junction,parts['graft'],parts['host'],bodies,n0,u0,n1,u1,coverage_min=.9)
            for side, motion in (('host',motion_host),('graft',motion_graft)):
                key = f'{junction}_{side}'; surface = parts[side]
                ids = np.asarray(motion['host_node_ids']); order = np.argsort(ids); ids = ids[order]
                tri = surface['tri_nodes']; pos = np.searchsorted(ids,tri); safe = np.minimum(pos,len(ids)-1)
                valid = ((pos<len(ids)) & (ids[safe]==tri)).all(axis=1)
                if not valid.any(): raise ValueError(f'No fully paired face for {key}')
                arrays[key+'_xyz'] = surface['tri_coords_mm']
                arrays[key+'_current_xyz'] = surface['tri_coords_mm'] + lookup(n1,u1,tri)
                arrays[key+'_motion_valid'] = valid
                arrays[key+'_normal'] = np.asarray(motion['normal_mm'])[order][pos[valid]]
                arrays[key+'_tangent'] = np.asarray(motion['tangent_mm'])[order][pos[valid]]
                # Persist original receiver samples separately so display ranges
                # include accepted nodes even if a neighbouring face is omitted.
                arrays[key+'_motion_samples'] = np.column_stack([ids,lookup(mesh.nnum,mesh.nodes,ids)*fac,
                    np.asarray(motion['normal_mm'])[order],np.asarray(motion['tangent_mm'])[order]])
                indexes = np.flatnonzero((np.asarray(mesh.etype)==174) & (np.asarray(mesh.elem_real_constant)==surface['real_id']))
                if len(indexes)!=len(tri): raise ValueError('ECT/geometry element order mismatch')
                pressure,missing=display_pressures(indexes,lambda index:read_ect(rst,k1,index,header=header),sf)
                arrays[key+'_pressure'] = pressure
                arrays[key+'_missing_ect'] = missing
                report['surfaces'][key] = {'real_id':surface['real_id'],'body_ref':surface['body_ref'],
                    'selected_pressure_side':surface['real_id']==selected_contact_ids(case)[junction],
                    'faces':len(tri),'motion_faces':int(valid.sum()),'paired_nodes':len(ids),'coverage':motion['coverage'],
                    'missing_ect_faces':int(missing.sum()),'pressure_recorded_max_MPa':float(pressure.max()),
                    'normal_min_mm':float(np.min(motion['normal_mm'])),'normal_max_mm':float(np.max(motion['normal_mm'])),
                    'tangent_max_mm':float(np.max(motion['tangent_mm']))}
        if case == 'A':
            # Actual external SOLID187 surfaces, not a hull spanning gaps.
            from interface_micromotion import _build_quadratic_tet_grid
            reference = mesh._elem[offsets+1]
            import pyvista as pv
            geo = folder/'output/figure_display_data';geo.mkdir(parents=True,exist_ok=True)
            for ref in BONE_REFS:
                indexes = np.flatnonzero((reference==ref)&(np.asarray(mesh.etype)==187))
                grid = _build_quadratic_tet_grid(mesh,offsets,indexes,fac)
                shell = grid.extract_surface(nonlinear_subdivision=1)
                shell.save(geo/f'body_{ref}_external_surface.vtp')
                report.setdefault('bone_surfaces',[]).append({'body_ref':int(ref),'file':f'body_{ref}_external_surface.vtp'})
                del shell, grid
            report['cuts'] = json.loads((state/'load_sharing_geometry.json').read_text(encoding='utf-8'))['cuts']
    out = folder/'output/figure_display_data';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'surface_fields.npz',**arrays)
    (out/'surface_fields.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(profile['name'],case,'display data prepared',flush=True)
    return out


def update_shared_style(root, folders):
    from figure_style import nice_upper
    import pyvista as pv
    pressure=[];stress=[];normal=0.;tangent=0.;scope=[]
    xy_bounds={name:[np.full(2,np.inf),np.full(2,-np.inf)] for name in ('proximal','distal')}
    for folder in folders:
        report=json.loads((folder/'surface_fields.json').read_text(encoding='utf-8'))
        with np.load(folder/'surface_fields.npz') as data:
            for key in report['surfaces']:
                junction=key.split('_')[0]
                for suffix in ('_xyz','_current_xyz'):
                    points=data[key+suffix].reshape(-1,3)[:,:2]
                    xy_bounds[junction][0]=np.minimum(xy_bounds[junction][0],points.min(axis=0))
                    xy_bounds[junction][1]=np.maximum(xy_bounds[junction][1],points.max(axis=0))
                p=data[key+'_pressure'];pressure.append(p[p>0])
                samples=data[key+'_motion_samples']
                normal=max(normal,float(np.abs(samples[:,4]).max()))
                tangent=max(tangent,float(samples[:,5].max()))
        scope.append({k:report[k] for k in ('model','case','load_case')})
        # All available mesh fields participate; no mesh/model-specific caps.
        mesh=pv.read(folder.parent.parent/'plate_results.vtu')
        s=np.asarray(mesh.cell_data['von_mises_MPa'])
        if not np.isfinite(s).all() or (s<0).any():raise ValueError('Invalid saved stress field')
        stress.append(s[s>0].copy());del mesh
    p=np.concatenate(pressure);s=np.concatenate(stress)
    style={'dpi':300,'pressure_max_MPa':nice_upper(np.percentile(p,95)) if len(p) else 1.,
        'stress_max_MPa':nice_upper(np.percentile(s,99)) if len(s) else 1.,
        'normal_abs_max_mm':nice_upper(normal),'tangent_max_mm':nice_upper(tangent),
        'pressure_recorded_max_MPa':float(p.max()) if len(p) else 0.,
        'stress_recorded_max_MPa':float(s.max()) if len(s) else 0.,
        'pressure_display_rule':'linear 0 to pooled positive corner-pressure 95th percentile rounded up; over-range colours marked',
        'stress_display_rule':'linear MPa scale to pooled positive cell-stress 99th percentile rounded up; square-root colour allocation improves low stresses; over-range colours marked',
        'normal_display_rule':'symmetric full accepted receiver-sample range, rounded up; no clipping',
        'tangent_display_rule':'zero to full accepted receiver-sample range, rounded up; no clipping',
        'scope':scope,'missing_ect':'zero only for figures by user instruction; original numerical missing states retained',
        'coordinates':'global XYZ in mm; normal views rotate the camera only',
        'global_xy_limits_mm':{name:np.column_stack([lo-.05*(hi-lo),hi+.05*(hi-lo)]).tolist() for name,(lo,hi) in xy_bounds.items()},
        'isometric_direction':[1,1,1],'view_up':[0,0,1],'projection':'parallel; matches dovetail nail A orientation'}
    (Path(root)/'figure_style.json').write_text(json.dumps(style,indent=2)+'\n',encoding='utf-8')
    print('Shared display scales', {k:v for k,v in style.items() if k.endswith('_MPa') or k.endswith('_mm')},flush=True)
    return style


def scalar_six(pressure):
    a,b,c=np.asarray(pressure).T
    return np.column_stack([a,b,c,(a+b)/2,(b+c)/2,(c+a)/2])


def render_surface(xyz,path,title,mode,values=None,metric=None,background=None,outline=False):
    import pyvista as pv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize,ListedColormap
    from publication_views import surface_mesh,normal_direction
    from figure_style import camera,settings
    style=settings();mesh=surface_mesh(xyz,values)
    fig=plt.figure(figsize=(8.,7.));ax=fig.add_axes([.025,.055,.84 if metric else .95,.85]);ax.axis('off')
    p=pv.Plotter(off_screen=True,window_size=(1800,1700));p.set_background('white')
    if background is not None:p.add_mesh(surface_mesh(background),color='#a2a2a2',opacity=.15)
    if values is None:p.add_mesh(mesh,color='#bb633c',show_edges=True,line_width=.35)
    else:
        specs={'pressure':((0,style['pressure_max_MPa']),'viridis','Normal pressure (MPa)','max'),
               'positive':((0,1),ListedColormap(['#d3d3d3','#236c99']),'Positive pressure','neither'),
               'normal':((-style['normal_abs_max_mm'],style['normal_abs_max_mm']),'coolwarm','Normal opening increment (mm)','neither'),
               'tangent':((0,style['tangent_max_mm']),'viridis','Tangential increment (mm)','neither')}
        clim,cmap,label,extend=specs[metric]
        p.add_mesh(mesh,scalars='value',clim=clim,cmap=cmap,show_scalar_bar=False,show_edges=outline,line_width=.25,lighting=False)
        cb=fig.colorbar(ScalarMappable(norm=Normalize(*clim),cmap=cmap),cax=fig.add_axes([.89,.18,.025,.62]),extend=extend)
        cb.set_label(label)
        if metric=='positive':cb.set_ticks([0,1]);cb.set_ticklabels(['0','1'])
    p.add_axes(xlabel='Global X',ylabel='Global Y',zlabel='Global Z')
    camera(p,mode,normal_direction(xyz));p.camera.zoom(.83)
    image=p.screenshot(return_img=True);p.close();ax.imshow(image)
    fig.suptitle(title,fontsize=12,y=.975)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=300);plt.close(fig)




def geometry_reviews(folder,data,report):
    import pyvista as pv
    from publication_views import surface_mesh
    from figure_style import camera,stamp_png
    implant=pv.read(folder/'plate_results.vtu');out=folder/'geometry_review_v11';out.mkdir(exist_ok=True)
    bones=[pv.read(folder/'output/figure_display_data'/s['file']) for s in report['bone_surfaces']]
    xyz=np.vstack([b.points for b in bones]);low=xyz.min(axis=0);high=xyz.max(axis=0)
    for kind in ('contacts','sections','graft_midshaft_section'):
        for enhanced in (False,True):
            p=pv.Plotter(off_screen=True,window_size=(2100,1600));p.set_background('white')
            p.add_mesh(implant,color='#909fac',opacity=.23 if not enhanced else .5)
            for bone,body_info in zip(bones,report['bone_surfaces']):
                if enhanced:
                    p.add_mesh(bone,color='#d4c29f',opacity=.12)
                else:
                    color='#e8cba5' if body_info['body_ref']==report['surfaces']['proximal_graft']['body_ref'] else '#b7b6a9'
                    p.add_mesh(pv.PolyData(bone.points[::max(1,int(np.ceil(len(bone.points)/18000)))]),color=color,point_size=2.2,opacity=.24)
            if kind!='graft_midshaft_section':
                for junction,color in (('proximal','#c83d23'),('distal','#1d78a3')):
                    for side in ('host','graft'):
                        p.add_mesh(surface_mesh(data[f'{junction}_{side}_xyz']),color=color,opacity=.9 if side=='host' else .45,show_edges=True,line_width=.4)
            if kind!='contacts':
                cuts=report['cuts'] if kind=='sections' else [c for c in report['cuts'] if c['name']=='graft_midshaft']
                for cut,color in zip(cuts,('#b24e1c','#b45baf','#2f729f') if kind=='sections' else ('#a9419d',)):
                    center=np.r_[(low[:2]+high[:2])/2,cut['z_mm']]
                    plane=pv.Plane(center=center,direction=(0,0,1),i_size=(high[0]-low[0])*1.07,j_size=(high[1]-low[1])*1.07)
                    p.add_mesh(plane,color=color,opacity=.31 if kind=='sections' else .45,show_edges=True)
                    if kind=='sections':
                        label=np.array([high[0]+4,high[1]+20,cut['z_mm']])
                        p.add_lines(np.array([label,center]),color=color,width=1.5)
                        p.add_point_labels(label[None,:],[f'{cut["name"]}  Z={cut["z_mm"]:.1f} mm'],font_family='arial',font_size=17,point_size=0,shape=None,text_color=color,always_visible=True)
                    if enhanced:
                        for body in bones+[implant]:
                            section=body.slice(normal=(0,0,1),origin=center)
                            if section.n_points:p.add_mesh(section,color='#6e165f',line_width=4)
            if kind=='contacts':
                for junction,color in (('proximal','#c83d23'),('distal','#1d78a3')):
                    point=data[junction+'_host_xyz'].reshape(-1,3).mean(axis=0)
                    label=np.array([high[0]+4,high[1]+20,point[2]])
                    p.add_lines(np.array([point,label]),color=color,width=2)
                    p.add_point_labels(label[None,:],[junction.upper()+' HOST–GRAFT INTERFACE'],font_family='arial',font_size=17,point_size=0,shape=None,text_color=color,always_visible=True)
            p.add_axes(xlabel='Global X',ylabel='Global Y',zlabel='Global Z');camera(p)
            if enhanced:
                for body in bones+[implant]:
                    # PyVista's silhouette filter follows this explicit camera.
                    p.add_mesh(body,color='#b8a77e' if body is not implant else '#51687e',opacity=.01,
                               silhouette={'color':'#594e3a' if body is not implant else '#263e53','line_width':2.})
                camera(p)
            title={'contacts':'CONTACT GEOMETRY REVIEW | Actual host and graft CONTA174 faces',
                   'sections':'SECTION GEOMETRY REVIEW | Global-Z normal | approve only if screw-free',
                   'graft_midshaft_section':f'Graft midshaft section only | Z={next(c["z_mm"] for c in report["cuts"] if c["name"]=="graft_midshaft"):.2f} mm'}[kind]
            p.add_text(title,font_size=16,color='black',position='upper_left')
            suffix='_outline' if enhanced else ''
            target=out/f'v11_{kind}_isometric{suffix}.png';p.screenshot(str(target));p.close();stamp_png(target)
            if kind=='contacts':
                import shutil
                shutil.copy2(target,out/f'v11_contact_isometric{suffix}.png')
            if kind=='graft_midshaft_section' and not enhanced:
                import shutil
                shutil.copy2(target,out/'V11_section_isometric.png')
    for key in report['surfaces']:
        junction,side=key.split('_')
        for mode in ('normal','isometric'):
            render_surface(data[key+'_xyz'],out/f'v11_contact_{key}_closeup_{mode}.png',
                f'{report["model"]} | {junction.capitalize()} '+('hostbone' if side=='host' else 'graft')+' interface',mode)
        import shutil
        shutil.copy2(out/f'v11_contact_{key}_closeup_isometric.png',out/f'v11_contact_{key}_closeup.png')
    # Existing two-surface closeups stay intact in content; four individual
    # receiver closeups above are additional, as requested.
    for junction,color in (('proximal','#c83d23'),('distal','#1d78a3')):
        p=pv.Plotter(off_screen=True,window_size=(1750,1350));p.set_background('white')
        p.add_mesh(surface_mesh(data[junction+'_graft_xyz']),color='#979797',opacity=.30,show_edges=True)
        p.add_mesh(surface_mesh(data[junction+'_host_xyz']),color=color,opacity=.93,show_edges=True)
        selected=next(s for k,s in report['surfaces'].items() if k.startswith(junction) and s['selected_pressure_side'])
        p.add_text(f'{junction.upper()} interface | Physical side RC={selected["real_id"]}',font='arial',font_size=16,position='upper_left',color='black')
        p.add_axes(xlabel='Global X',ylabel='Global Y',zlabel='Global Z');camera(p)
        target=out/f'v11_contact_{junction}_closeup.png';p.screenshot(str(target));p.close();stamp_png(target)


def pressure_state(folder,junction):
    rows=read_rows(folder/'output/load_sharing'/f'{junction}_pressure_state_details.csv')
    return max(rows,key=lambda row:float(row['time']))


def area_text(state):
    def value(key):return f'{float(state[key]):.2f} mm²' if state.get(key) else 'unavailable'
    return 'Nominal: '+value('nominal_quadrature_area_mm2')+' | Active (CND): '+value('cnd_contact_area_mm2')


def legacy_global_xy_maps(folder,data,report):
    """Keep the original node/quadrature scatter layouts; use global X/Y."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize,TwoSlopeNorm
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch
    from figure_style import settings
    import shutil
    style=settings();names=('proximal','distal');out=folder/'output/interface_micromotion'
    def limits(ax,junction):
        bounds=style.get('global_xy_limits_mm',{}).get(junction)
        if bounds:
            ax.set_xlim(bounds[0]);ax.set_ylim(bounds[1]);ax.set_adjustable('box')
    for metric,title,prefix in (('normal','Normal opening increment','normal_opening_increment'),
                                ('tangent','Tangential displacement increment','tangential_displacement_increment')):
        norm=TwoSlopeNorm(vmin=-style['normal_abs_max_mm'],vcenter=0,vmax=style['normal_abs_max_mm']) if metric=='normal' else Normalize(0,style['tangent_max_mm'])
        cmap='coolwarm' if metric=='normal' else 'viridis'
        fig,axes=plt.subplots(1,2,figsize=(12.6,5.8),constrained_layout=True)
        for ax,junction in zip(axes,names):
            samples=data[junction+'_host_motion_samples'];xy=samples[:,1:3];values=samples[:,4 if metric=='normal' else 5]
            sc=ax.scatter(xy[:,0],xy[:,1],c=values,s=18,linewidths=0,cmap=cmap,norm=norm,rasterized=True)
            i=int(np.argmax(values));ax.scatter(*xy[i],facecolors='none',edgecolors='black',s=60,lw=1.,zorder=4)
            maximum=max(0.,float(values.max())) if metric=='normal' else float(values.max())
            ax.set(title=f'{junction.capitalize()} junction\nmax = {maximum:.4f} mm | paired {report["surfaces"][junction+"_host"]["coverage"]:.1%}',
                   xlabel='Global X (mm)',ylabel='Global Y (mm)',aspect='equal');ax.grid(alpha=.12);limits(ax,junction)
        fig.colorbar(sc,ax=axes,label=title+' (mm)',fraction=.035,pad=.025)
        fig.suptitle(report['model']+' | Model '+report['case']+' | '+title)
        fig.savefig(out/(prefix+'.png'),dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.8),constrained_layout=True)
    for ax,junction in zip(axes,names):
        for side,alpha in (('host',.75),('graft',.65)):
            xyz=np.unique(data[f'{junction}_{side}_xyz'].reshape(-1,3),axis=0)
            ax.scatter(xyz[:,0],xyz[:,1],s=12,label=side.capitalize()+' surface nodes',alpha=alpha)
        ax.set(title=junction.capitalize()+' host–graft interface | model '+report['case'],xlabel='Global X (mm)',ylabel='Global Y (mm)',aspect='equal')
        ax.grid(alpha=.12);ax.legend(loc='best',fontsize=9);limits(ax,junction)
    fig.suptitle('Original ANSYS quadratic contact-surface node projection | '+report['model'])
    fig.savefig(out/'interface_geometry.png',dpi=300);plt.close(fig)
    # Retain all seven actual geometric quadrature locations per face. This
    # evaluates only display samples, never forces, moments or area integrals.
    from fast_contact import _N,_L
    out=folder/'output/load_sharing';norm=Normalize(0,style['pressure_max_MPa'])
    for positive,base in ((False,'interface_contact_pressure_map'),(True,'pressure_positive_contact_map')):
        fig,axes=plt.subplots(1,2,figsize=(12.,6.2))
        for ax,junction in zip(axes,names):
            key=next(k for k,v in report['surfaces'].items() if k.startswith(junction) and v['selected_pressure_side'])
            xyz=np.einsum('qn,fnj->fqj',np.asarray(_N),data[key+'_current_xyz']).reshape(-1,3)
            pressure=(data[key+'_pressure']@np.asarray(_L).T).ravel()
            if positive:
                ax.scatter(xyz[pressure<=0,0],xyz[pressure<=0,1],s=6,color='#d9d9d9')
                ax.scatter(xyz[pressure>0,0],xyz[pressure>0,1],s=8,color='#236c99')
            else:
                ax.scatter(xyz[:,0],xyz[:,1],c=pressure,norm=norm,cmap='viridis',s=9,rasterized=True)
                fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=ax,label='Normal contact pressure (MPa)',fraction=.05,extend='max')
            ax.set_aspect('equal',adjustable='datalim');ax.set_title(junction.capitalize()+' osteotomy interface',pad=30)
            ax.text(.5,1.015,area_text(pressure_state(folder,junction)),ha='center',va='bottom',fontsize=9,transform=ax.transAxes)
            ax.set(xlabel='Global X (mm)',ylabel='Global Y (mm)');ax.grid(alpha=.15);limits(ax,junction)
        fig.suptitle(report['model']+' | Contact integration: '+('pressure-positive surface projection' if positive else 'normal pressure (global X–Y view)'),y=.98)
        if positive:fig.legend(handles=[Patch(color='#d9d9d9',label='Zero pressure'),Patch(color='#236c99',label='Positive pressure')],loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False,fontsize=10)
        fig.tight_layout(rect=(0,.08 if positive else 0,1,.88))
        path=out/f'final_{base}.png';fig.savefig(path,dpi=300);plt.close(fig)
        for junction in names:shutil.copy2(path,out/f'{junction}_{base}.png')


def render_case(root,case,load,surfaces_only=False):
    root=Path(root).resolve();profile=profile_for_load(json.loads((root/'analysis_config.json').read_text(encoding='utf-8')),load)
    folder=root/profile['load_cases'][load]['studies']/case;prepared=folder/'output/figure_display_data'
    sys.path.insert(0,str(root/'engine'))
    report=json.loads((prepared/'surface_fields.json').read_text(encoding='utf-8'))
    if report['source']!=provenance(folder):raise ValueError('Prepared display inputs no longer match native/saved sources; prepare again')
    micro=folder/'output/interface_micromotion';contact=folder/'output/load_sharing';files=[]
    with np.load(prepared/'surface_fields.npz') as data:
        for key,details in report['surfaces'].items():
            junction,side=key.split('_');title=report['model']+' | '+junction.capitalize()+' '+side
            xyz=data[key+'_xyz'];valid=data[key+'_motion_valid']
            for mode in ('normal','isometric'):
                for metric,prefix in ((None,'interface_geometry'),('normal','normal_opening_increment'),('tangent','tangential_displacement_increment')):
                    path=micro/f'{prefix}_{key}_{mode}.png'
                    render_surface(xyz if metric is None else xyz[valid],path,title+(' | '+('Normal opening' if metric=='normal' else 'Tangential increment') if metric else ' | Interface geometry'),
                                   mode,None if metric is None else data[key+'_'+metric],metric,
                                   background=xyz[~valid] if metric and (~valid).any() else None)
                    files.append(str(path.relative_to(folder)))
                    # Preserve existing junction-only and transverse surface names.
                    if side=='host':
                        import shutil
                        shutil.copy2(path,micro/f'{prefix}_{junction}_{mode}.png')
                        if metric and mode=='normal':shutil.copy2(path,micro/f'{prefix}_surface_{junction}.png')
                if details['selected_pressure_side']:
                    for metric,prefix in (('pressure','final_interface_contact_pressure_map'),('positive','final_pressure_positive_contact_map')):
                        pressure=data[key+'_pressure']
                        values=scalar_six(pressure) if metric=='pressure' else np.repeat((pressure.max(axis=1)>0)[:,None],6,axis=1).astype(float)
                        path=contact/f'{prefix}_{junction}_{mode}.png'
                        render_surface(data[key+'_current_xyz'],path,report['model']+' | '+junction.capitalize()+'\n'+area_text(pressure_state(folder,junction)),mode,values,metric)
                        files.append(str(path.relative_to(folder)))
        if not surfaces_only:legacy_global_xy_maps(folder,data,report)
        # Existing transverse smooth companions remain convenient two-view panels.
        import matplotlib.pyplot as plt
        for prefix in ('normal_opening_increment','tangential_displacement_increment'):
            fig,axes=plt.subplots(1,2,figsize=(14,7))
            for ax,junction in zip(axes,('proximal','distal')):
                ax.imshow(plt.imread(micro/f'{prefix}_{junction}_host_normal.png'));ax.axis('off')
            fig.tight_layout();fig.savefig(micro/f'{prefix}_surface.png',dpi=300);plt.close(fig)
        if case=='A' and not surfaces_only:geometry_reviews(folder,data,report)
    from figure_style import settings
    (prepared/'render_audit.json').write_text(json.dumps({'files':files,'style':settings(),'global_coordinates':True,
        'missing_ECT_zero_display_only':True,'graft_receiver_fields_computed_from_native_displacements':True,
        'three_dimensional_axes':'global XYZ orientation triad; 2D companions show global X/Y coordinates',
        'receiver_quality':{key:{'coverage':v['coverage'],'large_increment_flag':max(abs(v['normal_min_mm']),abs(v['normal_max_mm']),v['tangent_max_mm'])>.5} for key,v in report['surfaces'].items()}},indent=2)+'\n',encoding='utf-8')
    if not surfaces_only:refresh_stress_figures(root,folder,load)
    from figure_style import stamp_png
    for png in folder.rglob('*.png'):stamp_png(png)
    if case==list(profile['mesh_sizes_mm'])[-1]:
        for group in ('convergence','convergence_height_8mm','interface_micromotion','load_sharing'):
            for png in (folder.parent/group).rglob('*.png'):stamp_png(png)
    print(report['model'],case,'surface, pressure and shared-scale stress figures complete',flush=True)


def refresh_stress_figures(root,folder,load):
    """Redraw existing layouts using saved exact cell IDs; no ROI recalculation."""
    import pyvista as pv
    sys.path.insert(0,str(root/'engine'))
    from plot_plate import generate_figures
    config_file=root/'run_state'/load/'holes_fitted.json'
    if not config_file.exists():config_file=root/'config/holes_fitted.json'
    config=json.loads(config_file.read_text(encoding='utf-8'))
    mesh=pv.read(folder/'plate_results.vtu');selections={}
    for hole in config['holes']:
        hid=int(hole['id']);selected=pv.read(folder/'output'/f'hole_{hid:02d}_selected.vtu')
        ids=np.asarray(selected.cell_data['vtkOriginalCellIds'],dtype=np.int64)
        np.testing.assert_array_equal(mesh.cell_data['ansys_element_id'][ids],selected.cell_data['ansys_element_id'])
        np.testing.assert_array_equal(mesh.cell_data['von_mises_MPa'][ids],selected.cell_data['von_mises_MPa'])
        selections[hid]=ids
    rows=read_rows(folder/'output/hole_stress_summary.csv')
    for row in rows:
        for key,value in row.items():
            if key=='hole_id':row[key]=int(value)
            elif key!='region' and value:
                try:row[key]=float(value)
                except ValueError:pass
    generate_figures(mesh,sorted(config['holes'],key=lambda h:int(h['id'])),config,selections,rows,folder/'output')


def sensitivity_figures(study):
    import matplotlib.pyplot as plt
    out=Path(study)/'output/sensitivity';source=out/'diameter_sensitivity.csv'
    if not source.exists():return
    rows=read_rows(source)
    for hid in sorted({int(r['hole_id']) for r in rows}):
        sub=sorted([r for r in rows if int(r['hole_id'])==hid],key=lambda r:float(r['diameter_mm']))
        for metric,label,raw,norm,marker,color in (
            ('volume_weighted_mean','Volume-weighted mean','volume_weighted_mean_MPa','weighted_mean_per_volume_MPa_per_mm3','o','#1f77b4'),
            ('element_median','Element median','element_median_MPa','median_per_volume_MPa_per_mm3','s','#ff7f0e')):
            panels=[]
            for normalized in (False,True):
                for xfield,xsuffix,xlabel in (('selected_element_volume_mm3','selected_volume','Selected full-element volume (mm³)'),('diameter_mm','diameter','Cylinder diameter (mm)')):
                    yfield=norm if normalized else raw;x=np.array([float(r[xfield]) for r in sub]);y=np.array([float(r[yfield]) if r[yfield] else np.nan for r in sub])
                    stem=f'hole_{hid:02d}_'+('normalized_' if normalized else '')+f'stress_vs_{xsuffix}_{metric}'
                    fig,ax=plt.subplots(figsize=(8.2,5.))
                    ax.plot(x,y,'-'+marker,color=color,lw=2,label=label+(' / volume' if normalized else ''))
                    ax.set(xlabel=xlabel,ylabel='Stress / selected volume (MPa/mm³)' if normalized else 'von Mises stress (MPa)',title=f'Hole {hid} | {label}'+(' / volume' if normalized else ''))
                    if xfield=='diameter_mm':ax.set_xticks(x,[f'{v:g}' for v in x]);ax.set_xlim(x.min()-.15,x.max()+.15)
                    else:
                        for xx,yy,row in zip(x,y,sub):
                            if np.isfinite(yy):ax.annotate(f'D={float(row["diameter_mm"]):g} mm',(xx,yy),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
                    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/(stem+'.png'),dpi=300);plt.close(fig)
                    panels.append((x,y,xlabel,normalized))
            fig,axes=plt.subplots(2,2,figsize=(12.,8.8))
            for ax,(x,y,xlabel,normalized) in zip(axes.ravel(),panels):
                ax.plot(x,y,'-'+marker,color=color,lw=2,label=label)
                ax.set(xlabel=xlabel,ylabel='Stress / volume (MPa/mm³)' if normalized else 'von Mises stress (MPa)')
                if xlabel=='Cylinder diameter (mm)':ax.set_xticks(x,[f'{v:g}' for v in x])
                ax.grid(alpha=.25);ax.legend()
            fig.suptitle(f'Reference-A sensitivity | Hole {hid} | {label}');fig.tight_layout()
            fig.savefig(out/f'hole_{hid:02d}_diameter_sensitivity_{metric}.png',dpi=300);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root',required=True);parser.add_argument('--case',required=True)
    parser.add_argument('--load-case',default='torsion',choices=('torsion','compression'))
    parser.add_argument('--action',choices=('prepare','render','both'),default='both')
    parser.add_argument('--surfaces-only',action='store_true',help='Redraw prepared surface views while retaining existing stress/legacy plots')
    args=parser.parse_args()
    if args.action in ('prepare','both'):prepare_case(args.model_root,args.case,args.load_case)
    if args.action in ('render','both'):
        render_case(args.model_root,args.case,args.load_case,args.surfaces_only)
        sensitivity_figures(Path(args.model_root)/json.loads((Path(args.model_root)/'analysis_config.json').read_text())['load_cases'][args.load_case]['studies']/args.case)


if __name__=='__main__':main()
