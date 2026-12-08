"""Presentation-only anterior views of the saved mid-graft integration planes.

Run: python -B -m study_support.midshaft_section_figure
Reads cached reference surfaces and stored section definitions; never changes
solver results, mesh refinements, section resultants or micromotion values.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

MODELS=('transverse_plate','dovetail_plate','transverse_nail','dovetail_nail')
DPI=300
NAME='midshaft_load_sharing_sections_anterior'
SECTION='#b02b89'
HOST='#d6cebb'
GRAFT='#bea97c'
IMPLANT='#8294a3'
VIEW=np.array([0.,-1.,0.]);UP=np.array([0.,0.,1.]);RIGHT=np.cross(UP,VIEW)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_model(root,key):
    model=root/(key.replace('_',' ')+' analysis')
    profile=json.loads((model/'analysis_config.json').read_text(encoding='utf-8'))
    folder=model/profile['load_cases']['torsion']['studies']/'A'
    report_path=folder/'output/figure_display_data/surface_fields.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    sources={str(report_path.relative_to(root)):digest(report_path)}
    cuts=[]
    for load in ('torsion','compression'):
        path=model/'run_state'/load/'load_sharing_geometry.json'
        data=json.loads(path.read_text(encoding='utf-8'))
        cut=next(c for c in data['cuts'] if c['name']=='graft_midshaft')
        cuts.append(cut);sources[str(path.relative_to(root))]=digest(path)
    assert np.isclose(cuts[0]['z_mm'],cuts[1]['z_mm'],rtol=0,atol=1e-9)
    assert all(c['screw_clearance_mm']>=3 for c in cuts)
    z=float(cuts[0]['z_mm'])
    assert np.isclose(z,next(c['z_mm'] for c in report['cuts'] if c['name']=='graft_midshaft'),rtol=0,atol=1e-9)
    graft_ref=report['surfaces']['proximal_graft']['body_ref']
    bones=[]
    for record in report['bone_surfaces']:
        path=folder/'output/figure_display_data'/record['file']
        mesh=pv.read(path);mesh.clear_data()
        sources[str(path.relative_to(root))]=digest(path)
        bones.append(dict(mesh=mesh,graft=record['body_ref']==graft_ref,body_ref=record['body_ref']))
    path=folder/'plate_results.vtu'
    grid=pv.read(path);grid.clear_data()
    implant=grid.extract_surface(algorithm='dataset_surface',nonlinear_subdivision=2);implant.clear_data()
    sources[str(path.relative_to(root))]=digest(path)
    points=np.vstack([b['mesh'].points for b in bones]+[implant.points])
    allograft=next(b['mesh'] for b in bones if b['graft'])
    assert allograft.bounds[4]<z<allograft.bounds[5]
    return dict(key=key,name=key.replace('_',' ').title(),bones=bones,implant=implant,z=z,points=points,sources=sources)

def render(item,path,center,parallel_scale,plane_bounds):
    width,height=600,1800
    p=pv.Plotter(off_screen=True,window_size=(width,height));p.set_background('white')
    p.enable_anti_aliasing('ssaa');p.enable_depth_peeling(number_of_peels=24,occlusion_ratio=0)
    for b in item['bones']:
        p.add_mesh(b['mesh'],color=GRAFT if b['graft'] else HOST,opacity=.28 if b['graft'] else .12,
                   smooth_shading=True,show_scalar_bar=False,ambient=.5,diffuse=.5)
    p.add_mesh(item['implant'],color=IMPLANT,opacity=.76,show_scalar_bar=False,
               smooth_shading=True,ambient=.42,diffuse=.58)
    z=item['z'];x0,x1,y0,y1=plane_bounds
    plane=pv.Plane(center=((x0+x1)/2,(y0+y1)/2,z),direction=(0,0,1),i_size=x1-x0,j_size=y1-y0,i_resolution=1,j_resolution=1)
    p.add_mesh(plane,color=SECTION,opacity=.22,show_edges=True,edge_color=SECTION,line_width=2.4,lighting=False)
    # The integration plane is genuinely edge-on in this requested view.
    p.add_lines(np.array([[x0,y0,z],[x1,y0,z]]),color=SECTION,width=6)
    contours=[]
    for b in [r['mesh'] for r in item['bones']]+[item['implant']]:
        section=b.slice(normal=(0,0,1),origin=(0,0,z))
        if section.n_points:
            p.add_mesh(section,color=SECTION,line_width=4,lighting=False,show_scalar_bar=False)
            contours.append(section.n_points)
    p.camera_position=[center+VIEW*2000,center,UP]
    p.enable_parallel_projection();p.camera.parallel_scale=parallel_scale
    for b in item['bones']:
        p.add_silhouette(b['mesh'],color='#766b52' if b['graft'] else '#888172',line_width=2.0,feature_angle=None)
    p.add_silhouette(item['implant'],color='#354c5e',line_width=2.2,feature_angle=None)
    p.reset_camera_clipping_range()
    p.screenshot(str(path));p.close()
    with Image.open(path) as im:im.save(path,dpi=(DPI,DPI))
    return dict(camera_position=(center+VIEW*2000).tolist(),camera_target=center.tolist(),
                camera_up=UP.tolist(),parallel_scale_mm=float(parallel_scale),
                plane_z_mm=z,plane_xy_bounds_mm=list(plane_bounds),section_contour_point_counts=contours,
                view='orthographic X-Z, observer on negative Y, looking toward positive Y')

def coordinates(fig):
    ax=fig.add_axes([.025,.025,.10,.105]);ax.set_aspect('equal');ax.axis('off')
    ax.set_xlim(-.38,1.20);ax.set_ylim(-.38,1.20)
    for end,label in [((.9,0),'X'),((0,.9),'Z')]:
        ax.annotate('',end,(0,0),arrowprops=dict(arrowstyle='-|>',color='#424a51',lw=1.1,mutation_scale=9))
        ax.text(end[0]+(.16 if label=='X' else 0),end[1]+(.16 if label=='Z' else 0),label,fontsize=10,ha='center',va='center')
    ax.plot(0,0,marker='o',markerfacecolor='white',markeredgecolor='#424a51',markersize=5.5)
    ax.plot(0,0,marker='x',color='#424a51',markersize=3,markeredgewidth=.8)
    ax.text(-.25,-.25,'Y',fontsize=10,ha='center',va='center')

def validate_layout(fig):
    fig.canvas.draw();r=fig.canvas.get_renderer();texts=[]
    for ax in fig.axes:
        texts += [t for t in ax.texts if t.get_text().strip()]
        if ax.title.get_text().strip():texts.append(ax.title)
    texts += [t for t in fig.texts if t.get_text().strip()]
    texts += list(fig.legends[0].get_texts())
    for i,t in enumerate(texts):
        assert t.get_fontfamily()==['Arial']
        box=t.get_window_extent(r)
        assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1),('clipped',t.get_text())
        for other in texts[i+1:]:assert not box.overlaps(other.get_window_extent(r)),('overlap',t.get_text(),other.get_text())
    return len(texts)

def build(root):
    root=Path(root).resolve();out=root/'final_manuscript_figures'
    panels=out/'panel_sources/midshaft_sections_anterior';panels.mkdir(parents=True,exist_ok=True)
    font=font_manager.findfont('Arial',fallback_to_default=False)
    items=[load_model(root,k) for k in MODELS]
    points=np.vstack([r['points'] for r in items]);low=points.min(axis=0);high=points.max(axis=0)
    center=(low+high)/2
    scale=max((high[2]-low[2])/2,(high[0]-low[0])/2/(600/1800))*1.075
    # Identical plane extension and camera for all four actual geometries.
    plane_bounds=(-1.,61.,-44.,24.)
    provenance={'figure':NAME,'dpi':DPI,'font':'Arial','font_file':font,
                'width_mm':180,'height_mm':165,'models':list(MODELS),'camera_direction':VIEW.tolist(),
                'screen_right':RIGHT.tolist(),'screen_up':UP.tolist(),'common_physical_scale':True,
                'reference_geometry':'cached undeformed original A-mesh surfaces; section positions are identical across refinement stages and both loads',
                'geometry_only':True,'stress_values_or_selected_elements_shown':False,
                'coordinate_system':'grey X-right/Z-up arrows with circled-cross Y into the page; matches established manuscript style',
                'sources':{},'panels':{}}
    with plt.rc_context({'font.family':'Arial','font.size':11,'pdf.fonttype':42,'ps.fonttype':42}):
        fig=plt.figure(figsize=(180/25.4,165/25.4),facecolor='white')
        fig.suptitle('Mid-graft sections for load sharing',x=.5,y=.98,ha='center',fontsize=15.5,fontweight='bold')
        fig.text(.5,.925,'Anterior view: X–Z plane, viewed from −Y',ha='center',fontsize=10.5)
        for i,item in enumerate(items):
            print('Rendering section geometry:',item['key'],flush=True)
            path=panels/(item['key']+'.png')
            provenance['panels'][item['key']]=render(item,path,center,scale,plane_bounds)
            provenance['sources'].update(item['sources'])
            ax=fig.add_axes([.025+i*.245,.15,.215,.65])
            ax.imshow(plt.imread(path),aspect='equal');ax.axis('off')
            words=item['name'].split()
            ax.set_title(f'({chr(97+i)}) {words[0]}\n{words[1]}',fontsize=11.5,fontweight='bold',pad=7)
        coordinates(fig)
        fig.legend([Patch(facecolor=HOST,edgecolor='#888172'),Patch(facecolor=GRAFT,edgecolor='#766b52'),
                    Patch(facecolor=IMPLANT,edgecolor='#354c5e'),Line2D([0],[0],color=SECTION,lw=2)],
                   ['Host bone','Allograft','Implant','Section plane'],loc='center',bbox_to_anchor=(.61,.065),
                   frameon=False,ncol=4,fontsize=9.5,handlelength=1.3,columnspacing=1.1,handletextpad=.45)
        provenance['text_items_checked']=validate_layout(fig)
        target=out/NAME
        fig.savefig(target.with_suffix('.png'),dpi=DPI,facecolor='white')
        fig.savefig(target.with_suffix('.pdf'),dpi=DPI,facecolor='white')
        plt.close(fig)
    with Image.open(target.with_suffix('.png')) as im:
        assert all(abs(v-DPI)<.02 for v in im.info['dpi'])
        provenance['size_px']=list(im.size);provenance['png_dpi']=list(im.info['dpi'])
    for path,h in provenance['sources'].items():assert digest(root/path)==h
    provenance['sources_unchanged_after_rendering']=True
    provenance['caption']='Mid-graft cross-sections used for load-sharing assessment in (a) transverse plate, (b) dovetail plate, (c) transverse nail and (d) dovetail nail reconstructions. All views show the undeformed reference geometry in the global X–Z plane, viewed from negative Y, at the same physical scale. Magenta lines indicate the integration planes, which are edge-on in this view. Host bone, allograft and implant outlines are shown for orientation. The section positions are shared by the torsional and compressive analyses.'
    target.with_suffix('.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Saved',target.with_suffix('.png'),flush=True)
    return provenance

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args();build(args.root)


