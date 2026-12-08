"""Reproducible manuscript panels from existing verified analysis outputs.

Comparison order and finest-mesh selection are fixed by the study profiles.
Missing analyses remain explicitly unavailable; invalid load splits are withheld.
"""
from pathlib import Path
import argparse,csv,gc,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __package__:
    from .figure_style import stress_cmap,settings,stamp_png
    from .study_profile import profile_for_load
else:
    from figure_style import stress_cmap,settings,stamp_png
    from study_profile import profile_for_load

MODELS=('transverse_plate','dovetail_plate','transverse_nail','dovetail_nail')
plt.rcParams.update({'font.family':'Arial','font.size':10,'savefig.dpi':300})


def read_csv(path):
    path=Path(path)
    if not path.is_file():return []
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def number(value):
    if value is None or value=='':return None
    try:result=float(value)
    except (TypeError,ValueError):return None
    return result if np.isfinite(result) else None


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def write_load_rows(path,rows,load_cases):
    """Refresh selected-load metadata while retaining the other load's rows."""
    retained=[row for row in read_csv(path) if row.get('load_case') not in load_cases]
    write_csv(path,retained+rows)


def load_model(root,key,load):
    model=Path(root)/(key.replace('_',' ')+' analysis')
    profile=profile_for_load(json.loads((model/'analysis_config.json').read_text(encoding='utf-8')),load)
    case=list(profile['mesh_sizes_mm'])[-1];studies=model/profile['load_cases'][load]['studies'];folder=studies/case
    result={'key':key,'name':profile['name'],'profile':profile,'model_root':model,'case':case,'studies':studies,'folder':folder,'load_case':load,'available':False}
    status=model/'run_state'/load/'run_status.json'
    if not (folder/'file.rst').is_file():result['reason']='Native compression results not supplied' if load=='compression' else 'Native result missing';return result
    if not status.is_file() or not json.loads(status.read_text()).get('current_outputs_valid'):
        result['reason']='No completed current analysis';return result
    vtu=folder/'plate_results.vtu';metadata=folder/'plate_results.metadata.json'
    if not vtu.is_file() or not metadata.is_file():result['reason']='Stress export missing';return result
    meta=json.loads(metadata.read_text())
    if meta.get('export_stress_unit')!='MPa' or meta.get('export_length_unit')!='mm':raise ValueError('Comparison requires mm/MPa exports')
    if abs(meta['time_value']-profile['final_time'])>1e-6:raise ValueError('Stress export is from a different final state')
    if vtu.stat().st_mtime_ns<(folder/'file.rst').stat().st_mtime_ns:raise ValueError('Stress export predates original solver input')
    rows=read_csv(folder/'output/hole_stress_summary.csv')
    if sorted(int(r['hole_id']) for r in rows)!=profile['hole_ids']:result['reason']='ROI labels do not match current profile';return result
    if any(abs(float(r['diameter_mm'])-profile['roi']['diameter_mm'])>1e-8 or abs(float(r['height_mm'])-profile['roi']['height_mm'])>1e-8 for r in rows):
        result['reason']='ROI dimensions do not match current profile';return result
    config=model/'run_state'/load/'holes_fitted.json'
    if not config.is_file():config=model/'config/holes_fitted.json'
    result.update(available=True,metadata=meta,vtu=vtu,roi_rows=rows,config=json.loads(config.read_text()),
                  reference_label=f"{profile['preload_time']:g} to {profile['final_time']:g}")
    return result


def peak_roi(rows):
    valid=[r for r in rows if number(r.get('volume_weighted_mean_MPa')) is not None]
    if not valid:raise ValueError('No finite predefined ROI means')
    return max(valid,key=lambda row:float(row['volume_weighted_mean_MPa']))


def eligible_split(row,metric):
    if row.get(metric+'_fraction_status')!='VALID_SECTION_SPLIT':return None
    suffix='Nm' if metric=='torque' else 'N'
    a=number(row.get(f'{metric}_bone_or_graft_{suffix}'));b=number(row.get(f'{metric}_implant_{suffix}'))
    applied=number(row.get('applied_torque_z_Nm' if metric=='torque' else 'applied_axial_force_N'))
    if None in (a,b,applied) or abs(applied)<1e-12 or abs(a+b)<1e-12 or a*applied< -1e-10 or b*applied< -1e-10:return None
    error=100*abs(a+b-applied)/abs(applied)
    if error>5.+1e-8:return None
    return {'graft_percent_recovered':100*a/(a+b),'implant_percent_recovered':100*b/(a+b),
        'graft_percent_applied':100*a/applied,'implant_percent_applied':100*b/applied,
        'recovered_total':a+b,'applied_total':applied,'equilibrium_error_percent':error,
        'basis':'100% of recovered graft-midshaft section load; only equilibrium-accepted splits'}


def shared_stress_range(models):
    import pyvista as pv
    upper=0.
    for item in models:
        if not item['available']:continue
        mesh=pv.read(item['vtu']);s=np.asarray(mesh.cell_data['von_mises_MPa'],float)
        if not np.isfinite(s).all() or (s<0).any():raise ValueError('Nonfinite or negative stress in manuscript source')
        upper=max(upper,float(s.max()))
    return (0.,settings()['stress_max_MPa'])


def stress_panel(item,path,clim):
    import pyvista as pv
    mesh=pv.read(item['vtu']);config=item['config'];best=peak_roi(item['roi_rows']);hid=int(best['hole_id'])
    peak=next(h for h in config['holes'] if int(h['id'])==hid)
    p=pv.Plotter(off_screen=True,window_size=(650,1350));p.set_background('white')
    p.add_mesh(mesh,scalars='von_mises_MPa',preference='cell',cmap=stress_cmap(),clim=clim,show_scalar_bar=False)
    for h in config['holes']:
        cylinder=pv.Cylinder(center=h['center_mm'],direction=h['axis'],radius=h['diameter_mm']/2,height=h['height_mm'],resolution=64,capping=True)
        p.add_mesh(cylinder,color='#da3028' if h['id']==hid else '#555555',style='wireframe',line_width=3.5 if h['id']==hid else .8,opacity=.95 if h['id']==hid else .45)
    p.add_axes(xlabel='X',ylabel='Y',zlabel='Z',viewport=(0,0,.35,.18))
    center=np.asarray(mesh.center);distance=max(mesh.length*3,100)
    p.camera_position=[center+np.array([distance,0,0]),center,(0,0,1)]
    p.enable_parallel_projection();p.reset_camera()
    yspan=mesh.bounds[3]-mesh.bounds[2];zspan=mesh.bounds[5]-mesh.bounds[4]
    p.camera.parallel_scale=max(zspan/2,yspan/(650/1350)/2)*1.06
    p.screenshot(str(path));p.close()
    # Separate true-mesh ROI inset, placed in the panel's unused white margin.
    selected_path=item['folder']/'output'/f'hole_{hid:02d}_selected.vtu'
    selected=pv.read(selected_path) if selected_path.is_file() else None
    if selected is not None:
        q=pv.Plotter(off_screen=True,window_size=(650,650));q.set_background('white')
        q.add_mesh(selected,scalars='von_mises_MPa',preference='cell',cmap=stress_cmap(),clim=clim,show_scalar_bar=False)
        cylinder=pv.Cylinder(center=peak['center_mm'],direction=peak['axis'],radius=peak['diameter_mm']/2,height=peak['height_mm'],resolution=64)
        q.add_mesh(cylinder,color='#da3028',style='wireframe',line_width=2)
        c=np.asarray(peak['center_mm']);q.camera_position=[c+[max(selected.length,20.)*3,0,0],c,(0,0,1)]
        q.enable_parallel_projection();q.reset_camera()
        q.camera.parallel_scale=max(selected.bounds[3]-selected.bounds[2],selected.bounds[5]-selected.bounds[4])*0.65
        q.screenshot(str(path.with_name(path.stem+'_peak_roi.png')));q.close()
    return {**best,'model':item['key'],'mesh_case':item['case'],'peak_region_criterion':'maximum volume-weighted mean among predefined screw-hole cylinders',
        'center_x_mm':peak['center_mm'][0],'center_y_mm':peak['center_mm'][1],'center_z_mm':peak['center_mm'][2]}


def stress_comparison(items,out,clim):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    load=items[0]['load_case'];folder=out/'main';folder.mkdir(parents=True,exist_ok=True)
    renders=out/'panel_sources';renders.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,4,figsize=(15,9));records=[]
    for ax,item in zip(axes,items):
        ax.axis('off');ax.set_title(item['name']+('' if item['available'] else '\nResults unavailable'),fontsize=11,pad=12)
        if item['available']:
            path=renders/(load+'_'+item['key']+'_stress.png');row=stress_panel(item,path,clim);records.append(row)
            ax.imshow(plt.imread(path))
            zoom=path.with_name(path.stem+'_peak_roi.png')
            if zoom.is_file():
                inset=ax.inset_axes([.69,.12,.30,.28])
                inset.imshow(plt.imread(zoom));inset.set_xticks([]);inset.set_yticks([])
                inset.set_title('Peak ROI',fontsize=8,pad=4)
                for spine in inset.spines.values():spine.set_color('#da3028');spine.set_linewidth(.7)
            text=f"Peak average: hole {row['hole_id']}\n{float(row['volume_weighted_mean_MPa']):.2f} MPa"
            ax.text(.5,-.02,text,ha='center',va='top',transform=ax.transAxes,fontsize=9)
        else:ax.text(.5,.5,item['reason'],ha='center',va='center',wrap=True,transform=ax.transAxes)
    fig.suptitle(f'{load.capitalize()} | implant von Mises stress and predefined averaging regions',fontsize=15)
    fig.subplots_adjust(left=.02,right=.91,top=.88,bottom=.22,wspace=.12)
    cax=fig.add_axes([.93,.28,.018,.52]);fig.colorbar(ScalarMappable(norm=Normalize(*clim),cmap=stress_cmap()),cax=cax,label='von Mises stress (MPa)',extend='max')
    fig.text(.46,.025,'Common stress scale. Red cylinder marks the largest predefined volume-weighted mean.',ha='center',fontsize=8)
    path=folder/f'{load}_implant_stress_comparison.png';fig.savefig(path,dpi=300);plt.close(fig);gc.collect()
    write_csv(out/f'{load}_peak_volume_average_regions.csv',records)


def micromotion_comparison(items,out):
    load=items[0]['load_case'];fig,axes=plt.subplots(2,2,figsize=(13,9));records=[]
    for r,(field,label) in enumerate((('max_normal_opening_increment_mm','Maximum normal opening (mm)'),('max_tangential_displacement_increment_mm','Maximum relative tangential motion (mm)'))):
        for c,junction in enumerate(('proximal','distal')):
            ax=axes[r,c]
            for i,item in enumerate(items):
                rows=read_csv(item['studies']/'interface_micromotion/micromotion_summary.csv') if item['available'] else []
                row=next((row for row in rows if row['model']==item['case'] and row['junction']==junction),None)
                value=number(row.get(field)) if row else None
                if value is None:ax.text(i,.05,'N/A',ha='center',transform=ax.get_xaxis_transform())
                else:
                    ax.bar(i,value,color=('#4c78a8','#f58518','#54a24b','#b279a2')[i]);ax.annotate(f'{value:.3g}',(i,value),ha='center',xytext=(0,5),textcoords='offset points',fontsize=9)
                records.append({'model':item['key'],'mesh_case':item['case'],'junction':junction,'metric':field,'value_mm':value,
                    'reference_time':item['profile']['preload_time'],'final_time':item['profile']['final_time'],'quality_flags':row.get('quality_flags','') if row else 'NO_RESULT'})
            ax.set_xticks(range(4),[i['name'].replace(' ','\n',1) for i in items]);ax.set_ylabel(label);ax.set_title(junction.capitalize());ax.grid(axis='y',alpha=.2);ax.margins(y=.2)
    fig.suptitle(f'{load.capitalize()} | finest-mesh host–graft relative motion maxima')
    fig.text(.5,.015,'Paired-point displacement increments; not accumulated frictional sliding or ANSYS GAP.\nReference: saved preload for plates; user-defined unloaded initial state for nails. Existing quality flags remain in the CSV.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(out/'main'/f'{load}_interface_micromotion_maxima.png',dpi=300);plt.close(fig)
    write_csv(out/f'{load}_micromotion_maxima.csv',records)


def load_sharing_comparison(items,out):
    load=items[0]['load_case'];metric='torque' if load=='torsion' else 'axial_force'
    fig,ax=plt.subplots(figsize=(11,6));records=[]
    for i,item in enumerate(items):
        rows=read_csv(item['folder']/'output/load_sharing/section_equilibrium.csv') if item['available'] else []
        row=next((r for r in rows if r.get('section')=='graft_midshaft'),{})
        split=eligible_split(row,metric)
        record={'model':item['key'],'mesh_case':item['case'],'metric':metric,'source_status':row.get(metric+'_fraction_status','NO_RESULT')}
        if split is None:ax.text(i,50,'Unavailable\nquality check' if rows else 'No results',ha='center',va='center')
        else:
            a=split['graft_percent_recovered'];b=split['implant_percent_recovered']
            ax.bar(i,a,color='#e9d99d',label='Graft' if i==0 else None)
            ax.bar(i,b,bottom=a,color='#8395a7',label='Implant' if i==0 else None)
            ax.text(i,a/2,f'{a:.1f}%',ha='center',va='center');ax.text(i,a+b/2,f'{b:.1f}%',ha='center',va='center')
            record.update(split)
        records.append(record)
    ax.set_xticks(range(4),[i['name'] for i in items]);ax.set_ylim(0,112);ax.axhline(100,color='black',lw=.6,ls='--')
    ax.set_ylabel('Share of graft-midshaft section load (%)');ax.set_title(f'{load.capitalize()} | graft / implant load sharing')
    handles,labels=ax.get_legend_handles_labels()
    if handles:ax.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2)
    fig.text(.5,.015,'100% denominator is the graft-midshaft section total.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.09,1,1));fig.savefig(out/'main'/f'{load}_graft_midshaft_load_sharing.png',dpi=300);plt.close(fig)
    write_csv(out/f'{load}_load_sharing.csv',records)


def collect_supplement(items,out):
    manifest=[]
    for item in items:
        if not item['available']:continue
        root=item['studies'];base=out/'supplementary'/item['load_case']/item['key']
        for case in item['profile']['mesh_sizes_mm']:
            folder=root/case
            groups=[folder/'geometry_review',folder/'geometry_review_v11',folder/'output/interface_micromotion',folder/'output/sensitivity']
            groups.append(folder/'output/load_sharing')
            for group in groups:
                if not group.exists():continue
                for source in group.glob('*.png'):
                    relative=Path(case)/source.relative_to(folder)
                    target=base/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
                    manifest.append({'model':item['key'],'load_case':item['load_case'],'mesh_case':case,'source':str(source.resolve()),'figure':str(target.relative_to(out))})
            source=folder/'output/figures/05_volume_weighted_stress_by_hole_clean.png'
            if source.exists():
                target=base/case/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
                manifest.append({'model':item['key'],'load_case':item['load_case'],'mesh_case':case,'source':str(source.resolve()),'figure':str(target.relative_to(out))})
        for name in ('convergence','convergence_height_8mm'):
            for source in (root/name).glob('*.png'):
                target=base/name/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
                manifest.append({'model':item['key'],'load_case':item['load_case'],'mesh_case':'all','source':str(source.resolve()),'figure':str(target.relative_to(out))})
    write_load_rows(out/'supplementary_figure_manifest.csv',manifest,{item['load_case'] for item in items})
    return manifest


def contact_comparisons(items,out):
    load=items[0]['load_case']
    for positive,prefix in ((False,'final_interface_contact_pressure_map'),(True,'final_pressure_positive_contact_map')):
        for junction in ('proximal','distal'):
            for view in ('isometric','normal'):
                fig,axes=plt.subplots(2,2,figsize=(14,12))
                for ax,item in zip(axes.ravel(),items):
                    source=item['folder']/'output/load_sharing'/f'{prefix}_{junction}_{view}.png'
                    ax.axis('off')
                    if item['available'] and source.is_file():ax.imshow(plt.imread(source))
                    else:ax.text(.5,.5,item['name']+'\n'+item.get('reason','Additional view not yet generated'),ha='center',va='center',transform=ax.transAxes)
                fig.suptitle(f'{load.capitalize()} | {junction} | '+('Positive-pressure face proxy' if positive else 'Reconstructed normal pressure')+' | '+view)
                fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/'main'/f'{load}_{prefix}_{junction}_{view}.png',dpi=300);plt.close(fig);gc.collect()


def build(root,load_cases=('torsion','compression')):
    root=Path(root).resolve();out=root/'final_manuscript_figures';out.mkdir(exist_ok=True)
    groups={load:[load_model(root,key,load) for key in MODELS] for load in load_cases}
    clim=shared_stress_range([item for group in groups.values() for item in group])
    for load,items in groups.items():
        print('Building manuscript figures',load,flush=True)
        stress_comparison(items,out,clim);micromotion_comparison(items,out);load_sharing_comparison(items,out);contact_comparisons(items,out)
    figures=collect_supplement([item for group in groups.values() for item in group],out)
    availability=[{'model':i['key'],'load_case':load,'finest_mesh':i['case'],'status':'AVAILABLE' if i['available'] else 'UNAVAILABLE',
                   'reason':i.get('reason',''),'roi_diameter_mm':i['profile']['roi']['diameter_mm'],'roi_height_mm':i['profile']['roi']['height_mm']} for load,g in groups.items() for i in g]
    write_load_rows(out/'availability.csv',availability,load_cases)
    (out/'shared_stress_scale.json').write_text(json.dumps({'min_MPa':clim[0],'max_MPa':clim[1],'scope':'one display scale for every reconstruction and load case','display_cap_only':True,'scale_provenance':settings()},indent=2)+'\n')
    for png in out.rglob('*.png'):stamp_png(png)
    designs=[]
    for load in ('torsion','compression'):
        names=[]
        for key in MODELS:
            model=root/(key.replace('_',' ')+' analysis')
            profile=profile_for_load(json.loads((model/'analysis_config.json').read_text(encoding='utf-8')),load)
            names.append(profile['name']+' '+list(profile['mesh_sizes_mm'])[-1])
        designs.append(load+': '+', '.join(names))
    finest_summary='; '.join(designs)
    (out/'README.md').write_text(f'''# Manuscript figure collection

The reconstruction order is transverse plate, dovetail plate, transverse nail, dovetail nail. Finest configured meshes are {finest_summary}. All PNGs have 300 dpi physical resolution. Stress and pressure figures use shared linear display scales with an over-range colourbar extension; values above the display cap retain their original numerical values. See ../figure_style.json for limits, percentile rules and source scope. Red cylinders mark the predefined region having the highest volume-weighted mean, not an element maximum. Plates use D=5.5 mm/H=8 mm; nails use D=5.5 mm/H=12 mm. The nail volume-convergence series at H=8 mm is supplementary and separately labelled.

Availability and scientific review flags are recorded in availability.csv and the per-load numerical tables. A panel requires genuine supplied results and a completed current analysis; unavailable or invalid quantities are explicitly withheld. No torsion result is reused as a compression result. Use make_manuscript_figures.py --load-case compression to refresh only compression panels and their supplementary collection; the other load's panels and metadata are retained.

Load-sharing bars use 100% of the recovered graft-midshaft section total only where the original equilibrium checks passed; the CSV retains the denominator, applied-load fractions and residual. Missing/invalid splits remain unavailable. Numerical correctness and execution success are not independent Mechanical validation.

The four physical interface surfaces have normal and isometric geometry, normal-opening and tangential-increment views. Host fields retain original paired samples; added graft fields use receiver-specific reverse quadratic pairing and do not replace host summary extrema. Grey motion faces have incomplete pairing; they are not zero displacement. Axes use global XYZ in mm. Normal views rotate the camera along a mean plane of the displayed surface; local numerical dovetail normals remain reference normals. Numerical global X/Y bounds are shared across models and metrics for each junction. Isometric views use the dovetail nail A orientation, global (1,1,1) with global Z up and parallel projection. Outline companions use actual external SOLID187 surfaces and section intersections.

Pressure maps use the recorded linear corner-pressure reconstruction. By user instruction, missing ECT faces display zero pressure, including in the positive-pressure face proxy; this is a presentation assumption, not an independently verified inactive state. Raw unavailable ECT states, CND validation, forces, moments and quality warnings remain unchanged. The blue whole-face positive-pressure proxy is not CND actual contact area. Nominal and active CND areas remain in the numerical tables. Diagnostic captions removed from figures remain documented here and in per-case output/figure_display_data audits.

Existing combined sensitivity plots are retained. Additional volume-weighted-mean and element-median figures use the same unchanged diameter_sensitivity.csv data. Existing PNGs outside the requested redraws receive lossless 300 dpi metadata, preserving their native pixels and visual content; this does not invent image detail. Newly drawn Matplotlib figures are rendered at 300 dpi.

See availability.csv, supplementary_figure_manifest.csv and the per-figure numerical CSVs for provenance and remaining quality flags. Existing solver/CND/micromotion warnings still apply.
''',encoding='utf-8')
    print('Manuscript collection complete:',out,'supplementary images',len(figures),flush=True)
    return availability


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--load-case',choices=('torsion','compression','both'),default='both')
    args=parser.parse_args();build(args.root,('torsion','compression') if args.load_case=='both' else (args.load_case,))
