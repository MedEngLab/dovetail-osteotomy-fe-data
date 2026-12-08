"""Additive v9 load-sharing run for A-D. Never alters v6/v7/v8 outputs.

This module intentionally distinguishes measured saved results, reconstructed
quantities and unavailable metrics. No direct friction torque is manufactured
from scalar SFRIC. Compression (Fz) and torsion (Mz) are ALWAYS evaluated, but
percentages are only defined if the relevant applied load is independently
specified and an acceptable section equilibrium is obtained.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)
import argparse,csv,json,traceback
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ansys.mapdl import reader
from interface_micromotion import body_node_lists, contact_surface, select_time, DEFAULT_INTERFACE_PAIRS, lookup
from initial_reference import load_translations, compute_contact
from loadshare_contact import cnd_read
from stage_timing import timed
from loadshare_sections import pick_cut_positions,recover_sections,screw_intervals
from geometry_approval_v11 import verify_cut_positions
from loadshare_math import signed_fraction,balance_percent,resultant
from loadshare_native_vectors import integrate_native

plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.titlesize':12,'axes.labelsize':11,
                     'xtick.labelsize':10,'ytick.labelsize':10,'figure.titlesize':14})


def serializable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):serializable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serializable(v) for v in value]
    return value


def savecsv(path,rows,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row)) if rows else ['status']
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for row in rows:w.writerow({k:json.dumps(serializable(v)) if isinstance(v,(list,np.ndarray,dict)) else v for k,v in row.items()})


def reac_state(rst,mesh,k,length_factor,origin_mm):
    """Read original saved RF nodal reactions, including moment of force arms.

    Returns None if RF unavailable, never silently substitutes an assumed load.
    Nodal RX/RY/RZ reaction moments are included only if explicitly labelled.
    """
    if k == -1:
        from initial_reference import initial_reaction
        return initial_reaction()
    try:values,ids,dof=rst.nodal_reaction_forces(k)
    except Exception as e:return None,'RF_UNAVAILABLE: '+str(e)
    values=np.asarray(values,float);ids=np.asarray(ids,np.int64);dof=np.asarray(dof,np.int64)
    names=list(rst.result_dof(k))
    if not len(values) or not np.all(np.isfinite(values)):
        return None,'RF_EMPTY_OR_NONFINITE'
    node_force={};rot_mom=np.zeros(3)
    for value,node,code in zip(values,ids,dof):
        # Reader DOF indices are 1-based in the returned reaction table.
        if code<1 or code>len(names):return None,'RF_UNKNOWN_DOF_CODE'
        label=names[code-1]
        if label in ('UX','UY','UZ'):
            j=('UX','UY','UZ').index(label)
            node_force.setdefault(int(node),np.zeros(3))[j]+=float(value)
        elif label in ('ROTX','ROTY','ROTZ'):
            j=('ROTX','ROTY','ROTZ').index(label)
            rot_mom[j]+=float(value)/ (1000.0 if length_factor==1. else 1.0)
        else:return None,'RF_UNSUPPORTED_DOF_'+label
    if not node_force:return None,'RF_NO_TRANSLATIONAL_REACTIONS'
    nodes=np.fromiter(node_force,dtype=np.int64,count=len(node_force))
    try:xyz=lookup(mesh.nnum,mesh.nodes,nodes)*length_factor
    except (IndexError,ValueError) as exc:return None,'RF_NODE_COORDINATES_UNAVAILABLE: '+str(exc)
    # Use reference coordinates here, avoiding invalid/undefined pilot-node DOFs.
    F,M=resultant(xyz,np.vstack([node_force[int(n)] for n in nodes]),origin_mm)
    M+=rot_mom
    return {'force_xyz_N':F,'moment_xyz_Nm':M,'force_axis_N':float(F[2]),
            'torque_axis_Nm':float(M[2]),'reaction_nodes':int(len(nodes)),
            'geometry':'reference reaction moment arms; check against deformed support coordinates if large rotations'},'OK'


def section_table(rows, cuts, k0,k1, applied_force, applied_torque, closure_tol):
    """Sum all body contributions, subtract preloaded state and audit closure."""
    body=[];total=[]
    for cut in cuts:
        name=cut['name'];bodies=[]
        for ref in BODY_REFS:
            sub=[r for r in rows if r['section']==name and r['body_ref']==ref and r['subdivision_depth']==2]
            if len(sub)!=2:raise ValueError(f'{name}: missing section data for body {ref}')
            a=next(r for r in sub if r['state_index']==k0)
            z=next(r for r in sub if r['state_index']==k1)
            f=np.asarray(z['F_N'])-np.asarray(a['F_N'])
            m=np.asarray(z['M_Nm'])-np.asarray(a['M_Nm'])
            d={'section':name,'z_mm':cut['z_mm'],'body_ref':ref,'body':z['body'],
               'group':z['group'],'increment_force_xyz_N':f,'increment_moment_xyz_Nm':m,
               'increment_axial_force_N':float(f[2]),'increment_torque_z_Nm':float(m[2]),
               'final_cut_area_mm2':z['area_mm2'],'final_cut_elements':z['cut_elements'],
               'source':'reconstructed four-corner ENS, current-geometry quadratic-tet section quadrature'}
            body.append(d);bodies.append(d)
        f_total=np.sum([r['increment_force_xyz_N'] for r in bodies],axis=0)
        m_total=np.sum([r['increment_moment_xyz_Nm'] for r in bodies],axis=0)
        if abs(f_total[2])<1e-8 and abs(m_total[2])<1e-8:status='NO_TRANSMITTED_LOAD'
        else:status='EXTRACTED_BUT_UNVERIFIED'
        # Compare the two independent geometric subdivision levels. This
        # checks the cut integration approximation (not global FE mesh convergence).
        coarse=[r for r in rows if r['section']==name and r['subdivision_depth']==1]
        f_coarse=sum((np.asarray(next(r for r in coarse if r['state_index']==k1 and r['body_ref']==ref)['F_N'])-
                      np.asarray(next(r for r in coarse if r['state_index']==k0 and r['body_ref']==ref)['F_N'])
                      for ref in BODY_REFS),np.zeros(3))
        m_coarse=sum((np.asarray(next(r for r in coarse if r['state_index']==k1 and r['body_ref']==ref)['M_Nm'])-
                      np.asarray(next(r for r in coarse if r['state_index']==k0 and r['body_ref']==ref)['M_Nm'])
                      for ref in BODY_REFS),np.zeros(3))
        result={'section':name,'z_mm':cut['z_mm'],'increment_force_xyz_N':f_total,
                'increment_moment_xyz_Nm':m_total,'increment_axial_force_N':float(f_total[2]),
                'increment_torque_z_Nm':float(m_total[2]),
                'applied_axial_force_N':applied_force,'applied_torque_z_Nm':applied_torque,
                'axial_force_equilibrium_error_percent':balance_percent(f_total[2],applied_force),
                'torque_equilibrium_error_percent':balance_percent(m_total[2],applied_torque),
                'status':status,
                'cut_geometry_refinement_axial_force_difference_N':float(f_total[2]-f_coarse[2]),
                'cut_geometry_refinement_torque_difference_Nm':float(m_total[2]-m_coarse[2]),
                'cut_geometry_refinement_axial_percent_of_applied':(None if not applied_force else 100*abs(f_total[2]-f_coarse[2])/abs(applied_force)),
                'cut_geometry_refinement_torque_percent_of_applied':None if not applied_torque else 100*abs(m_total[2]-m_coarse[2])/abs(applied_torque)}
        # Never produce a Carpenter-style 100% stacked chart on a nonclosing cut.
        for metric,applied,val in [('axial_force',applied_force,f_total[2]),('torque',applied_torque,m_total[2])]:
            share=0 if not applied else 100*val/applied
            component=np.asarray([sum(b['increment_'+('axial_force_N' if metric=='axial_force' else 'torque_z_Nm')]
                                for b in bodies if b['group']==g) for g in ('bone_or_graft','implant')],float)
            fraction=None if not applied else component/applied*100
            refinement_error=(result['cut_geometry_refinement_axial_percent_of_applied'] if metric=='axial_force'
                              else result['cut_geometry_refinement_torque_percent_of_applied'])
            accepted=(bool(applied) and abs(share-100)<=closure_tol and
                      refinement_error is not None and refinement_error<=closure_tol and
                      fraction is not None and np.all(fraction>=-1.) and np.all(fraction<=101.))
            result[f'{metric}_fraction_status']='VALID_SECTION_SPLIT' if accepted else 'DO_NOT_NORMALIZE_TO_100_PERCENT'
            for grp,value in zip(('bone_or_graft','implant'),component):
                result[f'{metric}_{grp}_N' if metric=='axial_force' else f'{metric}_{grp}_Nm']=float(value)
                result[f'{metric}_{grp}_percent']=signed_fraction(value,applied) if accepted else None
        total.append(result)
    return body,total


def plot_contact_maps(model, interfaces, folder):
    """Compare proximal and distal FINAL states, preserving global X/Y styling.

    Each entry contains final-state ``samples`` and its ``state`` evidence.
    Inferred zero samples are permitted only for the CND-confirmed inactive
    status produced by compute_contact. No result is inferred from a blank map.
    Nominal area is the current 3D surface area, not its X/Y projected area.
    Historical junction filenames are aliases of the new final-state comparison.
    """
    import matplotlib.patches as mpatches
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    names=('proximal','distal')
    entries=[interfaces.get(name,{}) for name in names]
    pressure_sets=[np.asarray([a[1] for a in e.get('samples',[])],float)
                   for e in entries if e.get('samples') and e.get('state')]
    upper=max((float(np.max(p)) for p in pressure_sets),default=0.)
    # The all-zero case uses a labelled display scale, never a fictitious peak.
    norm=Normalize(vmin=0,vmax=upper if upper>0 else 1.)

    def area_label(value):
        return 'unavailable' if value is None or not np.isfinite(float(value)) else f'{float(value):.2f} mm²'

    for positive,base in ((False,'interface_contact_pressure_map'),
                          (True,'pressure_positive_contact_map')):
        fig,axs=plt.subplots(1,2,figsize=(12.0,6.2))
        for ax,name,entry in zip(axs,names,entries):
            state=entry.get('state',{})
            samples=entry.get('samples',[]) if state else []
            inferred=state.get('status')=='CND_CONFIRMED_INACTIVE_ECT_MISSING'
            if samples:
                xyz=np.asarray([a[0] for a in samples],float)
                pres=np.asarray([a[1] for a in samples],float)
                if positive:
                    ax.scatter(xyz[pres<=0,0],xyz[pres<=0,1],s=6,color='#d9d9d9')
                    ax.scatter(xyz[pres>0,0],xyz[pres>0,1],s=8,color='#236c99')
                else:
                    ax.scatter(xyz[:,0],xyz[:,1],c=pres,norm=norm,cmap='viridis',s=9,rasterized=True)
                if inferred:
                    ax.text(.5,.02,'CND-confirmed inactive; zero inferred, ECT absent',
                            ha='center',va='bottom',fontsize=8,transform=ax.transAxes,
                            bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
                elif state.get('missing_ect_faces',0):
                    ax.text(.5,.02,f"{state['missing_ect_faces']} faces without ECT: pressure unavailable",
                            ha='center',fontsize=8,transform=ax.transAxes)
            else:
                ax.text(.5,.5,'Pressure unavailable\nNo verified pressure samples',
                        ha='center',va='center',transform=ax.transAxes)
            ax.set_aspect('equal',adjustable='datalim')
            time=state.get('time')
            final_label='Final loading' if time is None else f'Final loading (t = {time:g})'
            ax.set_title(f'{name.capitalize()} osteotomy interface\n{final_label}',pad=30)
            ax.text(.5,1.015,'Nominal: '+area_label(state.get('nominal_quadrature_area_mm2'))+
                    ' | Active (CND): '+area_label(state.get('cnd_contact_area_mm2')),
                    ha='center',va='bottom',fontsize=9,transform=ax.transAxes)
            ax.set_xlabel('Global X (mm)');ax.set_ylabel('Global Y (mm)');ax.grid(alpha=.15)
            if not positive:
                cb=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=ax,
                                label='Normal contact pressure (MPa)',fraction=.05)
                if upper<=0:
                    cb.set_ticks([0]);cb.set_ticklabels(['0'])
        kind='pressure-positive surface projection' if positive else 'normal pressure (global X–Y view)'
        fig.suptitle(f'Model {model} | Contact integration: {kind}',y=.98)
        if positive:
            fig.legend(handles=[mpatches.Patch(color='#d9d9d9',label='Zero pressure'),
                                mpatches.Patch(color='#236c99',label='Positive pressure')],
                       loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False,fontsize=10)
        fig.tight_layout(rect=(0,.08 if positive else 0,1,.88))
        # Keep old paths for downstream users; all aliases now show BOTH final interfaces.
        primary=folder/f'final_{base}.png'
        fig.savefig(primary,dpi=300)
        from shutil import copyfile
        for prefix in ('proximal','distal'):
            copyfile(primary,folder/f'{prefix}_{base}.png')
        plt.close(fig)


def plot_contact_area(model, rows, folder):
    """Show nominal geometric area versus solver CND area; zero ≠ unavailable."""
    fig,ax=plt.subplots(figsize=(8.8,5.4))
    x=np.arange(2);nominal=[];active=[]
    for name in ('proximal','distal'):
        r=next((q for q in rows if q['junction']==name),{})
        nominal.append(r.get('nominal_geometric_interface_area_mm2'))
        active.append(r.get('cnd_active_contact_area_final_mm2'))
    biggest=max([float(v) for v in nominal+active if v is not None] or [1.])
    for j in range(2):
        if nominal[j] is not None:
            ax.bar(j-.17,float(nominal[j]),width=.34,color='#b0b0b0')
        if active[j] is not None:
            ax.bar(j+.17,float(active[j]),width=.34,color='#3d91b4')
        else:
            ax.text(j+.17,.04*biggest,'CND N/A',ha='center',fontsize=9,rotation=90)
    ax.set_xticks(x,['Proximal','Distal'])
    ax.set_ylabel('Interface surface area (mm²)')
    ax.set_title(f'Model {model} | Contact integration: nominal versus active osteotomy area')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#b0b0b0',label='Nominal geometric interface area'),
                       Patch(color='#3d91b4',label='Active contacting area (CND)')],
              loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
    ax.set_ylim(0,biggest*1.12);ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(folder/'contact_area_by_interface.png',dpi=300);plt.close(fig)


def plot_contact_contributions(model, rows, folder):
    """Plot normal contact torque, with one consistent y scale for both junctions.

    SFRIC is a scalar magnitude: a missing friction torque is UNAVAILABLE,
    not zero. Keep its explanatory note below the plot, out of the data area.
    """
    fig,axs=plt.subplots(1,2,figsize=(12.0,5.7))
    valid=[]
    for r in rows:
        for k in ('normal_torque_increment_Nm','friction_torque_increment_Nm'):
            v=r.get(k)
            if v is not None and np.isfinite(float(v)):
                valid.append(abs(float(v)))
    ylim=max(valid or [0.0]);ylim=max(ylim*1.18,1e-5)
    for ax,name in zip(axs,('proximal','distal')):
        r=next((q for q in rows if q['junction']==name),None)
        if r is None or r.get('normal_torque_increment_Nm') is None:
            ax.text(.5,.5,'Normal pressure torque unavailable',ha='center',va='center',transform=ax.transAxes)
        else:
            if r.get('friction_torque_increment_Nm') is None:
                ax.bar([0],[r['normal_torque_increment_Nm']],color='#4C78A8',
                       label='Torque from normal pressure')
            else:
                ax.bar([-.2],[r['normal_torque_increment_Nm']],width=.35,color='#4C78A8',
                       label='Torque from normal pressure')
                ax.bar([.2],[r['friction_torque_increment_Nm']],width=.35,color='#F58518',
                       label='Torque from tangential friction')
            ax.legend(loc='best',fontsize=9)
        ax.set_xticks([])
        ax.axhline(0,color='black',lw=.8)
        ax.set_ylim(-ylim,ylim)
        ax.set_title(name.capitalize()+' junction')
        ax.set_ylabel('Incremental torque about global Z (N·m)')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'Model {model} | Contact integration: normal-pressure and tangential torque')
    fig.text(.5,.03,'Tangential/friction torque is unavailable from scalar ECT SFRIC alone; unavailable does not mean zero.',
             ha='center',va='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.93))
    fig.savefig(folder/'normal_and_friction_torque_by_interface.png',dpi=300)
    plt.close(fig)


def plot_sections(model, totals, body, folder):
    sections=[r['section'] for r in totals]
    # Both torque and compressive force retained even for single-load studies.
    for metric,field,unit,tag in (('torque','increment_torque_z_Nm','N·m','torque'),
                                   ('axial_force','increment_axial_force_N','N','axial')):
        fig,ax=plt.subplots(figsize=(11.5,5.7))
        x=np.arange(len(sections));width=.33
        for i,(group,color) in enumerate((('bone_or_graft','#E7D8AB'),('implant','#888888'))):
            data=[sum(r[field] for r in body if r['section']==s and r['group']==group) for s in sections]
            ax.bar(x+((-1 if i==0 else 1)*width/2),data,width,label=group.replace('_',' ').title(),color=color)
        ax.set_xticks(x,sections,rotation=20,ha='right')
        ax.set_ylabel(f'Incremental {metric.replace("_"," ")} ({unit})')
        ax.set_title(f'Model {model} | Cross-sectional stress integration: {metric.replace("_"," " )} (signed)')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(folder/f'{tag}_component_section_load_paths.png',dpi=300);plt.close(fig)
        # Carpenter-style histogram only for equilibrium-accepted sections.
        approved=[r for r in totals if r[f'{metric}_fraction_status']=='VALID_SECTION_SPLIT']
        fig,ax=plt.subplots(figsize=(10.8,5.8))
        if approved:
            names=[r['section'] for r in approved]
            bone=[r[f'{metric}_bone_or_graft_percent'] for r in approved]
            implant=[r[f'{metric}_implant_percent'] for r in approved]
            ax.bar(names,bone,label='Host bone / graft',color='#F2E2A8')
            ax.bar(names,implant,bottom=bone,label='Plate / implant',color='#858585')
            ax.set_ylim(0,105);ax.legend()
            ax.set_ylabel('Percent of applied incremental load (%)')
            ax.tick_params(axis='x',rotation=20)
            for i,(b,im) in enumerate(zip(bone,implant)):
                if b>5:ax.text(i,b/2,f'{b:.1f}%',ha='center',va='center',fontsize=9)
                if im>5:ax.text(i,b+im/2,f'{im:.1f}%',ha='center',va='center',color='white',fontsize=9)
        else:
            ax.text(.5,.55,'No section satisfied the signed-load equilibrium check.\n'
                    '100% stacked percentages withheld to prevent a misleading chart.',
                    ha='center',va='center',transform=ax.transAxes)
            ax.set_xticks([]);ax.set_ylabel('Percent of applied incremental load (%)')
        ax.set_title(f'Model {model} | Cross-sectional stress integration: Carpenter-style {metric.replace("_"," ")}')
        fig.tight_layout();fig.savefig(folder/f'{tag}_bone_graft_vs_implant_percent.png',dpi=300);plt.close(fig)


def summary_figure(rows,folder):
    for metric,key,title in (('torque','torque_equilibrium_error_percent','Torsion'),
                             ('axial','axial_force_equilibrium_error_percent','Axial compression')):
        filtered=[r for r in rows if r.get(key) is not None]
        fig,ax=plt.subplots(figsize=(11,5.2))
        if filtered:
            names=[r['model']+':'+r['section'] for r in filtered]
            ax.bar(names,[r[key] for r in filtered]);ax.tick_params(axis='x',rotation=45)
            ax.set_ylabel('Absolute equilibrium deviation (% of specified applied load)')
            ax.grid(axis='y',alpha=.2)
        else:
            ax.text(.5,.5,'No specified nonzero load in this mode',ha='center',transform=ax.transAxes)
            ax.set_xticks([])
        ax.set_title(refinement_text(f'A–D | Cross-sectional stress integration: {title} equilibrium deviations'))
        fig.tight_layout();fig.savefig(folder/f'{metric}_section_equilibrium_comparison.png',dpi=300);plt.close(fig)


def plot_across_models(rows, folder, applied_torque_Nm=10.0, applied_axial_force_N=0.0):
    """Carpenter-style A–D comparison at a geometrically screw-free graft section.

    Never fabricate/renormalize missing models. Each model is charted only if
    its recovered signed section load closes against the specified load.
    """
    for metric,label in (("torque","Torsional moment"),("axial_force","Axial force")):
        key=f"{metric}_fraction_status"
        values={r['model']:r for r in rows if r['section']=='graft_midshaft'}
        fig,ax=plt.subplots(figsize=(10.5,5.7));x=np.arange(len(CASES))
        fractions_b=[];fractions_i=[];unavailable=[]
        for case in CASES:
            item=values.get(case)
            if item is not None and item[key]=='VALID_SECTION_SPLIT':
                fractions_b.append(item[f'{metric}_bone_or_graft_percent'])
                fractions_i.append(item[f'{metric}_implant_percent'])
            else:
                fractions_b.append(0.0);fractions_i.append(0.0);unavailable.append(case)
        ax.bar(x,fractions_b,label='Bone / graft',color='#F2E2A8',width=.64)
        ax.bar(x,fractions_i,bottom=fractions_b,label='Implant (plate and crossing screws)',color='#888888',width=.64)
        for i,case in enumerate(CASES):
            if case in unavailable:
                # For torsion-only runs the axial denominator is 0 N; this is
                # NOT an FE solver equilibrium failure. Other N/A bars may
                # reflect a failed/absent validation or unavailable section.
                ref=(applied_torque_Nm if metric=='torque' else applied_axial_force_N)
                msg='N/A\nzero applied increment' if abs(ref)<1e-12 else 'N/A\nquality check'
                ax.text(i,48,msg,ha='center',va='center',fontsize=8,rotation=90)
            else:
                
                if abs(fractions_b[i])>1e-8:ax.text(i,fractions_b[i]*.5,f'{fractions_b[i]:.1f}%',ha='center',va='center',fontsize=10)
                if abs(fractions_i[i])>8:ax.text(i,fractions_b[i]+.5*fractions_i[i],f'{fractions_i[i]:.1f}%',ha='center',va='center',fontsize=10,color='white')
        ax.set_xticks(x,list(CASES));ax.set_ylim(0,105)
        ax.set_ylabel('Percent of specified applied incremental load (%)')
        ax.set_xlabel('FE refinement model');ax.legend(loc='upper right')
        ax.set_title(refinement_text(f'A–D | Cross-sectional stress integration: {label} at graft midshaft'))
        ax.grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(folder/refinement_text(f'{metric}_carpenter_style_A_D.png'),dpi=300);plt.close(fig)


def run(studies='load_cases/torsion/studies', *, preload_time=2.,final_time=3., applied_torque_Nm=10.,
        applied_axial_force_N=0., screw_clearance_mm=3.,max_move_mm=3.,
        section_tolerance_percent=5.,strict=False,approved_cuts=None,approved_geometry=None):
    """Generate separate v9 results without modifying the accepted v8 pipeline."""
    root=Path(studies);global_out=root/'load_sharing'
    global_out.mkdir(parents=True,exist_ok=True)
    for old in global_out.glob('*.csv'):old.unlink()
    for old in global_out.glob('*.png'):old.unlink()
    all_contacts=[];all_section=[];all_body=[];errors=[]
    for model in CASES:
        folder=root/model;out=folder/'output'/'load_sharing';out.mkdir(parents=True,exist_ok=True)
        for pattern in ('*.png','*.csv','*.json'):
            for old in out.glob(pattern):old.unlink()
        rstpath=folder/'file.rst';metadata_path=folder/'plate_results.metadata.json'
        if not rstpath.exists() or not metadata_path.exists():
            raise FileNotFoundError(f'{model}: missing RST/plate metadata; run v8 first')
        metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
        fac=1000. if metadata['input_length_unit']=='m' else 1.
        sf=1e-6 if metadata['input_stress_unit']=='Pa' else 1.
        if (fac,sf) not in ((1000.,1e-6),(1.,1.)):
            # mixed unit conversions are allowed by unit audit, not by assumption.
            if metadata['input_length_unit'] not in ('m','mm') or metadata['input_stress_unit'] not in ('Pa','MPa'):
                raise ValueError(f'{model}: unsupported units')
        print(f'v9 load sharing: examining {model} original RST ...',flush=True)
        rst=reader.read_binary(rstpath,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
        mesh=rst.mesh;off=mesh._elem_off[:-1]
        k0=select_time(rst,preload_time,model);k1=select_time(rst,final_time,model)
        bodies=body_node_lists(mesh,off)
        surfaces={}
        for name,pair in DEFAULT_INTERFACE_PAIRS.items():
            pair_surfaces=[contact_surface(mesh,off,real,bodies,fac) for real in pair['real_constant_ids']]
            host=[s for s in pair_surfaces if s['body_ref']==pair['host_body_ref']]
            graft=[s for s in pair_surfaces if s['body_ref']==pair['graft_body_ref']]
            if len(host)!=1 or len(graft)!=1:raise ValueError(f'{model} {name}: unexpected contact side body refs')
            # Prefer one physical side by validated contact pair assignment.
            # Subbu observed real 14 at proximal and 23 at distal; verify at runtime.
            chosen_id=selected_contact_ids(model)[name]
            selected=next((s for s in pair_surfaces if s['real_id']==chosen_id),None)
            if selected is None:raise ValueError(f'{model} {name}: required physical side {chosen_id} absent')
            if approved_geometry is not None:
                expected=approved_geometry['signature_sources']['interface_z_ranges_mm'][name]
                actual=[float(np.min(host[0]['coords_mm'][:,2])),float(np.max(host[0]['coords_mm'][:,2]))]
                if np.max(np.abs(np.asarray(expected)-np.asarray(actual)))>0.5:
                    raise ValueError(f'{model} {name}: contact interface geometry does not match approved A within 0.5 mm')
            surfaces[name]={'host':host[0],'graft':graft[0],
                            'selected':selected,
                            'host_body_centroid_mm':np.asarray(bodies[pair['host_body_ref']]['centroid'])*fac,
                            'graft_body_centroid_mm':np.asarray(bodies[pair['graft_body_ref']]['centroid'])*fac}
        # Stable torsional origin: center of interface XY, middle of both interface Zs.
        centers=[np.mean(x['host']['coords_mm'],axis=0) for x in surfaces.values()]
        origin=np.mean(centers,axis=0);axis=np.array([0.,0.,1.])
        if approved_geometry is not None:
            # Reference point approved on A is FIXED for B-D. A changing
            # node-density-weighted centroid would change Mz if Fx/Fy exist.
            origin=np.asarray(approved_geometry['origin_global_mm'],float)
            if origin.shape!=(3,) or not np.all(np.isfinite(origin)):
                raise ValueError('Invalid approved global torque origin')
        CND,cndstatus=cnd_read(folder/'file.cnd',(preload_time,final_time),tuple(selected_contact_ids(model).values()),fac)
        if cndstatus!='PARSED_CND_42_COLUMN_LAYOUT':
            errors.append(f'{model}: {cndstatus}; actual contact area and CND force checks may be unavailable')
        if not (folder/'contact_integration_point_forces.csv').is_file():
            errors.append(f'{model}: no validated spatial force contributions; tangential and total direct interface torque UNAVAILABLE')
        needed=np.unique(np.concatenate([s['selected']['node_ids'] for s in surfaces.values()]))
        disp={}
        for k in (k0,k1):
            ids,uu,decoder=load_translations(rst,k,fac,required_nodes=needed)
            disp[k]=(ids,uu)
        # Direct contact pressure integration for both states, both junctions.
        contact_rows=[];contact_maps={}
        for name in ('proximal','distal'):
            try:
                states,maps=timed(f'{model}: {name} contact integration', compute_contact, rst,mesh,off,model,name,surfaces[name]['selected'],
                                            k0,k1,fac,sf,disp,origin,axis,CND)
                from contact_reporting import host_reporting_states
                pre,final=host_reporting_states(states, surfaces[name]['selected']['body_ref'], surfaces[name]['host']['body_ref'])
                contact_maps[name]={'samples':maps[-1],'state':final}
                row={'model':model,'junction':name,'status':'NORMAL_CONTACT_PRESSURE_ONLY',
                     'contact_side_real_id':surfaces[name]['selected']['real_id'],
                     'selected_body_ref':surfaces[name]['selected']['body_ref'],
                     'reporting_receiver_body_ref':surfaces[name]['host']['body_ref'],
                     'reporting_convention':'normal contact action on host; raw selected-side states retained',
                     'selected_to_reporting_sign':pre['selected_to_reporting_sign'],
                     'preload_time':pre['time'],'final_time':final['time'],
                     'preload_contact_data_status':pre.get('status'),
                     'final_contact_data_status':final.get('status'),
                     'normal_torque_preload_Nm':pre['normal_torque_axis_Nm'],
                     'normal_torque_final_Nm':final['normal_torque_axis_Nm'],
                     'normal_torque_increment_Nm':final['normal_torque_axis_Nm']-pre['normal_torque_axis_Nm'],
                     'normal_force_preload_axis_N':pre['normal_force_axis_N'],
                     'normal_force_final_axis_N':final['normal_force_axis_N'],
                     'normal_force_increment_axis_N':final['normal_force_axis_N']-pre['normal_force_axis_N'],
                     'normal_force_xyz_final_N':final['normal_force_xyz_N'],
                     'friction_torque_final_Nm':None,
                     'friction_torque_increment_Nm':None,
                     'total_interface_torque_final_Nm':None,
                     'total_interface_torque_increment_Nm':None,
                     'interface_torque_percent_of_applied':None,
                     'cnd_active_contact_area_final_mm2':final['cnd_contact_area_mm2'],
                     'nominal_geometric_interface_area_mm2':final['nominal_quadrature_area_mm2'],
                     'active_contact_area_proxy_mm2':final['positive_pressure_face_area_proxy_mm2'],
                     'contact_area_fraction_percent':None if final['cnd_contact_area_mm2'] is None or final['nominal_quadrature_area_mm2']==0 else 100*final['cnd_contact_area_mm2']/final['nominal_quadrature_area_mm2'],
                     'contact_area_fraction_status':'CND_ACTUAL_AREA' if final['cnd_contact_area_mm2'] is not None else 'UNAVAILABLE_REQUIRE_CND_OR_CAREA',
                     'normal_force_cnd_validation_error_percent':final['cnd_normal_force_relative_error_percent'],
                     'normal_force_cnd_validation_error_N':final['cnd_normal_force_error_N'],
                     'cnd_status':cndstatus,
                     'note':'Normal pressure reconstructed from ECT; SFRIC scalar cannot establish friction direction; total torque intentionally unreported'}
                # Optional independent integration-point force export can supply
                # actual spatial normal + tangential moment contributions. A
                # saved scalar SFRIC or aggregate .cnd alone cannot do this.
                samplefile=folder/'contact_integration_point_forces.csv'
                from contact_reporting import integrate_native_on_host
                native0,why0=integrate_native_on_host(samplefile,name,preload_time,origin,axis,surfaces[name]['host']['body_ref'])
                native1,why1=integrate_native_on_host(samplefile,name,final_time,origin,axis,surfaces[name]['host']['body_ref'])
                row['spatial_force_sample_status']=why0+' / '+why1
                if native0 is not None and native1 is not None:
                    row['normal_torque_increment_Nm']=native1['normal_torque_axis_Nm']-native0['normal_torque_axis_Nm']
                    row['normal_torque_final_Nm']=native1['normal_torque_axis_Nm']
                    row['friction_torque_final_Nm']=native1['tangential_torque_axis_Nm']
                    row['friction_torque_increment_Nm']=native1['tangential_torque_axis_Nm']-native0['tangential_torque_axis_Nm']
                    row['total_interface_torque_final_Nm']=native1['total_torque_axis_Nm']
                    row['total_interface_torque_increment_Nm']=native1['total_torque_axis_Nm']-native0['total_torque_axis_Nm']
                    row['interface_torque_percent_of_applied']=signed_fraction(row['total_interface_torque_increment_Nm'],applied_torque_Nm)
                    row['status']='OPTIONAL_SPATIAL_FORCE_EXPORT_PENDING_SOLVER_VALIDATION'
                    if final.get('cnd_normal_force_N') is not None:
                        ref=np.asarray(final['cnd_normal_force_N'])
                        row['native_cnd_normal_force_mismatch_percent']=None if np.linalg.norm(ref)<1e-9 else 100*np.linalg.norm(np.asarray(native1['normal_force_xyz_N'])-ref)/np.linalg.norm(ref)
                if final['cnd_normal_force_relative_error_percent'] is not None and final['cnd_normal_force_relative_error_percent']>5:
                    errors.append(model+' '+name+': CND pressure-force discrepancy >5%')
                contact_rows.append(row)
                savecsv(out/f'{name}_pressure_state_details.csv',states)
            except Exception as exc:
                issue=f'{model} {name} contact integration: {type(exc).__name__}: {exc}'
                print('WARNING',issue,flush=True);errors.append(issue)
                contact_rows.append({'model':model,'junction':name,'status':'UNAVAILABLE', 'error':issue})
        timed(f'{model}: contact map figures', plot_contact_maps, model,contact_maps,out)
        from publication_views import write_contact_views
        write_contact_views(model,surfaces,contact_maps,out,SETTINGS,rst,mesh,k1,fac,sf,disp)
        plot_contact_contributions(model,contact_rows,out)
        plot_contact_area(model,contact_rows,out)
        all_contacts.extend(contact_rows)
        savecsv(out/'interface_contact_integrals.csv',contact_rows)

        # Screw-free section selection uses reference geometry, independently
        # of stresses, so this never targets artificial screw-engagement peaks.
        totals=[];body=[]
        try:
            screw_z=screw_intervals(mesh,off,fac)
            valid_z=np.asarray(mesh.nodes[:,2])*fac
            if approved_cuts is not None:
                # V11 mandatory review: reference A's EXACT three cuts are applied
                # to all refinements. No independent per-case automatic shifting.
                cuts=[dict(c) for c in approved_cuts]
                verify_cut_positions(cuts,mesh,off,fac,screw_clearance_mm,
                                     (float(valid_z.min()),float(valid_z.max())),bodies=bodies)
                cut_errors=[]
            else:
                # Retain legacy v9 API for standalone backward compatibility.
                cuts,cut_errors=pick_cut_positions(surfaces,screw_z,(float(valid_z.min()),float(valid_z.max())),
                                                    clearance_mm=screw_clearance_mm)
            for issue in cut_errors:errors.append(model+' '+issue)
            if not cuts:raise ValueError('No screw-free sections: provide a physically suitable set of geometric cut locations')
            # Verify reference section positions are at least requested distance from screws.
            rows,decoders=timed(f'{model}: section stress integration', recover_sections, rst,mesh,off,cuts,k0,k1,fac,sf,origin,max_move_mm=max_move_mm)
            body,totals=section_table(rows,cuts,k0,k1,applied_axial_force_N,applied_torque_Nm,section_tolerance_percent)
            for r in body:r['model']=model
            for r in totals:r['model']=model
            savecsv(out/'section_body_resultants.csv',rows)
            savecsv(out/'section_increment_by_body.csv',body)
            savecsv(out/'section_equilibrium.csv',totals)
            savecsv(out/'selected_section_geometry.csv',cuts)
            plot_sections(model,totals,body,out)
            all_body.extend(body);all_section.extend(totals)
        except Exception as exc:
            issue=f'{model} section integration: {type(exc).__name__}: {exc}'
            print('WARNING',issue,flush=True);errors.append(issue)
            savecsv(out/'section_equilibrium.csv',[{'model':model,'status':'UNAVAILABLE','error':issue}])
            cuts=[];decoders={}

        # Support-reaction independent check, retains signed force and moment.
        reactions={}
        for k in (k0,k1):
            rr,msg=reac_state(rst,mesh,k,fac,origin)
            reactions[str(k)]={'data':rr,'status':msg}
        if all(reactions[str(k)]['data'] is not None for k in (k0,k1)):
            a=reactions[str(k0)]['data'];b=reactions[str(k1)]['data']
            dF=np.asarray(b['force_xyz_N'])-np.asarray(a['force_xyz_N'])
            dM=np.asarray(b['moment_xyz_Nm'])-np.asarray(a['moment_xyz_Nm'])
            reactions['increment']={'force_xyz_N':dF,'moment_xyz_Nm':dM,
                                    'force_z_N':float(dF[2]),'torque_z_Nm':float(dM[2]),
                                    'axial_force_support_equilibrium_error_percent':balance_percent(-dF[2],applied_axial_force_N),
                                    'torque_support_equilibrium_error_percent':balance_percent(-dM[2],applied_torque_Nm)}
            for metric,key in [('axial','axial_force_support_equilibrium_error_percent'),('torsion','torque_support_equilibrium_error_percent')]:
                val=reactions['increment'][key]
                if val is not None and val>section_tolerance_percent:
                    errors.append(f'{model}: {metric} reaction balance error {val:.2f}% exceeds {section_tolerance_percent}%')
        else:errors.append(f'{model}: saved support RF absent or unrecognized; support-reaction validation unavailable')
        # Compare each recovered section directly with the independent saved
        # support reaction resultant for both compression and torsion. A cut
        # should transmit approximately the opposite of the support reaction
        # increment, in a common reference frame and sign convention.
        if 'totals' in locals() and isinstance(totals,list):
            rfi=reactions.get('increment')
            for row in totals:
                if rfi is None:
                    row['section_vs_support_axial_error_percent']=None
                    row['section_vs_support_torque_error_percent']=None
                    row['section_vs_support_status']='UNAVAILABLE_SAVED_RF'
                    continue
                ff=float(row['increment_axial_force_N'])
                mm=float(row['increment_torque_z_Nm'])
                row['section_vs_support_axial_error_percent']=(None if not applied_axial_force_N else
                    100*abs(ff+float(rfi['force_z_N']))/abs(applied_axial_force_N))
                row['section_vs_support_torque_error_percent']=(None if not applied_torque_Nm else
                    100*abs(mm+float(rfi['torque_z_Nm']))/abs(applied_torque_Nm))
                row['section_vs_support_status']='DERIVED_FROM_SAVED_RF'
                for metric,field in (('axial_force','section_vs_support_axial_error_percent'),
                                     ('torque','section_vs_support_torque_error_percent')):
                    err=row[field]
                    if err is not None and err>section_tolerance_percent:
                        # Withhold previously calculated 100%-stacked chart
                        # numbers when the independent reaction check fails.
                        row[f'{metric}_fraction_status']='DO_NOT_NORMALIZE_REACTION_DISAGREEMENT'
                        row[f'{metric}_bone_or_graft_percent']=None
                        row[f'{metric}_implant_percent']=None
                        errors.append(f'{model} {row["section"]}: section/support {metric} mismatch {err:.2f}%')
            # Re-export updated section equilibrium. Cross-model summary later
            # uses the SAME mutated row objects.
            savecsv(out/'section_equilibrium.csv',totals)
            # Regenerate charts if the independent support check withdrew any
            # stacked result, avoiding a stale pre-reaction percentage plot.
            if 'body' in locals() and isinstance(body,list):plot_sections(model,totals,body,out)
        savecsv(out/'support_reaction_validation.csv',[{'model':model,**serializable(reactions)}])
        audit={'model':model,'status':'PARTIAL_RECONSTRUCTION_REQUIRES_VERIFICATION',
               'source_rst':str(rstpath),'source_cnd':str(folder/'file.cnd'),
               'source_dsdat':str(folder/'ds.dat'),
               'reference_state':SETTINGS.get('reference_state','saved_preload'),'reference_time':preload_time,'locked_preload_time':preload_time,'final_time':final_time,
               'source_length_unit':metadata['input_length_unit'],
               'source_stress_unit':metadata['input_stress_unit'],
               'origin_global_mm':origin,'axis_global':[0,0,1],
               'user_specified_applied_torque_Nm':applied_torque_Nm,
               'user_specified_applied_axial_force_N':applied_axial_force_N,
               'applied_load_verification':'CLI LOAD REFERENCES ONLY; check against ds.dat Mechanical and saved RF',
               'contact_source':'Saved CONTA174 ECT reconstructed corner pressure and scalar friction, one physical contact side',
               'section_source':'Saved SOLID187 ENS recovered four corner stresses, current geometry, subdivision depth2',
               'cnd_status':cndstatus,'sections':cuts,'section_displacement_decoders':decoders,
               'reaction_validation':reactions,
               'fatal_or_quality_warnings':[x for x in errors if x.startswith(model)],
               'unavailable_metrics':['contact tangential torque without spatial tangential force vectors',
                   'exact total interface contact torque',
                   'solver Gauss-point traction moment',
                   'validated actual contact area unless CND CAREA exists'],
               'limitations':['External load is user-specified, not automatically verified by input history',
                    'Section integration is a recovered-stress reconstruction, not native ANSYS element force summation',
                    'No screw engagement regions used for section comparison; identified from true screw-solid extent',
                    'CND 42-column format and ECT data layout based on SYS-8 pilot; verify each RST',
                    'Contact pressure normal orientation is NOT automatically flipped to force CND agreement',
                    'Large deformation current-section Eulerian stress integration; REF plane cuts scanned with margin',
                    'Global Z section moments depend on XY reference origin if net transverse force is present',
                    'Comparison with support RF and Mechanical must precede manuscript use']}
        (out/'load_sharing_audit.json').write_text(json.dumps(serializable(audit),indent=2),encoding='utf-8')
        source_fields=[
            {'source':'file.rst / CONTA174 ECT','field':'PRES, SFRIC, STAT (observed 4x10+1)','availability':'RECOVERED_OR_FLAGGED_IN_CONTACT_CSV', 'use':'normal pressure, friction magnitude/contact flags','limitation':'friction direction absent'},
            {'source':'file.cnd','field':'pair CFN/CFS forces and area','availability':cndstatus,'use':'force/area validation','limitation':'no spatial moment integral'},
            {'source':'file.rst / SOLID187 ENS','field':'4 recovered corner Cauchy tensors','availability':'CHECK_SECTION_EQUILIBRIUM_CSV', 'use':'section force/moment integrals','limitation':'not native Gauss point integration'},
            {'source':'file.rst / NSL','field':'nodal translations','availability':'USED_FOR_CONTACT_AND_SECTIONS', 'use':'current/deformed geometry','limitation':'compressed binary, strict decode'},
            {'source':'file.rst / RF','field':'nodal reaction forces','availability':' / '.join(reactions[str(k)]['status'] for k in (k0,k1)), 'use':'support force/moment equilibrium','limitation':'missing pilot nodes or reaction DOFs possible'},
            {'source':'ds.dat / solver history','field':'/UNITS and applied load tables','availability':'UNIT_AUDITED_BY_V8; APPLIED_LOAD_UNVERIFIED', 'use':'physical units and applied load setup','limitation':'v9 denominators come from user CLI, not auto-extracted history'},
            {'source':'optional contact_integration_point_forces.csv','field':'nonoverlapping normal and tangential spatial force contributions','availability':'PRESENT' if (folder/'contact_integration_point_forces.csv').exists() else 'ABSENT', 'use':'direct spatial friction/contact torque','limitation':'must be independently validated and not duplicated contact-element neighborhood forces'}]
        savecsv(out/'source_field_audit.csv',source_fields)
        del rst
    savecsv(global_out/'interface_contact_summary.csv',all_contacts)
    savecsv(global_out/'section_component_summary.csv',all_body)
    savecsv(global_out/'section_equilibrium_summary.csv',all_section)
    savecsv(global_out/'warnings.csv',[{'issue':x} for x in errors])
    summary_figure(all_section,global_out)
    plot_across_models(all_section,global_out,applied_torque_Nm,applied_axial_force_N)
    print(f'v9: load-sharing results and warnings saved in {global_out}',flush=True)
    if errors:
        print(f'v9: {len(errors)} WARNING(S); inspect warnings.csv. Do NOT use unavailable values or invalid percentage charts.',flush=True)
        if strict:raise RuntimeError('v9 strict mode: warnings in load sharing outputs')
    return {'contact':all_contacts,'sections':all_section,'warnings':errors}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies',default='load_cases/torsion/studies');p.add_argument('--preload-time',type=float,default=2.)
    p.add_argument('--final-time',type=float,default=3.)
    p.add_argument('--applied-torque-Nm',type=float,default=10.)
    p.add_argument('--applied-axial-force-N',type=float,default=0.)
    p.add_argument('--screw-clearance-mm',type=float,default=3.)
    p.add_argument('--max-move-mm',type=float,default=3.)
    p.add_argument('--section-tolerance-percent',type=float,default=5.)
    p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    run(a.studies,preload_time=a.preload_time,final_time=a.final_time,
        applied_torque_Nm=a.applied_torque_Nm,applied_axial_force_N=a.applied_axial_force_N,
        screw_clearance_mm=a.screw_clearance_mm,max_move_mm=a.max_move_mm,
        section_tolerance_percent=a.section_tolerance_percent,strict=a.strict)
