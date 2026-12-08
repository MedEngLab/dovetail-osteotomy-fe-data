"""V11 Carpenter-style signed load sharing and readable one-metric-per-column tables.

The reporting layer is intentionally downstream of v9/v10. It never changes
stress integration, micromotion, section-resultant or contact calculations.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)
import csv,json,math,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BONE='#F2E2A8'; IMPLANT='#858585'
SECTIONS=('proximal_host','distal_host','graft_midshaft')
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.titlesize':12,
                     'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10})


def readcsv(path):
    if not Path(path).exists():return []
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def numeric(v):
    try:
        value=float(v)
        return value if math.isfinite(value) else None
    except (ValueError,TypeError):return None


def sumgroup(rows,section,field):
    subset=[r for r in rows if r.get('section')==section]
    out=[]
    for group in ('bone_or_graft','implant'):
        values=[numeric(r.get(field)) for r in subset if r['group']==group]
        if not values or any(v is None for v in values):return None
        out.append(sum(values))
    return out


def pair_bar_chart(category, bone, implant, applied, unit, title, output, *, percent=False, statuses=None,
                   model_axis=False, within_section=False):
    """Plot bone and implant contributions with readable labels.

    When within_section=True, the bars are normalized to the recovered section
    total, not to the specified applied load. In that case the percentages are
    descriptive section splits rather than equilibrium checks.
    """
    labels=list(category);n=len(labels);x=np.arange(n);width=.56
    b=np.asarray([float('nan') if v is None else float(v) for v in bone],dtype=float)
    i=np.asarray([float('nan') if v is None else float(v) for v in implant],dtype=float)
    if within_section:
        for j in range(n):
            if np.isfinite(b[j]) and np.isfinite(i[j]) and b[j]*i[j]>=0 and abs(b[j]+i[j])>1e-12:
                denom=b[j]+i[j];b[j]=100*b[j]/denom;i[j]=100*i[j]/denom
            else:
                b[j]=np.nan;i[j]=np.nan
    elif percent:
        if not applied:
            b[:]=np.nan;i[:]=np.nan
        else:
            b=b/float(applied)*100.;i=i/float(applied)*100.
    fig,ax=plt.subplots(figsize=(max(7.8,n*1.65+3.4),5.8))
    for j in range(n):
        if not np.isfinite(b[j]) or not np.isfinite(i[j]):
            ax.text(j,0,'N/A',ha='center',va='center',fontsize=9)
            continue
        if b[j]>=0 and i[j]>=0:
            ax.bar(j,b[j],width,color=BONE,label='Bone' if j==0 else None)
            ax.bar(j,i[j],width,bottom=b[j],color=IMPLANT,label='Implant' if j==0 else None)
            bone_xy=(j,b[j]/2); impl_xy=(j,b[j]+i[j]/2)
        else:
            ax.bar(j-width/4,b[j],width/2,color=BONE,label='Bone' if j==0 else None)
            ax.bar(j+width/4,i[j],width/2,color=IMPLANT,label='Implant' if j==0 else None)
            bone_xy=(j-width/4,b[j]/2); impl_xy=(j+width/4,i[j]/2)
        bone_txt=f'{b[j]:.1f}%' if (within_section or percent) else f'{b[j]:.2f}'
        impl_txt=f'{i[j]:.1f}%' if (within_section or percent) else f'{i[j]:.2f}'
        # No label for mathematically zero or visually negligible bars.
        if abs(b[j]) >= 1e-8:
            ax.text(*bone_xy,bone_txt,ha='center',va='center',fontsize=9)
        if abs(i[j]) >= 1e-8:
            ax.text(*impl_xy,impl_txt,ha='center',va='center',fontsize=9)
    # V13: remove the applied-load dashed reference line from these panels.
    ax.axhline(0,color='#333333',lw=.8)
    ax.set_xticks(x,labels)
    ax.set_xlabel('FE refinement model' if model_axis else 'Cross-sectional integration plane (global Z)')
    ax.set_ylabel('Recovered-section shares (%)' if within_section else
                  'Percent of specified applied incremental load (%)' if percent else
                  f'Incremental {"torque about global Z" if unit=="N·m" else "axial force along global Z"} ({unit})')
    ax.set_title('Cross-sectional stress integration | ' + title)
    ax.grid(axis='y',alpha=.17)
    from matplotlib.patches import Patch
    handles=[Patch(color=BONE,label='Bone'),Patch(color=IMPLANT,label='Implant')]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.015,1),frameon=False)
    fig.tight_layout();Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=300);plt.close(fig)


def flattened(row):
    """Expand nested JSON vectors/records to individual columns, never one JSON cell."""
    out={}
    def recur(key,value,depth=0):
        if depth>5:
            out[key+'_text']=str(value);return
        if isinstance(value,str) and value.lstrip().startswith(('{','[')):
            try:value=json.loads(value)
            except (ValueError,TypeError):pass
        if isinstance(value,dict):
            for k,v in value.items():recur(f'{key}_{k}',v,depth+1)
        elif isinstance(value,(list,tuple)):
            if len(value)>45:
                out[key+'_count']=len(value)
                out[key+'_text']='List too long; inspect original raw CSV or JSON'
            else:
                postfix=('x','y','z') if len(value)==3 else tuple(str(i+1) for i in range(len(value)))
                for k,v in zip(postfix,value):recur(f'{key}_{k}',v,depth+1)
        else:
            out[key]=value
    for k,v in row.items():recur(k,v)
    return out


def writecsv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) if rows else ['status']
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def clean_tabular_sources(root):
    """Copy originals to raw_csv/ and replace JSON-packed cells with flat columns.

    Run AFTER v10 has finished reading v9 CSVs, never before validation.
    This step also avoids a stale presentation from a previous run.
    """
    manifest=[];targets=[]
    for model in CASES:
        targets+=list((root/model/'output'/'load_sharing').glob('*.csv'))
        targets+=list((root/model/'output'/'load_sharing'/'validation_v10').glob('*.csv'))
    targets+=list((root/'load_sharing').glob('*.csv'))
    targets+=list((root/'load_sharing'/'validation_v10').glob('*.csv'))
    for path in targets:
        if '/raw_csv/' in path.as_posix() or path.name.startswith('v11_'):continue
        before=readcsv(path)
        if not before:continue
        expanded=[flattened(row) for row in before]
        flatfields=set(k for row in expanded for k in row)
        oldfields=set(before[0].keys())
        if flatfields==oldfields:continue
        backup=path.parent/'raw_csv'/path.name
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,backup)
        writecsv(path,expanded)
        manifest.append({'file':str(path),'raw_backup':str(backup),
                         'columns_before':len(oldfields),'columns_after':len(flatfields)})
    writecsv(root/'load_sharing'/'v11_flat_table_manifest.csv',manifest or [{'status':'NO_NESTED_CSV_FIELDS_DETECTED'}])
    return manifest


def run(studies='load_cases/torsion/studies',applied_torque_Nm=10.,applied_axial_force_N=0.):
    root=Path(studies);global_dir=root/'load_sharing';global_dir.mkdir(parents=True,exist_ok=True)
    cases={}
    for model in CASES:
        folder=root/model/'output'/'load_sharing'
        cases[model]=dict(body=readcsv(folder/'section_increment_by_body.csv'),
                          section=readcsv(folder/'section_equilibrium.csv'))
    summary=[]
    for metric,field,applied,unit,name in (
        ('torque','increment_torque_z_Nm',applied_torque_Nm,'N·m','Torque about global Z'),
        ('axial_force','increment_axial_force_N',applied_axial_force_N,'N','Axial force along global Z'),
    ):
        for model in CASES:
            file=root/model/'output'/'load_sharing'
            target=file/'v11_figures';target.mkdir(parents=True,exist_ok=True)
            if metric=='torque':
                for old in target.glob('*.png'):old.unlink()
            amounts=[sumgroup(cases[model]['body'],section,field) for section in SECTIONS]
            bones=[v[0] if v else None for v in amounts]
            implants=[v[1] if v else None for v in amounts]
            statuses=[next((r.get(metric+'_fraction_status','') for r in cases[model]['section']
                            if r['section']==s),'UNAVAILABLE') for s in SECTIONS]
            for sections,bb,ii,tag in ((SECTIONS,bones,implants,'sections'),
                                      (('graft_midshaft',),bones[-1:],implants[-1:],'graft_midshaft_only')):
                if not applied:continue
                for pct,fmt in ((True,'percent'),(False,'actual')):
                    pair_bar_chart(sections,bb,ii,applied,unit,
                                   f'Model {model} | {name} | {tag.replace("_"," ")}',
                                   target/f'{metric}_{tag}_{fmt}.png',percent=pct,
                                   statuses=statuses if tag=='sections' else statuses[-1:])
            # Optional separate 100%-of-recovered-section composition display.
            # Unlike applied-load percentages, this can algebraically sum to 100
            # even with poor equilibrium; title and ylabel explicitly distinguish.
            if applied:
                pair_bar_chart(SECTIONS,bones,implants,applied,unit,
                    f'Model {model} | Recovered-section shares | {name}',
                    target/f'{metric}_sections_within_section_percent.png',within_section=True,statuses=statuses)
                # Additional graft-midshaft-only composition chart; the legacy
                # all-three-section chart is left available.
                pair_bar_chart(['graft_midshaft'],bones[-1:],implants[-1:],applied,unit,
                    f'Model {model} | Graft midshaft | Recovered-section shares | {name}',
                    target/f'{metric}_graft_midshaft_within_section_percent.png',
                    within_section=True,statuses=statuses[-1:])
            # Explicit graft-solid vs plate-solid (not other implants) at midshaft.
            mid=cases[model]['body'];graft=sum(numeric(x[field]) or 0 for x in mid if x['section']=='graft_midshaft' and x['body_ref']=='3')
            plate=sum(numeric(x[field]) or 0 for x in mid if x['section']=='graft_midshaft' and x['body_ref']=='4')
            if applied:
                for pct,fmt in ((True,'percent'),(False,'actual')):
                    pair_bar_chart(['graft_midshaft'],[graft],[plate],applied,unit,
                        f'Model {model} | Graft and plate ONLY | {name}',
                        target/f'{metric}_graft_vs_plate_only_{fmt}.png',percent=pct,
                        statuses=statuses[-1:])
            for s,amt,status in zip(SECTIONS,amounts,statuses):
                summary.append({'model':model,'metric':metric,'section':s,'axis':'global +Z',
                                'unit':unit,'applied_increment':applied,
                                'bone_signed':None if amt is None else amt[0],
                                'implant_signed':None if amt is None else amt[1],
                                'total_signed':None if amt is None else amt[0]+amt[1],
                                'total_vs_applied_difference':None if amt is None else amt[0]+amt[1]-applied,
                                'bone_percent_applied':None if amt is None or not applied else 100*amt[0]/applied,
                                'implant_percent_applied':None if amt is None or not applied else 100*amt[1]/applied,
                                'sum_percent_applied':None if amt is None or not applied else 100*sum(amt)/applied,
                                'bone_percent_section_total':None if amt is None or abs(sum(amt))<1e-12 else 100*amt[0]/sum(amt),
                                'implant_percent_section_total':None if amt is None or abs(sum(amt))<1e-12 else 100*amt[1]/sum(amt),
                                'equilibrium_status':status})
        # Across A-D at graft midshaft: overwrite the legacy figure with proper names.
        if not applied:
            for old in (global_dir/refinement_text(f'{metric}_carpenter_style_A_D.png'),
                        global_dir/refinement_text(f'{metric}_carpenter_style_A_D_actual.png'),
                        global_dir/refinement_text(f'{metric}_carpenter_style_A_D_within_section_percent.png')):
                old.unlink(missing_ok=True)
        if applied:
            shares=[sumgroup(cases[m]['body'],'graft_midshaft',field) for m in CASES]
            statuses=[next((r.get(metric+'_fraction_status','') for r in cases[m]['section']
                            if r['section']=='graft_midshaft'),'UNAVAILABLE') for m in CASES]
            bone=[z[0] if z else None for z in shares]
            implant=[z[1] if z else None for z in shares]
            pair_bar_chart(list(CASES),bone,implant,applied,unit,
                refinement_text(f'A–D | Graft midshaft | {name}'),global_dir/refinement_text(f'{metric}_carpenter_style_A_D.png'),
                percent=True,statuses=statuses,model_axis=True)
            pair_bar_chart(list(CASES),bone,implant,applied,unit,
                refinement_text(f'A–D | Graft midshaft | {name}'),global_dir/refinement_text(f'{metric}_carpenter_style_A_D_actual.png'),
                percent=False,statuses=statuses,model_axis=True)
            pair_bar_chart(list(CASES),bone,implant,applied,unit,
                refinement_text(f'A–D | Graft midshaft | Recovered-section shares'),
                global_dir/refinement_text(f'{metric}_carpenter_style_A_D_within_section_percent.png'),
                within_section=True,statuses=statuses,model_axis=True)
    writecsv(global_dir/'v11_carpenter_load_sharing_flat.csv',summary)
    manifest=clean_tabular_sources(root)
    print(f'v11: generated readable Carpenter-style figures and expanded {len(manifest)} nested CSVs')
    return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--studies',default='load_cases/torsion/studies')
    p.add_argument('--applied-torque-Nm',type=float,default=10.)
    p.add_argument('--applied-axial-force-N',type=float,default=0.)
    a=p.parse_args();run(a.studies,a.applied_torque_Nm,a.applied_axial_force_N)
