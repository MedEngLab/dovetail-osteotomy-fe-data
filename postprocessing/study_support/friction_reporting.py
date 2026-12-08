"""Publication figures, comprehensive tables, interpretation and manuscript draft.

Reports contain measured numbers only. Deterministic three-point comparisons
have no significance tests, fitted response model or inferred missing values.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .friction_sensitivity import (CASES, finite, metrics, percentage_change,
                                  qualified_section_split, read_csv, save_csv, save_json)

COLORS = ('#E45756','#4C78A8','#54A24B','#B279A2','#F58518','#72B7B2','#9D755D','#FF9DA6')
TORQUE_SECTION_FIGURE = 'torque_carpenter_style_A_sys-11_mu0p6.png'


def torque_section_shares(rows, tolerance=5.):
    """Normalize accepted components by their transmitted section total.

    Applied-load closure, geometric refinement and independent support-RF checks
    remain prerequisites. This display conversion never rewrites source moments,
    applied-load percentages or equilibrium errors in the numerical tables.
    """
    result = []
    for mu, case in CASES:
        matching = [r for r in rows if r.get('model')==case and r.get('section')=='graft_midshaft']
        split = qualified_section_split(matching[0],tolerance) if len(matching)==1 else None
        row = {'mu':mu,'case':case,'bone_torque_Nm':None,'implant_torque_Nm':None,
               'transmitted_section_torque_Nm':None,'bone_percent_transmitted':None,
               'implant_percent_transmitted':None,'status':'UNAVAILABLE_OR_FAILED_SECTION_CHECKS'}
        if split is not None:
            bone,implant = split; total = bone+implant
            bone_percent = 100*bone/total
            row.update(bone_torque_Nm=bone,implant_torque_Nm=implant,
                       transmitted_section_torque_Nm=total,bone_percent_transmitted=bone_percent,
                       implant_percent_transmitted=100.-bone_percent,status='ACCEPTED_SECTION_SPLIT')
        result.append(row)
    return result


def torque_section_share_figure(study, settings=None):
    """Refresh only the requested 100% stacked figure and supplementary copy.

    Retain the established filename for existing links; labels identify friction
    coefficient cases rather than FE refinements. No native extraction is run.
    """
    from matplotlib.patches import Patch
    study = Path(study)
    source = study/'load_sharing/section_equilibrium_summary.csv'
    if not source.is_file():
        return None
    tolerance = (settings or {}).get('equilibrium_tolerance_percent',5.)
    rows = torque_section_shares(read_csv(source),tolerance)
    path = study/'load_sharing'/TORQUE_SECTION_FIGURE
    bone_color,implant_color = '#F2E2A8','#888888'
    with plt.rc_context({'font.family':'Arial','font.size':11,'axes.titlesize':12}):
        fig,ax = plt.subplots(figsize=(10.5,5.7))
        # Reserve a separate right-hand column for the legend.
        fig.subplots_adjust(left=.105,right=.825,bottom=.155,top=.86)
        for x,row in enumerate(rows):
            b,i = row['bone_percent_transmitted'],row['implant_percent_transmitted']
            if b is None or i is None:
                ax.text(x,50,'N/A\nquality check',ha='center',va='center',fontsize=10)
                continue
            ax.bar(x,b,width=.64,color=bone_color)
            ax.bar(x,i,width=.64,bottom=b,color=implant_color)
            # Label every valid segment, including implants below the old 8% cutoff.
            # Complementary one-decimal labels also add to exactly 100.0%.
            displayed_bone = round(b,1)
            ax.text(x,b/2,f'{displayed_bone:.1f}%',ha='center',va='center',fontsize=10,color='black')
            ax.text(x,b+i/2,f'{100-displayed_bone:.1f}%',ha='center',va='center',fontsize=10,color='white')
        ax.set_xticks(np.arange(len(rows)),[f'{r["mu"]:.1f}' for r in rows])
        ax.set(xlabel='Frictional coefficient',ylabel='Percent of transmitted torsional load (%)',ylim=(0,105))
        ax.set_yticks([0,20,40,60,80,100])
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
        ax.legend(handles=[Patch(color=bone_color,label='Bone'),Patch(color=implant_color,label='Implant')],
                  loc='upper left',bbox_to_anchor=(1.025,1),borderaxespad=0,frameon=False)
        fig.suptitle('Cross-sectional stress integration: Torsional moment at graft midshaft',fontsize=12,y=.955)
        fig.savefig(path,dpi=300);plt.close(fig)
    supplementary = study/'figures for supplementary materials'/TORQUE_SECTION_FIGURE
    supplementary.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,supplementary)
    save_csv(study/'results/torque_carpenter_style_section_shares.csv',rows)
    return {'file':TORQUE_SECTION_FIGURE,
            'metric_keys':'midshaft_graft_increment_torque_Nm;midshaft_implant_increment_torque_Nm',
            'data':'100% of accepted transmitted section total; existing equilibrium/refinement/support-RF gates retained'}


def line_figure(path, cases, keys, labels, title, ylabel, changes=False):
    """Missing points are NaN gaps, not points on the zero axis."""
    plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.titlesize':12,
                         'savefig.dpi':300,'figure.dpi':100})
    fig, ax = plt.subplots(figsize=(7.4,4.8),constrained_layout=True)
    x = np.array([c['mu'] for c in cases])
    ref = next(c for c in cases if c['mu']==.4)
    any_finite = False
    for i,(key,label) in enumerate(zip(keys,labels)):
        values = [c['metrics'].get(key) for c in cases]
        if changes:
            values = [percentage_change(v,ref['metrics'].get(key)) for v in values]
        y = np.array([finite(v) if finite(v) is not None else np.nan for v in values])
        any_finite |= bool(np.isfinite(y).any())
        ax.plot(x,y,'o-',label=label,color=COLORS[i%len(COLORS)],linewidth=1.8,markersize=6)
    ax.set_xticks([.2,.4,.6],['0.2','0.4','0.6'])
    ax.set_xlim(.17,.63)
    ax.set(xlabel='Friction coefficient μ',ylabel=ylabel,title=title)
    ax.axvline(.4,color='#888888',linestyle=':',alpha=.45,linewidth=1)
    ax.grid(alpha=.2)
    if not any_finite:
        ax.set_yticks([])
        ax.text(.5,.5,'Unavailable — see validation report',transform=ax.transAxes,ha='center',va='center',fontsize=11)
    elif len(keys)>1:
        ax.legend(frameon=False,loc='best',fontsize=10)
    fig.savefig(path,dpi=300); plt.close(fig)


def comparison_figures(out, cases):
    labels = metrics(); generated = []
    grouped = set()
    for key in labels:
        if key in grouped:
            continue
        if key.startswith(('proximal_','distal_')):
            suffix = key.split('_',1)[1]
            keys = [j+'_'+suffix for j in ('proximal','distal')]
            names = ['Proximal','Distal']; name = suffix
        else:
            keys = [key]; names = [labels[key]]; name = key
        grouped.update(keys)
        path = out/(name+'.png')
        line_figure(path,cases,keys,names,labels[key],labels[key])
        generated.append({'file':str(path.name),'metric_keys':';'.join(keys),'data':'Calculated values or explicit unavailable panel'})
    for name,keys,names,title in (
        ('stiffness_change',['torsional_stiffness_Nm_per_rad'],['Stiffness'],'Torsional stiffness sensitivity'),
        ('tangential_max_change',[j+'_tangential_max_mm' for j in ('proximal','distal')],['Proximal','Distal'],'Maximum tangential micromotion sensitivity'),
        ('tangential_p95_change',[j+'_tangential_p95_mm' for j in ('proximal','distal')],['Proximal','Distal'],'95th-percentile tangential micromotion sensitivity'),
        ('normal_opening_change',[j+'_normal_opening_max_mm' for j in ('proximal','distal')],['Proximal','Distal'],'Normal opening increment sensitivity'),
        ('highest_regional_stress_change',['highest_regional_mean_MPa'],['Highest regional stress'],'Highest regional plate stress sensitivity'),
        ('contact_area_change',[j+'_active_area_mm2' for j in ('proximal','distal')],['Proximal','Distal'],'Active contact area sensitivity'),
    ):
        path = out/(name+'.png')
        line_figure(path,cases,keys,names,title,'Change relative to μ = 0.4 (%)',changes=True)
        generated.append({'file':path.name,'metric_keys':';'.join(keys),'data':'Percentage change; zero/unknown references undefined'})
    path = out/'graft_midshaft_torque_load_sharing.png'
    keys = ['midshaft_graft_increment_torque_Nm','midshaft_implant_increment_torque_Nm']
    line_figure(path,cases,keys,['Bone/graft','Implant'],'Graft-midshaft incremental torque sharing','Incremental torque (Nm)')
    generated.append({'file':path.name,'metric_keys':';'.join(keys),'data':'Only accepted section/refinement/equilibrium/RF checks'})
    return generated


def spatial_stress(study, case, path, vmax):
    """Use the established camera and stress colour map on saved SOLID187 cells."""
    import pyvista as pv
    from .figure_style import camera,stress_cmap,stamp_png
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    folder = study/case['case']; mesh = pv.read(folder/'plate_results.vtu')
    cmap = stress_cmap(); plotter = pv.Plotter(off_screen=True,window_size=(1500,1400))
    plotter.set_background('white')
    plotter.add_mesh(mesh,scalars='von_mises_MPa',clim=(0,vmax),cmap=cmap,show_scalar_bar=False,lighting=False)
    plotter.add_axes(xlabel='Global X',ylabel='Global Y',zlabel='Global Z'); camera(plotter)
    image = plotter.screenshot(return_img=True); plotter.close()
    fig,ax = plt.subplots(figsize=(6.8,6.5),constrained_layout=True)
    ax.imshow(image); ax.axis('off'); ax.set_title(f'Dovetail plate stress | μ = {case["mu"]:.1f}')
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,vmax),cmap=cmap),ax=ax,shrink=.72,extend='max')
    cb.set_label('von Mises stress (MPa)')
    fig.savefig(path,dpi=300); plt.close(fig); stamp_png(path)


def collect_spatial(study, cases, out):
    manifest = []
    style_path = study/'figure_style.json'
    style = json.loads(style_path.read_text()) if style_path.exists() else None
    for case in cases:
        folder = study/case['case']; audit = folder/'output/figure_display_data/render_audit.json'
        target = out/'spatial'/case['case']; target.mkdir(parents=True,exist_ok=True)
        if not audit.exists():
            manifest.append({'mu':case['mu'],'file':'','status':'UNAVAILABLE','reason':'Native spatial extraction did not complete'})
            continue
        data = json.loads(audit.read_text())
        for relative in data['files']:
            source = folder/relative; destination = target/source.name
            shutil.copy2(source,destination)
            manifest.append({'mu':case['mu'],'file':str(destination.relative_to(out)),
                             'status':'GENERATED','reason':'Native field; shared metric scale and global coordinates'})
        if style and (folder/'plate_results.vtu').exists():
            destination = target/'plate_stress_isometric.png'
            spatial_stress(study,case,destination,style['stress_max_MPa'])
            manifest.append({'mu':case['mu'],'file':str(destination.relative_to(out)),
                             'status':'GENERATED','reason':'Shared stress scale across all three cases'})
    save_csv(study/'results/spatial_figure_manifest.csv',manifest)


def written_results(study, cases, settings):
    reference = next(c for c in cases if c['mu']==.4)
    def value(c,key):
        v = finite(c['metrics'].get(key))
        if v is None:
            return 'unavailable'
        change = percentage_change(v,reference['metrics'].get(key))
        return f'{v:.6g}'+(f' ({change:+.3g}%)' if change is not None else ' (change undefined)')
    lines = ['# Friction-coefficient sensitivity results', '',
             'Cases are ordered μ = 0.2, 0.4 (reference), 0.6. Parentheses show signed percentage change from μ = 0.4.', '',
             '| Metric | μ = 0.2 | μ = 0.4 | μ = 0.6 |', '|---|---|---|---|']
    primary = ['torsional_stiffness_Nm_per_rad','relative_stiffness_percent_intact',
               'proximal_tangential_max_mm','distal_tangential_max_mm',
               'proximal_tangential_p95_mm','distal_tangential_p95_mm',
               'proximal_normal_opening_max_mm','distal_normal_opening_max_mm','highest_regional_mean_MPa',
               'proximal_active_area_fraction_percent','distal_active_area_fraction_percent']
    for key in primary:
        lines.append('| '+metrics()[key]+' | '+' | '.join(value(c,key) for c in cases)+' |')
    lines += ['', 'Plate stress redistribution:', '']
    for c in cases:
        hole = c['highest_regional_hole_id']; location = c['highest_regional_center_xyz_mm']
        lines.append(f'- μ = {c["mu"]:.1f}: highest regional mean {value(c,"highest_regional_mean_MPa")}; '
                     f'hole {hole if hole is not None else "unavailable"}; center XYZ (mm): {location if location is not None else "unavailable"}.')
    complete = all(all(finite(c['metrics'].get(k)) is not None for k in
                       ('torsional_stiffness_Nm_per_rad','proximal_tangential_max_mm','distal_tangential_max_mm','highest_regional_mean_MPa')) for c in cases)
    lines += ['', '## Interpretation and limits', '',
              ('Measured responses and reference changes are given above. These quantify sensitivity under the supplied torsion protocol. '
               'Robustness of a stability conclusion cannot be established from these values alone: no validated stability threshold or matched intact comparison has been supplied.' if complete else
               'The available data do not support a complete stability sensitivity conclusion. Missing calculations remain unavailable; no numerical response or robustness conclusion is inferred.'), '',
              'A change in plate stress may be consistent with altered interface engagement and load transfer; this is a possible mechanical explanation, not a separately measured causal contribution. '
              'Osteotomy and plate–bone friction change simultaneously, so effects cannot be attributed exclusively to either interface.', '',
              'These are three deterministic simulations. No significance test is performed. Pairing coverage, solver warnings, incomplete ECT records, '
              'section equilibrium and support reaction checks must be reviewed before interpretation. Contact-status areas are approximations from saved categorical corner states; '
              'missing ECT is not open contact. Tangential micromotion is not cumulative sliding. Scalar friction and pair-force resultants do not determine frictional torque.']
    text = '\n'.join(lines)+'\n'
    (study/'results/results_summary.md').write_text(text,encoding='utf-8')
    methods = f'''# Draft manuscript text

## Methods

A deterministic friction sensitivity study used three already-solved dovetail osteotomy models with plate fixation. The coefficients of friction at the host–allograft osteotomy and plate–bone interfaces were varied simultaneously to 0.2, 0.4 and 0.6. The μ = 0.4 simulation was the reference. Geometry, original body/contact membership, mesh identities, nonfriction material definitions, units and load/boundary/table commands were checked across cases. The configured torsional increment was {settings['applied_torque_Nm']:g} Nm; saved states at t = {settings['preload_time']:g} and t = {settings['final_time']:g} defined the preload reference and final loading. These settings require confirmation against the actual native files; missing or inconsistent states stop extraction.

Established v13 methods were reused for SOLID187 four-corner stress-tensor recovery, unit conversion, quadratic opposing-surface displacement pairing, seven-point pressure integration and current-geometry section integration. Final von Mises stress was calculated from the mean recovered corner tensor. Each screw-hole ROI was an identical 5.5 mm diameter, 8 mm height cylinder fitted on the μ = 0.4 geometry; full volumes of all intersecting elements weighted the regional mean. Tangential micromotion maxima and unweighted node 95th percentiles and maximum positive normal opening increments were evaluated separately at proximal and distal interfaces, using accepted paired host nodes with at least {100*settings['minimum_pairing_coverage']:g}% coverage.

Specimen torsional stiffness was the applied incremental torque divided by the increment in relative fitted host rotation about global Z. Proper rigid rotations (Kabsch fit, translation removed) were fitted to original host nodes within ±{settings['stiffness_band_halfwidth_mm']:g} mm of the fixed screw-free host section planes. Fit residuals and original sample node IDs were retained; saved total support reactions checked the configured applied torque. This is an added kinematic stiffness method and requires independent validation. Relative stiffness was calculated only when a matching intact stiffness and its applicability evidence were supplied.

CND provided actual active contact area; full current-geometry quadrature supplied nominal area. Pressure descriptors distinguished the peak recorded corner pressure, the mean over faces with pressure records and the whole-interface mean available only with complete ECT coverage. Open (status 0/1), sliding (2) and sticking (3) areas were approximated by nearest-corner categorical status at the same seven quadrature points, and whole-interface fractions were withheld when coverage was incomplete. Normal-pressure torque was reported only with complete required pressure states and passing independent CND force checks. Frictional torque and cumulative sliding distance were withheld without a validated saved directional-traction or SLIDE field. Graft-midshaft torque components were accepted only after established geometry, section-refinement, applied equilibrium and independent support-reaction checks passed.

Sensitivity was expressed as ΔY(%) = 100(Yμ − Y0.4)/|Y0.4|. Percentage changes were undefined for zero or unavailable reference values. No statistical significance testing was used. All figures used Arial and 300 dpi PNG output; spatial comparisons used common metric scales and global coordinates. Extraction success was distinguished from independent Mechanical validation.

## Results

'''
    methods += text.replace('# Friction-coefficient sensitivity results','Calculated results',1)
    methods += '''
## Discussion

The calculated ranges characterize friction sensitivity for the supplied geometry, preload and torsional loading. Any corresponding change in interface motion, pressure engagement, plate stress or accepted midshaft load sharing may support a load-transfer explanation, but the contributions of osteotomy and plate–bone friction cannot be separated because both coefficients changed together. A claim that dovetail stability is robust across μ = 0.2–0.6 requires complete primary outputs, review of numerical quality flags and an explicit stability criterion; this pipeline does not impose an unsupported clinical threshold. An unavailable intact comparison, pressure record, friction torque or saved sliding distance must remain a reported limitation. The three deterministic cases establish neither statistical significance nor independent mesh convergence.
'''
    (study/'results/manuscript_draft.md').write_text(methods,encoding='utf-8')


def write_reports(study, cases, settings):
    """Regenerate reports even after a failed/missing-input run, clearing old claims."""
    study = Path(study); out = study/'figures for supplementary materials'
    out.mkdir(parents=True,exist_ok=True)
    cases = sorted(cases,key=lambda c:c['mu']); reference = next(c for c in cases if c['mu']==.4)
    rows,availability = [],[]
    for c in cases:
        row = {k:c[k] for k in ('mu','case','status')}
        row.update(c['metrics'])
        row.update(highest_regional_hole_id=c['highest_regional_hole_id'],
                   highest_regional_center_xyz_mm=json.dumps(c['highest_regional_center_xyz_mm']) if c['highest_regional_center_xyz_mm'] is not None else '',
                   quality_flags='; '.join(c['quality_flags']))
        for key in metrics():
            value = finite(c['metrics'].get(key)); ref = finite(reference['metrics'].get(key))
            row[key+'_change_percent'] = percentage_change(value,ref)
            availability.append({'mu':c['mu'],'case':c['case'],'metric':key,'value':value,
                                 'status':c['availability'][key],
                                 'source':c.get('metric_sources',{}).get(key,''),
                                 'percentage_change_status':'DEFINED' if value is not None and ref is not None and ref!=0 else 'UNDEFINED_ZERO_OR_MISSING_REFERENCE_OR_VALUE'})
        rows.append(row)
    save_csv(study/'results/comprehensive_summary.csv',rows)
    save_csv(study/'results/metric_availability.csv',availability)
    save_json(study/'results/reported_cases.json',cases)
    figures = comparison_figures(out,cases)
    section_figure = torque_section_share_figure(study,settings)
    if section_figure is not None:
        figures.append(section_figure)
    save_csv(study/'results/comparison_figure_manifest.csv',figures)
    collect_spatial(study,cases,out)
    written_results(study,cases,settings)
