"""V10 additive, read-only ANSYS solver-log and load-sharing validation.

This module ONLY reads original ANSYS textual solver files and existing v9
load-sharing CSVs. It never changes v6-v9 processing or the original ANSYS
files. All outputs live in dedicated ``validation_v10`` directories.

Scientific safeguards:
* A ``.mntr`` node reaction is NOT a total support reaction.
* ``solve.out``/``file0.err`` messages are solver diagnostics, NOT proof of
  balanced forces or a valid final RST state.
* User-declared applied loads remain UNVERIFIED until compared with the actual
  Mechanical load history. Textual ``F``/``M`` commands are only clues: table
  loads, remote points and constraint equations complicate their meaning.
* A ``.cnd`` contact-pair force is a resultant, not a 3D force distribution;
  the latter is needed for a frictional contact moment.
* Missing/unparseable numerical data produces explicit N/A and warnings, never zeros.
* solve.out is optional; omitted full-log diagnostics remain explicitly unavailable.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)

import argparse
import csv
import json
import math
import re
from pathlib import Path

KINDS = CASES
NUM = r'[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?'
MESSAGE = re.compile(r'^\s*\*{3,}\s*(WARNING|ERROR|FATAL ERROR)\s*\*{3,}', re.I)
FATAL = re.compile(r'\b(FATAL ERROR|ERROR TERMINATION|SOLUTION TERMINATED DUE TO ERROR|UNCONVERGED SOLUTION)\b', re.I)
SOLVED = re.compile(r'\b(THE SOLUTION IS DONE|SOLUTION IS DONE|SOLUTION COMPLETED)\b', re.I)
RETRY = re.compile(r'\b(BISECTION|AUTOMATIC TIME STEPPING|CUTBACK|NOT CONVERGED|EQUILIBRIUM ITERATION)\b', re.I)
LOAD_LINE = re.compile(r'^\s*(F|M|SF|SFE|BF|ACEL|D|CE|CP)\s*,', re.I)
MONITOR_LINE = re.compile(r'^\s*MONITOR\s*,\s*([1-4])\s*,\s*([^,\s]*)\s*,\s*(\w+)', re.I)
ALLOWED_MONITORS = {'FX', 'FY', 'FZ', 'MX', 'MY', 'MZ', 'UX', 'UY', 'UZ', 'ROTX', 'ROTY', 'ROTZ'}


def row_csv(path):
    p = Path(path)
    if not p.is_file(): return []
    with p.open(encoding='utf-8-sig', newline='', errors='replace') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else ['status']
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def numeric(value):
    """Convert saved numeric strings; unavailable values remain None."""
    if value in (None, '', 'None', 'null', 'nan', 'N/A'):
        return None
    try:
        x = float(str(value).replace('D', 'E').replace('d', 'e'))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def vector(value):
    """Decode vectors serialized by v9, never invent a vector when absent."""
    if value in (None, ''): return None
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        a = [numeric(v) for v in parsed]
        return a if len(a) == 3 and all(v is not None for v in a) else None
    except (ValueError, TypeError):
        return None


def percent_residual(a, b, reference):
    """100 |a-b| / reference; undefined for a zero/unknown reference."""
    r = numeric(reference)
    if r is None or abs(r) < 1e-12 or a is None or b is None: return None
    return 100.0 * abs(a - b) / abs(r)


def file_info(p):
    p = Path(p)
    if not p.is_file():return {'present':False,'name':p.name}
    s=p.stat()
    return {'present':True,'name':p.name,'size_bytes':s.st_size,'mtime_ns':s.st_mtime_ns}


def parse_solver_messages(path):
    """Stream the log and retain only bounded, auditable diagnostic examples.

    Warnings are not automatically failures; temporary cutbacks may be recovered.
    ``solve.out`` is not a result-state validation. Exact line numbers are saved
    so the user can inspect the original context.
    """
    p = Path(path)
    if not p.is_file():
        return {'status':'MISSING','file':p.name,'warning_count':None,'error_count':None,
                'completion_marker_found':False,'failure_marker_found':False,'examples':[]}
    counts={'WARNING':0,'ERROR':0,'FATAL ERROR':0}
    examples=[]; completed=[]; failures=[]; retry_count=0
    with p.open(encoding='latin-1',errors='replace') as source:
        for line_no, line in enumerate(source,1):
            msg=MESSAGE.search(line)
            if msg:
                label=msg.group(1).upper();counts[label]+=1
                if len(examples)<25:examples.append({'line':line_no,'kind':label,'text':line.strip()[:260]})
            if FATAL.search(line):
                if len(failures)<15:failures.append({'line':line_no,'text':line.strip()[:260]})
            if SOLVED.search(line):
                if len(completed)<8:completed.append({'line':line_no,'text':line.strip()[:260]})
            if RETRY.search(line):retry_count+=1
    severe=bool(counts['ERROR'] or counts['FATAL ERROR'] or failures)
    return {'status':'FATAL_OR_ERROR_MESSAGES' if severe else ('WARNINGS_REQUIRE_REVIEW' if counts['WARNING'] else 'NO_EXPLICIT_ERROR_FOUND'),
            'file':p.name,'warning_count':counts['WARNING'],'error_count':counts['ERROR']+counts['FATAL ERROR'],
            'retry_or_iteration_mentions':retry_count,'completion_marker_found':bool(completed),
            'completion_markers':completed,'failure_marker_found':bool(failures),
            'failure_markers':failures,'examples':examples,
            'caveat':'Messages cover entire solve, including recovered attempts; no error marker is not proof of physical validity.'}


def read_optional_solver_output(path):
    'Retain supplied diagnostics; unavailable optional logs never imply zero errors.'
    p = Path(path)
    if p.is_file() and p.stat().st_size:
        result = parse_solver_messages(p)
    else:
        result = {'status':'NOT_PROVIDED_OPTIONAL','file':p.name,
                  'warning_count':None,'error_count':None,
                  'completion_marker_found':None,'failure_marker_found':None,'examples':[]}
    result['required'] = False
    result['diagnostic_scope'] = ('Full solver-output diagnostics only; absence does not '
                                  'establish convergence or absence of warnings/errors.')
    return result


def parse_ds_evidence(path):
    """Inventory loads and MONITOR definitions without guessing net applied loads."""
    p=Path(path)
    if not p.is_file():return {'status':'MISSING','load_candidates':[],'monitor_definitions':{},'warning':'No ds.dat'}
    loads=[];counts={};monitor_defs={str(i):set() for i in range(1,5)}
    with p.open(encoding='latin-1',errors='replace') as f:
        for i, line in enumerate(f,1):
            stripped=line.strip()
            if not stripped or stripped.startswith(('!', '/COM', '/com')):continue
            m=MONITOR_LINE.match(line)
            if m:
                var,node,label=m.groups()
                label=label.upper()
                if label in ALLOWED_MONITORS:
                    monitor_defs[var].add((node,label))
            m=LOAD_LINE.match(line)
            if m:
                typ=m.group(1).upper();counts[typ]=counts.get(typ,0)+1
                if len(loads)<60:
                    loads.append({'line':i,'command':typ,'text':stripped[:220]})
    monitor_defs={key:[{'node':node,'quantity':lab} for node,lab in sorted(vals)]
                  for key,vals in monitor_defs.items() if vals}
    return {'status':'INPUT_COMMAND_INVENTORY_ONLY','file':p.name,
            'load_command_counts':counts,'load_candidates_first_60':loads,
            'monitor_definitions':monitor_defs,
            'caveat':'F/M records and time-dependent tables/remote loads are not safely summed into net applied load without complete input interpretation.'}


def _is_int_token(t):
    return bool(re.fullmatch(r'\d+', t))


def parse_monitor(path, preload_time, final_time, definitions=None):
    """Parse standard 11-column ANSYS .mntr rows, recognizing only explicit labels.

    Columns: loadstep, substep, attempt, iterations, total iterations,
    increment, current time, then FOUR monitored values. Header names are
    used only when they match exact valid labels; a monitored force is a
    *selected-node* value, never automatically the total support force.
    """
    p=Path(path)
    if not p.is_file():return {'status':'MISSING','records':0,'last':None,'preload':None,'final':None,
                               'reaction_monitors':[], 'warnings':['No file.mntr']}
    definitions=definitions or {}
    parsed=[];labels={};header_candidates=[];comments=[]
    with p.open(encoding='latin-1',errors='replace') as f:
        for no,line in enumerate(f,1):
            tok=line.split()
            if len(tok)>=11 and all(_is_int_token(x) for x in tok[:5]):
                try:
                    ints=list(map(int,tok[:5]));nums=[float(v.replace('D','E').replace('d','e')) for v in tok[5:11]]
                except ValueError:continue
                if not all(math.isfinite(v) for v in nums):continue
                parsed.append({'line':no,'load_step':ints[0],'substep':ints[1],
                   'attempt':ints[2],'iterations':ints[3],'cumulative_iterations':ints[4],
                   'time_increment':nums[0],'total_time':nums[1],
                   **{f'variable_{i}':nums[i+1] for i in range(1,5)}})
                continue
            # Keep variable heading but do not infer 'MxDs' (may be a displacement).
            if ('VARIAB' in line.upper() or 'MONITOR' in line.upper()) and len(header_candidates)<12:
                header_candidates.append(line.strip()[:200])
            elif not parsed and tok and len(tok)<=8 and len(comments)<10:
                comments.append(tok)
    # Exact MONITOR command mappings are only safe if a channel was not
    # reconfigured between load steps (a known APDL capability).
    warnings=[]
    for i in range(1,5):
        specs=definitions.get(str(i),[])
        if len(specs)==1:labels[str(i)]=specs[0]
        elif len(specs)>1:warnings.append(f'Variable {i} reconfigured in ds.dat: label cannot be assigned to every time point')
    if not parsed:
        return {'status':'UNRECOGNIZED_OR_EMPTY','records':0,'last':None,'preload':None,'final':None,
                'reaction_monitors':[], 'warnings':warnings+['Standard 11-column monitor rows were not found'],
                'header_candidates':header_candidates}
    def locate(target):
        matches=[row for row in parsed if abs(row['total_time']-target)<=1e-5]
        return matches[-1] if matches else None
    last=parsed[-1];pre=locate(preload_time);end=locate(final_time)
    if end is None:warnings.append(f'No converged monitor row at final time {final_time:g}')
    if pre is None and SETTINGS.get('reference_state')!='initial_unloaded':warnings.append(f'No converged monitor row at preload time {preload_time:g}')
    if last['total_time']+1e-6<final_time:warnings.append('Monitor ends before requested final time')
    if any(row['attempt']>1 for row in parsed):warnings.append('Some converged substeps required multiple attempts/bisections')
    reaction_monitors=[]
    for i in range(1,5):
        spec=labels.get(str(i))
        if spec and spec['quantity'] in {'FX','FY','FZ','MX','MY','MZ'}:
            reaction_monitors.append({'variable':i,'node':spec['node'],'quantity':spec['quantity'],
                 'preload_value':None if pre is None else pre[f'variable_{i}'],
                 'final_value':None if end is None else end[f'variable_{i}'],
                 'increment':None if pre is None or end is None else end[f'variable_{i}']-pre[f'variable_{i}'],
                 'comparison_scope':'NODE_MONITOR_ONLY; NOT_TOTAL_SUPPORT_REACTION'})
    return {'status':'PARSED_CONVERGED_SUBSTEP_HISTORY','records':len(parsed),
            'last':last,'preload':pre,'final':end,'monitor_definitions_used':labels,
            'reaction_monitors':reaction_monitors,'warnings':warnings,
            'header_candidates':header_candidates,
            'caveat':'MONITOR logs only converged substeps. A selected-node reaction may be affected by CP/CE coupling and is not a total support reaction.'}


def _read_reactions(folder):
    rows=row_csv(folder/'support_reaction_validation.csv')
    if not rows:return None
    raw=rows[0].get('increment')
    try:
        data=json.loads(raw)
        if isinstance(data,dict):return data
    except (ValueError,TypeError):pass
    return None


def reaction_and_section_check(model, folder, applied_force, applied_torque, tol):
    """Compare saved RST total support RF with applied load and section resultants.

    Sign convention inherits v9. Results are NOT silently renormalized.
    """
    reaction=_read_reactions(folder)
    sections=row_csv(folder/'section_equilibrium.csv')
    rows=[]
    for section in sections:
        if section.get('status')=='UNAVAILABLE':continue
        for metric, unit, reference, fkey, rkey, errname in (
          ('axial_force','N',applied_force,'increment_axial_force_N','force_z_N','section_vs_support_axial_error_percent'),
          ('torque_z','N*m',applied_torque,'increment_torque_z_Nm','torque_z_Nm','section_vs_support_torque_error_percent'),
        ):
            internal=numeric(section.get(fkey))
            rf=numeric(reaction.get(rkey)) if reaction else None
            # The global support reaction is opposite to the applied load,
            # while the section is oriented to carry the applied load.
            e_apply=percent_residual(internal,reference,reference)
            e_reaction=percent_residual(-rf if rf is not None else None, reference,reference)
            e_section_rf=percent_residual(internal,-rf if rf is not None else None,reference)
            supplied=numeric(section.get(errname))
            if reference is None or abs(reference)<1e-12:status='ZERO_APPLIED_COMPONENT_NOT_PERCENT_NORMALIZABLE'
            elif internal is None:status='MISSING_SECTION_RESULT'
            elif rf is None:status='NO_SAVED_RST_SUPPORT_REACTIONS'
            elif max(e_apply,e_reaction,e_section_rf)>tol:status='EQUILIBRIUM_DISAGREEMENT'
            else:status='EQUILIBRIUM_AGREEMENT_WITHIN_TOLERANCE'
            rows.append({'model':model,'section':section.get('section'), 'metric':metric,'unit':unit,
              'user_applied_increment':reference,'section_increment':internal,
              'saved_RST_support_reaction_increment':rf,
              'section_vs_applied_percent_error':e_apply,
              'support_vs_applied_percent_error':e_reaction,
              'section_vs_support_percent_error':e_section_rf,
              'v9_reported_section_vs_support_percent_error':supplied,
              'status':status,'tolerance_percent':tol})
    if not rows:
        rows.append({'model':model,'section':'N/A','metric':'N/A','unit':'N/A',
                     'status':'NO_VALID_V9_SECTION_RESULTS','tolerance_percent':tol})
    return rows


def cnd_contact_check(model, folder, tol):
    """Compare physical-side reconstructed ECT forces against CND pair resultants.

    v9 saved vectors in pressure_state_details.csv with the contact real ID,
    and independently parsed CND fields for the same time/side. A CND
    tangential force vector is also saved as a *resultant* for information.
    It does NOT define frictional torque without force application locations.
    """
    rows=[]
    for junction in ('proximal','distal'):
        states=row_csv(folder/f'{junction}_pressure_state_details.csv')
        if not states:
            rows.append({'model':model,'junction':junction,'status':'NO_ECT_STATE_DETAILS'})
            continue
        for state in states:
            if state.get('status')=='USER_DEFINED_UNLOADED_INITIAL_NOT_SAVED_ECT':
                rows.append({'model':model,'junction':junction,'time':0.,'status':'INITIAL_REFERENCE_NOT_A_SAVED_CND_STATE'});continue
            ect=vector(state.get('normal_force_xyz_N'))
            cnd=vector(state.get('cnd_normal_force_N'))
            ft=vector(state.get('cnd_tangential_force_N'))
            area=numeric(state.get('cnd_contact_area_mm2'))
            norm_ref=math.sqrt(sum(x*x for x in cnd)) if cnd else None
            diff_same=math.sqrt(sum((a-b)**2 for a,b in zip(ect,cnd))) if ect and cnd else None
            diff_oppo=math.sqrt(sum((a+b)**2 for a,b in zip(ect,cnd))) if ect and cnd else None
            diff=None
            sign_relation=None
            if diff_same is not None and diff_oppo is not None:
                if diff_same<=diff_oppo:
                    diff=diff_same;sign_relation='same'
                else:
                    diff=diff_oppo;sign_relation='opposite'
            pct=None if diff is None or norm_ref is None or norm_ref<=1e-12 else 100*diff/norm_ref
            status=('NO_CND_MATCHING_PAIR_AND_TIME' if cnd is None else
                    'ECT_CND_FORCE_DISAGREEMENT' if pct is not None and pct>tol else
                    'ECT_CND_FORCE_AGREEMENT_OPPOSITE_SIGN' if pct is not None and sign_relation=='opposite' else
                    'ECT_CND_FORCE_AGREEMENT' if pct is not None else
                    'ZERO_CND_FORCE_NO_RELATIVE_PERCENT')
            rows.append({'model':model,'junction':junction,'state_time':numeric(state.get('time')),
                  'contact_side_real_id':state.get('contact_side_real_id'),
                  'ECT_reconstructed_normal_force_xyz_N':json.dumps(ect) if ect else None,
                  'CND_saved_normal_force_xyz_N':json.dumps(cnd) if cnd else None,
                  'ECT_vs_CND_best_sign_relation':sign_relation,
                  'CND_saved_tangential_resultant_xyz_N':json.dumps(ft) if ft else None,
                  'normal_force_difference_norm_N':diff,'normal_force_relative_error_percent':pct,
                  'CND_active_area_mm2':area,'CND_area_available':area is not None,
                  'status':status,'tolerance_percent':tol,
                  'caveat':'CND tangential resultant does not determine tangential contact torque; opposite-sign agreement can occur from action-reaction conventions'})
    return rows



def plot_validation_summary(eq, cnd, folder, tol):
    """New v10 diagnostic plots (only validated comparisons; no fabricated bars).

    A missing reference is shown as N/A text rather than a zero-height bar.
    These are *error* charts, not alternative load-sharing results.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # Windows normally has Arial; use a portable fallback for headless tests.
    family = 'Arial' if any(f.name == 'Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.titlesize':12})
    for metric, title, fname in (
      ('axial_force','Axial section versus saved RST support reaction','axial_section_support_difference_percent.png'),
      ('torque_z','Torsional section versus saved RST support reaction','torque_section_support_difference_percent.png'),
    ):
        fig,ax=plt.subplots(figsize=(10.5,5.5))
        any_data=False
        for j,model in enumerate(KINDS):
            selected=[r for r in eq if r['model']==model and r['metric']==metric]
            valid=[r for r in selected if r.get('section_vs_support_percent_error') is not None]
            if valid:
                for v in valid:
                    ax.scatter(j,float(v['section_vs_support_percent_error']),s=55,alpha=.8)
                    any_data=True
            else:
                ax.text(j,0.02,'N/A',ha='center',va='bottom',transform=ax.get_xaxis_transform())
        ax.axhline(tol,linestyle='--',color='#B45309',linewidth=1.1,label=f'Quality threshold {tol:g}%')
        ax.set_xticks(range(len(KINDS)),KINDS);ax.set_xlabel('Model');ax.set_ylabel('Absolute section/support difference (% of applied load)')
        ax.set_title(title+' (all eligible screw-free sections)')
        if not any_data:
            ax.text(.5,.56,'No independently comparable nonzero-load results',ha='center',transform=ax.transAxes)
        ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
        fig.savefig(folder/fname,dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,5.5))
    offsets={'proximal':-.15,'distal':.15}
    any_data=False
    for model_index,model in enumerate(KINDS):
        for junction in ('proximal','distal'):
            # Use final saved state, not a mixture of preload and final values.
            candidates=[r for r in cnd if r.get('model')==model and r.get('junction')==junction
                         and r.get('normal_force_relative_error_percent') is not None]
            if candidates:
                final=max(candidates,key=lambda r:r.get('state_time') or float('-inf'))
                ax.scatter(model_index+offsets[junction],final['normal_force_relative_error_percent'],s=65,
                           color=('#2563EB' if junction=='proximal' else '#D97706'),
                           label=(junction.capitalize() if model_index==0 else None))
                any_data=True
            else:
                ax.text(model_index+offsets[junction],.03,'N/A',ha='center',va='bottom',
                        rotation=90,fontsize=8,transform=ax.get_xaxis_transform())
    ax.axhline(tol,linestyle='--',color='#991B1B',linewidth=1.1,label=f'Quality threshold {tol:g}%')
    ax.set_xticks(range(len(KINDS)),KINDS);ax.set_xlabel('Model')
    ax.set_ylabel('Normal contact-force difference ECT vs CND (%)')
    ax.set_title('Final-state force validation at proximal/distal host–graft contact')
    if not any_data:
        ax.text(.5,.55,'No matching ECT/CND normal-force vectors',ha='center',transform=ax.transAxes)
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(folder/'ect_vs_cnd_final_normal_force_difference_percent.png',dpi=300)
    plt.close(fig)


def run(studies='load_cases/torsion/studies', *, preload_time=2.0,final_time=3.0,
        applied_torque_Nm=10.0,applied_axial_force_N=0.0,
        tolerance_percent=5.0,strict=False):
    """Generate independent v10 text-file checks after v9 completes."""
    root=Path(studies)
    global_out=root/'load_sharing'/'validation_v10'
    global_out.mkdir(parents=True,exist_ok=True)
    # Always discard prior v10 outputs so no stale validation survives a failure.
    for old in global_out.glob('*'):
        if old.is_file() and old.suffix in ('.csv','.json','.png'):old.unlink()
    manifest=[];eq_all=[];cnd_all=[];mntr_all=[];quality=[]
    for model in KINDS:
        folder=root/model
        dest=folder/'output'/'load_sharing'/'validation_v10'
        dest.mkdir(parents=True,exist_ok=True)
        for old in dest.glob('*'):
            if old.is_file() and old.suffix in ('.csv','.json','.png'):old.unlink()
        sources={name:file_info(folder/name) for name in
                 ('file.rst','ds.dat','file.cnd','solve.out','file.mntr','file0.err')}
        # If a solver happened to write file.err instead, accept it explicitly.
        errfile=folder/'file0.err'
        if not errfile.is_file() and (folder/'file.err').is_file():
            errfile=folder/'file.err'
        ds=parse_ds_evidence(folder/'ds.dat')
        out=read_optional_solver_output(folder/'solve.out')
        sources['solve.out']['required']=False
        errs=parse_solver_messages(errfile)
        mon=parse_monitor(folder/'file.mntr',preload_time,final_time,ds.get('monitor_definitions'))
        eq=reaction_and_section_check(model,folder/'output'/'load_sharing',
                                      applied_axial_force_N,applied_torque_Nm,tolerance_percent)
        cnd=cnd_contact_check(model,folder/'output'/'load_sharing',tolerance_percent)
        for row in eq:eq_all.append(row)
        for row in cnd:cnd_all.append(row)
        for v in mon.get('reaction_monitors',[]):
            mntr_all.append({'model':model,**v})
        flags=[]
        # A standalone v10-only run must not endorse outdated v9 CSVs when the
        # source RST/DS/CND files were replaced since the last v9 extraction.
        v9_folder=folder/'output'/'load_sharing'
        for upstream_name, dependencies in (
            ('section_equilibrium.csv',('file.rst','ds.dat')),
            ('proximal_pressure_state_details.csv',('file.rst','file.cnd')),
            ('distal_pressure_state_details.csv',('file.rst','file.cnd')),
        ):
            upstream=v9_folder/upstream_name
            if upstream.is_file():
                for input_name in dependencies:
                    source=folder/input_name
                    if source.is_file() and source.stat().st_mtime_ns>upstream.stat().st_mtime_ns:
                        flags.append(f'STALE_V9_{upstream_name}_SOURCE_NEWER_{input_name}')
        if out.get('error_count') or out.get('failure_marker_found') or errs.get('error_count') or errs.get('failure_marker_found'):
            flags.append('SOLVER_LOG_HAS_ERROR_OR_FAILURE_MARKER_REVIEW_CONTEXT')
        if not sources['ds.dat']['present']:flags.append('MISSING_DS_DAT')
        if not sources['file.cnd']['present']:flags.append('MISSING_CND')
        if errs['status']=='MISSING':flags.append('MISSING_SOLVER_ERROR_LOG')
        if mon['status']=='MISSING':flags.append('MISSING_MONITOR_FILE')
        elif mon['status']!='PARSED_CONVERGED_SUBSTEP_HISTORY':flags.append('UNPARSEABLE_MONITOR_FILE')
        if mon.get('warnings'):flags.extend('MNTR_'+x.replace(' ','_')[:90] for x in mon['warnings'])
        if any(r['status']=='NO_VALID_V9_SECTION_RESULTS' for r in eq):flags.append('NO_VALID_V9_SECTION_RESULTS')
        if any(r['status']=='EQUILIBRIUM_DISAGREEMENT' for r in eq):flags.append('GLOBAL_EQUILIBRIUM_DISAGREEMENT')
        if any(r['status']=='NO_SAVED_RST_SUPPORT_REACTIONS' for r in eq):flags.append('SAVED_RST_RF_UNAVAILABLE')
        if any(r['status']=='ECT_CND_FORCE_DISAGREEMENT' for r in cnd):flags.append('ECT_CND_FORCE_DISAGREEMENT')
        if any(r['status']=='NO_CND_MATCHING_PAIR_AND_TIME' for r in cnd):flags.append('CND_VALIDATION_UNAVAILABLE')
        if any(r['status']=='NO_ECT_STATE_DETAILS' for r in cnd):flags.append('V9_CONTACT_INTEGRATION_UNAVAILABLE')
        if mon['status']=='PARSED_CONVERGED_SUBSTEP_HISTORY' and not mon.get('reaction_monitors'):
            flags.append('NO_UNAMBIGUOUS_SELECTED_NODE_REACTION_MONITOR')
        if out.get('warning_count') or errs.get('warning_count'):flags.append('SOLVER_WARNINGS_REQUIRE_CONTEXT_REVIEW')
        if mon.get('reaction_monitors'):flags.append('MONITOR_REACTION_IS_SELECTED_NODE_NOT_TOTAL_SUPPORT')
        status=('REVIEW_REQUIRED' if flags else
                'RESULT_CHECKS_COMPLETED_OPTIONAL_LOG_ABSENT' if out['status']=='NOT_PROVIDED_OPTIONAL' else
                'TEXT_AND_RESULT_CROSSCHECKS_COMPLETED')
        detail={'model':model,'status':status,'input_file_inventory':sources,
                'solver_output':out,'solver_errors':errs,'monitor_history':mon,
                'input_load_command_inventory':ds,
                'user_load_reference':{'applied_axial_increment_N':applied_axial_force_N,
                                       'applied_torque_increment_Nm':applied_torque_Nm,
                                       'verification_status':'CLI_REFERENCE_NOT_PROVEN_BY_DS_DAT_INVENTORY'},
                'equilibrium_checks':eq,'contact_force_checks':cnd,'quality_flags':flags,
                'limits':['A selected .mntr node reaction must not be compared to a total support force.',
                  'Missing log errors do not prove the final saved state is converged or physically correct.',
                  'A .cnd tangential resultant is not sufficient to calculate a spatial friction torque.',
                  'CND 42-column layout and side sign conventions remain case-specific.',
                  'v9 original results/figures have not been altered by this validation layer.']}
        (dest/'solver_validation_v10.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
        write_csv(dest/'reaction_section_applied_comparison.csv',eq)
        write_csv(dest/'contact_ect_vs_cnd.csv',cnd)
        write_csv(dest/'monitor_selected_node_reactions.csv',mon.get('reaction_monitors',[]))
        quality.append({'model':model,'status':status,'warnings':len(flags),
                        'solver_output_status':out['status'],'solver_output_required':False,
                        'solver_warning_count':out.get('warning_count'),
                        'solver_error_count':out.get('error_count'),
                        'error_log_warning_count':errs.get('warning_count'),
                        'error_log_error_count':errs.get('error_count'),
                        'monitor_records':mon['records'],
                        'monitor_has_preload':mon['preload'] is not None,
                        'monitor_has_final':mon['final'] is not None,
                        'contact_pairs_checked':sum(r.get('status') not in ('NO_ECT_STATE_DETAILS','NO_CND_MATCHING_PAIR_AND_TIME') for r in cnd),
                        'failed_equilibrium_checks':sum(r['status']=='EQUILIBRIUM_DISAGREEMENT' for r in eq),
                        'flag_details':' | '.join(flags)})
        manifest.append({'model':model,'input_files':sources,'v10_validation_folder':str(dest)})
        print(f'v10 validation {model}: {status} ({len(flags)} flag(s)); '
              f'monitor rows={mon["records"]}',flush=True)
    write_csv(global_out/refinement_text('solver_quality_A_to_D.csv'),quality)
    write_csv(global_out/refinement_text('reaction_section_applied_A_to_D.csv'),eq_all)
    write_csv(global_out/refinement_text('contact_ect_vs_cnd_A_to_D.csv'),cnd_all)
    write_csv(global_out/refinement_text('monitor_selected_node_reactions_A_to_D.csv'),mntr_all)
    plot_validation_summary(eq_all,cnd_all,global_out,tolerance_percent)
    (global_out/'source_manifest.json').write_text(json.dumps({'schema':'v10-1.0',
        'analyses':manifest,'source_limitation':'Textual diagnostics and saved v9 results, not a new solver execution'},indent=2),encoding='utf-8')
    if strict and any(r['status']=='REVIEW_REQUIRED' for r in quality):
        raise RuntimeError(refinement_text(f'v10 strict validation: review flags in {global_out}/solver_quality_A_to_D.csv'))
    return {'quality':quality,'equilibrium':eq_all,'contact':cnd_all}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies',default='load_cases/torsion/studies')
    p.add_argument('--preload-time',type=float,default=2.0)
    p.add_argument('--final-time',type=float,default=3.0)
    p.add_argument('--applied-torque-Nm',type=float,default=10.0)
    p.add_argument('--applied-axial-force-N',type=float,default=0.0)
    p.add_argument('--tolerance-percent',type=float,default=5.0)
    p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    run(a.studies,preload_time=a.preload_time,final_time=a.final_time,
        applied_torque_Nm=a.applied_torque_Nm,applied_axial_force_N=a.applied_axial_force_N,
        tolerance_percent=a.tolerance_percent,strict=a.strict)
