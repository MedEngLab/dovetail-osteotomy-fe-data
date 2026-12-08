"""Build auditable configured copies of v13; never modify the reference sources.

Model routing, dimensions, original IDs and nonplanar micromotion are explicit.
Configured contact calls use a tested equivalent ordered seven-point kernel;
frozen stress/section kernels and reference sources are retained. Every source
transformation has a checked anchor.
"""
from __future__ import annotations
import ast
import hashlib
import json
import re
from pathlib import Path

IMPORT='from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)\n'


def runtime_ranges(source):
    """Wrap range strings at their source spans; leave numerical code intact."""
    tokens=('A_to_D','A_D','A–D','A-D')
    raw=source.encode('utf-8');lines=raw.splitlines(keepends=True)
    offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    edits=[]
    def visit(node):
        # Retain real docstrings so future imports and module help remain valid.
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):return
        if isinstance(node,(ast.JoinedStr,ast.Constant)):
            strings=([v.value for v in node.values if isinstance(v,ast.Constant) and isinstance(v.value,str)]
                     if isinstance(node,ast.JoinedStr) else [node.value] if isinstance(node.value,str) else [])
            if any(token in value for value in strings for token in tokens):
                start=offsets[node.lineno-1]+node.col_offset;end=offsets[node.end_lineno-1]+node.end_col_offset
                edits.append((start,end,b'refinement_text('+raw[start:end]+b')'));return
        for child in ast.iter_child_nodes(node):visit(child)
    visit(ast.parse(source))
    for start,end,replacement in sorted(edits,reverse=True):raw=raw[:start]+replacement+raw[end:]
    return raw.decode('utf-8')


def replace(source,old,new):
    if old not in source:raise ValueError('Missing v13 adaptation anchor: '+old[:100])
    return source.replace(old,new)


def assign(source,name,value):
    tree=ast.parse(source);lines=source.splitlines(keepends=True)
    node=next((n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)),None)
    if node is None:raise ValueError('Missing assignment: '+name)
    return ''.join(lines[:node.lineno-1])+name+' = '+value+'\n'+''.join(lines[node.end_lineno:])


def inject(source):
    tree=ast.parse(source);line=0
    for node in tree.body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str) and line==0:line=node.end_lineno
        elif isinstance(node,ast.ImportFrom) and node.module=='__future__':line=node.end_lineno
        else:break
    lines=source.splitlines(keepends=True)
    return ''.join(lines[:line])+'\n'+IMPORT+''.join(lines[line:])


def optional_solver_log_source(source):
    """Keep solve.out optional when rebuilding from either old or current sources."""
    if 'def read_optional_solver_output(' in source:
        return source
    helper = """def read_optional_solver_output(path):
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

"""
    source=replace(source,'\ndef parse_ds_evidence(path):','\n'+helper+'\ndef parse_ds_evidence(path):')
    source=replace(source,"        out=parse_solver_messages(folder/'solve.out')",
                   "        out=read_optional_solver_output(folder/'solve.out')\n        sources['solve.out']['required']=False")
    source=replace(source,"        if out['status']=='MISSING':flags.append('MISSING_SOLVE_OUT')\n",'')
    source=replace(source,"        status='REVIEW_REQUIRED' if flags else 'TEXT_AND_RESULT_CROSSCHECKS_COMPLETED'",
                   "        status=('REVIEW_REQUIRED' if flags else\n                'RESULT_CHECKS_COMPLETED_OPTIONAL_LOG_ABSENT' if out['status']=='NOT_PROVIDED_OPTIONAL' else\n                'TEXT_AND_RESULT_CROSSCHECKS_COMPLETED')")
    source=replace(source,"                        'solver_warning_count':out.get('warning_count'),",
                   "                        'solver_output_status':out['status'],'solver_output_required':False,\n                        'solver_warning_count':out.get('warning_count'),")
    source=replace(source,'* Missing/unparseable data produces explicit N/A and warnings, never zeros.',
                   '* Missing/unparseable numerical data produces explicit N/A and warnings, never zeros.\n* solve.out is optional; omitted full-log diagnostics remain explicitly unavailable.')
    return source


def relocate_study_defaults(source):
    """Use the handover torsion layout in standalone CLI defaults and examples."""
    source=re.sub(r"(default\s*=\s*|studies\s*=\s*)(['\"])studies\2",r"\1\2load_cases/torsion/studies\2",source)
    return re.sub(r"(?<![\w/])studies/A(?=[/'\"\s]|$)","load_cases/torsion/studies/A",source)


def build(reference,destination,profile,support):
    reference=Path(reference);destination=Path(destination);support=Path(support)
    destination.mkdir(parents=True,exist_ok=True);manifest=[]
    configured={'run_all.py','analyze_plate.py','mesh_convergence.py','interface_micromotion.py',
                'geometry_approval_v11.py','loadshare_sections.py','loadshare_run.py',
                'solver_validation_v10.py','report_v11.py'}
    for path in reference.glob('*.py'):
        if path.name in ('refresh_contact_figures.py',):continue
        source=path.read_text(encoding='utf-8-sig');original=source
        if path.name in configured:source=inject(source)
        if path.name=='run_all.py':
            source=assign(source,'STUDIES','CASES')
            source=replace(source,'from export_plate_and_axes import extract','from export_plate_and_axes import extract\nfrom stage_timing import timed')
            source=replace(source,'stress_unit=su,result_set=k)','stress_unit=su,result_set=k,reader_result=rst)')
            for old,new in [
                ("        extract(raw,folder/", "        timed(f'{name}: stress export', extract, raw,folder/"),
                ("        geometry_review(folder/", "        timed(f'{name}: geometry figures', geometry_review, folder/"),
                ('        analyze_study(folder,cfg,make_plots=True)',"        timed(f'{name}: ROI statistics and figures', analyze_study, folder,cfg,make_plots=True)"),
                ("    sensitivity(root/'A',cfg,height=args.height)","    timed('ROI diameter sensitivity', sensitivity, root/'A',cfg,height=args.height)"),
                ('    convergence(root,cfg,hole_id=',"    timed('Mesh convergence', convergence, root,cfg,hole_id="),
                ('        run_interface_micromotion(root,',"        timed('Interface micromotion', run_interface_micromotion, root,"),
                ('approved_load_geom,cuts_v11,geom_v11=preview_load_geometry(',"approved_load_geom,cuts_v11,geom_v11=timed('Section/contact geometry figures', preview_load_geometry,"),
                ('    run_v9_load_sharing(root,',"    timed('Contact and section load sharing', run_v9_load_sharing, root,"),
                ('    run_v10_validation(root,',"    timed('Solver validation', run_v10_validation, root,"),
                ('    run_v11_reports(root,',"    timed('Final reports', run_v11_reports, root,")]:
                source=replace(source,old,new)
            source=replace(source,'if not Path(args.reference).is_file():raise FileNotFoundError(args.reference)',
                                  "if not cfg.is_file():raise FileNotFoundError('Model-specific hole preparation is required before analysis')")
        if path.name=='mesh_convergence.py':source=assign(source,'SIZES',"SETTINGS['mesh_sizes_mm']")
        if path.name=='mesh_convergence.py' and profile['implant_kind']=='nail':
            source=source.replace('height=8.0','height=12.0').replace('default=8.0)','default=12.0)')
            source=replace(source,'diameter=None, height=12.0):','diameter=None, height=12.0, output_folder=None):')
            source=replace(source,"    out = root / 'convergence'","    out = Path(output_folder) if output_folder is not None else root / 'convergence'")
        if path.name=='run_all.py' and profile['implant_kind']=='nail':
            source=replace(source,"p.add_argument('--height',type=float,default=8.0)","p.add_argument('--height',type=float,default=12.0)")
            anchor="    (root/'v6_run_manifest.json').write_text"
            source=replace(source,anchor,"    timed('Supplementary 8 mm volume convergence', convergence, root,cfg,hole_id=args.hole,diameter=args.diameter,height=8.0,output_folder=root/'convergence_height_8mm')\n"+anchor)

        if path.name=='analyze_plate.py':
            start=source.index('    candidate_ids = []',source.index('def select_region('))
            end=source.index('    # Initialize a list of selected cell indices.',start)
            source=source[:start]+'    from fast_regions import candidate_cells\n    candidate_ids, candidate_points, candidate_connectivity = candidate_cells(mesh, center, extent)\n'+source[end:]
            source=replace(source,'        node_points = mesh.get_cell(cell_id).points',
                '        node_points = (candidate_points[candidate_connectivity[cell_id]] if candidate_connectivity is not None else mesh.get_cell(cell_id).points)')
            source=replace(source,'list(range(1, 9))','sorted(EXPECTED_HOLE_IDS)')
            source=replace(source,'Configuration must define hole IDs 1 through 8 exactly once','Configuration hole IDs must match this reconstruction exactly')
            source=replace(source,'"region": "proximal" if int(hole["id"]) <= 3 else\n                               "allograft" if int(hole["id"]) <= 5 else "distal",',
                '"region": (("proximal" if int(hole["id"]) == 2 else "distal") if SETTINGS["implant_kind"] == "nail" else ("proximal" if int(hole["id"]) <= 3 else "allograft" if int(hole["id"]) <= 5 else "distal")),')
        if path.name=='preview_fit.py' and profile['implant_kind']=='nail':
            source=replace(source,"    print('Saved geometry review for both YZ sides in', out)",
                "    from publication_views import write_nail_numbering\n    write_nail_numbering(mesh,cfg,out)\n    print('Saved geometry review for both YZ sides in', out)")
        if path.name=='export_plate_and_axes.py':
            source=replace(source,'plate_ref, length_unit, stress_unit, result_set):','plate_ref, length_unit, stress_unit, result_set, reader_result=None):')
            source=replace(source,'    r=reader.read_binary(path,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)',
                '    r=reader_result if reader_result is not None else reader.read_binary(path,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)')
            source=replace(source,'conn = mesh._elem[lo+10:hi]','conn = mesh._elem[lo+10:lo+18]')
            source=replace(source,'    reference,pairs=load_reference(reference_file)\n','')
            source=replace(source,'    if fit_geometry:\n','    if fit_geometry:\n        reference,pairs=load_reference(reference_file)\n')
        if path.name=='sensitivity.py' and profile['implant_kind']=='nail':
            source=assign(source,'DIAMETERS','(5.5, 6.0, 6.5, 7.0)')
            source=source.replace("[4.5, 5.0, 5.5, 6.0], ['4.5', '5.0', '5.5', '6.0']","[5.5, 6.0, 6.5, 7.0], ['5.5', '6.0', '6.5', '7.0']")
            source=source.replace('set_xlim(4.35, 6.15)','set_xlim(5.35, 7.15)')
            source=source.replace('height=8.0','height=12.0')
            source=source.replace("default=8.0)","default=12.0)")

            source=replace(source,"    return float('nan') if old_value == 0 else 100.0 * (new_value - old_value) / abs(old_value)",
                "    return float('nan') if old_value == 0 or not np.isfinite(old_value) or not np.isfinite(new_value) else 100.0 * (new_value - old_value) / abs(old_value)")
            source=replace(source,"            if len(ids) == 0:\n                raise ValueError(f'Hole {hid}, D={diameter}: empty region')",
                """            if len(ids) == 0:
                missing=float('nan')
                rows.append(dict(hole_id=hid,diameter_mm=float(diameter),height_mm=float(height),
                    selected_element_count=0,selected_element_volume_mm3=0.,
                    geometric_cylinder_volume_mm3=float(np.pi*(diameter/2)**2*height),
                    volume_weighted_mean_MPa=missing,element_mean_MPa=missing,element_median_MPa=missing,
                    volume_weighted_median_MPa=missing,weighted_mean_per_volume_MPa_per_mm3=missing,
                    element_mean_per_volume_MPa_per_mm3=missing,median_per_volume_MPa_per_mm3=missing,
                    selection_status='EMPTY_ROI_NO_MATERIAL_STRESS_UNAVAILABLE'))
                print(f'WARNING Hole {hid}, D={diameter:g} mm: empty material selection; stress unavailable',flush=True)
                continue""")
            source=replace(source,'                median_per_volume_MPa_per_mm3=med / volume,',
                "                median_per_volume_MPa_per_mm3=med / volume,\n                selection_status='MATERIAL_SELECTED',")
            source=replace(source,'            ax.annotate(txt, (xx, yy),',
                '            if not np.isfinite(xx) or not np.isfinite(yy):continue\n            ax.annotate(txt, (xx, yy),')
            source=replace(source,'            ax[0, 0].annotate(',
                "            if not np.isfinite(rr['volume_weighted_mean_MPa']):continue\n            ax[0, 0].annotate(")
            source=replace(source,'    fig.tight_layout()\n    fig.savefig(output_path, dpi=220)',
                "    if not np.all(np.isfinite(y1)):\n        ax.text(.02,.02,'N/A selections appear as gaps; see CSV status',transform=ax.transAxes,fontsize=9)\n    fig.tight_layout()\n    fig.savefig(output_path, dpi=220)")
            source=replace(source,"fig.suptitle(f'SYS-8 sensitivity study | Hole {hid} | Cylinder height = {height:g} mm')",
                "fig.suptitle(f'Reference-A sensitivity study | Hole {hid} | Cylinder height = {height:g} mm' + (' | Empty ROIs: N/A' if any(r['selected_element_count']==0 for r in sub) else ''))")
            source=source.replace('writer.writerows(records)',"writer.writerows([{k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()} for row in records])")
            source=replace(source,'        writer.writerows(rows)',
                "        writer.writerows([{k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()} for row in rows])\n    with (out/'sensitivity_warnings.csv').open('w',newline='',encoding='utf-8-sig') as stream:\n        writer=csv.DictWriter(stream,fieldnames=['hole_id','diameter_mm','selection_status']);writer.writeheader()\n        writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows if r['selected_element_count']==0)")
        if path.name=='interface_micromotion.py':
            source=replace(source,'        write_samples(output, interfaces)',
                '        write_samples(output, interfaces)\n        from publication_views import write_micromotion_views\n        write_micromotion_views(model, interfaces, output, SETTINGS)')

            source=replace(source,'from interface_nsl import load_translations','from initial_reference import load_translations')
            source=replace(source,'    times = np.asarray(rst.time_values, float)',
                "    if target==0 and SETTINGS.get('reference_state')=='initial_unloaded':return -1\n    times = np.asarray(rst.time_values, float)")
            source=assign(source,'DEFAULT_INTERFACE_PAIRS','INTERFACE_PAIRS')
            source=replace(source,'for number in (1, 2, 3):','for number in BONE_REFS:')
            source=replace(source,'(refs == 1)','(refs == PROXIMAL_REF)')
            source=replace(source,'(refs == 2)','(refs == DISTAL_REF)')
            source=replace(source,'(refs == 3)','(refs == GRAFT_REF)')
            source=replace(source,'[1, 2, 3, int(plate_ref)]','[*BONE_REFS, int(plate_ref)]')
            source=replace(source,"'expected_applied_torsion_Nm': 10,","'expected_applied_torsion_Nm': SETTINGS['applied_torque_Nm'],")
            source=source.replace('locked-preload to 10 Nm torsion',"locked-preload to {LOAD_DESCRIPTION}")
            source=source.replace("fig.suptitle('Host–graft interface micromotion maxima | locked-preload to {LOAD_DESCRIPTION}')",
                                  "fig.suptitle(f'Host–graft interface micromotion maxima | locked-preload to {LOAD_DESCRIPTION}')")
            # Preserve the transverse algorithm; add an explicit dovetail branch.
            source=replace(source,'def scatter_data(model, name,','def scatter_data_planar(model, name,')
            source+='\n\ndef scatter_data(*args, **kwargs):\n    if SETTINGS["osteotomy"] == "dovetail":\n        from surface_pairing import scatter_data_surface\n        return scatter_data_surface(*args, **kwargs, max_gap_mm=SETTINGS.get("pairing_max_gap_mm", 1.0))\n    return scatter_data_planar(*args, **kwargs)\n'
            source=replace(source,'from initial_reference import load_translations','from initial_reference import load_translations\nfrom stage_timing import timed')
            source=replace(source,'interfaces[name] = scatter_data(model, name,',"interfaces[name] = timed(f'{model}: {name} micromotion pairing', scatter_data, model, name,")
            source=replace(source,"        draw_maps(model, interfaces, output)",
                "        for junction, data in interfaces.items():\n            if 'local_reference_normals' in data:\n                np.savetxt(output / f'{junction}_local_reference_normals.csv', np.column_stack([data['host_node_ids'], data['local_reference_normals']]), delimiter=',', header='node_id,nx,ny,nz', comments='')\n        draw_maps(model, interfaces, output)")
            source=source.replace("'method': 'Quadratic projected host-to-graft pairing; fixed-normal relative translation increment (final minus locked preload)',",
                "'method': ('Quadratic 3D closest opposing-surface pairing; fixed local reference normals' if SETTINGS['osteotomy']=='dovetail' else 'v13 quadratic planar projection; fixed reference normal'),")
        if path.name=='geometry_approval_v11.py':
            source=replace(source,"    _images(folder/'plate_results.vtu',surfaces,body,cuts,out)",
                "    _images(folder/'plate_results.vtu',surfaces,body,cuts,out)\n    from publication_views import write_midshaft_geometry\n    write_midshaft_geometry(folder/'plate_results.vtu',surfaces,body,cuts,out)")

            for old,new in [('bodies[1]','bodies[PROXIMAL_REF]'),('bodies[2]','bodies[DISTAL_REF]'),('bodies[3]','bodies[GRAFT_REF]')]:source=source.replace(old,new)
            source=source.replace("cloudcolors={1:'#b7b6a9',2:'#b7b6a9',3:'#e8cba5'}","cloudcolors={PROXIMAL_REF:'#b7b6a9',DISTAL_REF:'#b7b6a9',GRAFT_REF:'#e8cba5'}")
            source=source.replace('for key in (1,2,3):','for key in BONE_REFS:').replace('for k in (1,2,3):','for k in BONE_REFS:')
            source=replace(source,"chosen={'proximal':14,'distal':23}[name]","chosen=selected_contact_ids('A')[name]")
            source=replace(source,"physical_contact_side={'proximal':14,'distal':23}","physical_contact_side=selected_contact_ids('A'), physical_contact_side_by_mesh={case:selected_contact_ids(case) for case in CASES}")
            source=replace(source,"(('proximal_host',1),('graft_midshaft',3),('distal_host',2))",
                                  "(('proximal_host',PROXIMAL_REF),('graft_midshaft',GRAFT_REF),('distal_host',DISTAL_REF))")
        if path.name=='loadshare_contact.py':
            source=replace(source,'from loadshare_math import contact_quad_tri6','from fast_contact import contact_quad_tri6')
            source=replace(source,'inactive_area_tol_mm2=1e-6):','inactive_area_tol_mm2=1e-6, *, single_state=False):')
            source=replace(source,'headers={k:rst._element_solution_header(k) for k in (k0,k1)}',
                'headers={k:rst._element_solution_header(k) for k in dict.fromkeys((k0,k1))}')
            source=replace(source,'    for k,disp_ids,disp in ((k0,disp0_ids,disp0),(k1,disp1_ids,disp1)):',
                "    work=((k0,disp0_ids,disp0),(k1,disp1_ids,disp1))\n    if single_state:\n        if k0!=k1:raise ValueError('Single contact state requires identical state indexes')\n        work=work[:1]\n    for k,disp_ids,disp in work:")
            source=replace(source,'    outcomes=[];maps=[]',
                '    reference_coords=lookup(mesh.nnum,mesh.nodes,tri_nodes)*factor\n    outcomes=[];maps=[]')
            source=replace(source,'        F=np.zeros(3);M=np.zeros(3);Ageom=0.;Apositive=0.;samples=[]',
                '        current_coords=reference_coords+lookup(disp_ids,disp,tri_nodes)\n        F=np.zeros(3);M=np.zeros(3);Ageom=0.;Apositive=0.;samples=[]')
            source=replace(source,'            conn=tri_nodes[local_index]\n            x0=lookup(mesh.nnum,mesh.nodes,conn)*factor\n            u=lookup(disp_ids,disp,conn)\n            x=x0+u',
                '            x=current_coords[local_index]')
        if path.name=='loadshare_sections.py':
            source=replace(source,'from interface_nsl import load_translations','from initial_reference import load_translations')
            source=replace(source,'    ix,_,base=header if header is not None else rst._element_solution_header(k)',
                "    if k == -1:\n        from initial_reference import require_initial\n        require_initial();return np.zeros((4,6))\n    ix,_,base=header if header is not None else rst._element_solution_header(k)")
            source=replace(source,'headers={k:rst._element_solution_header(k) for k in (k0,k1)}','headers={k:(None if k==-1 else rst._element_solution_header(k)) for k in (k0,k1)}')
            source=replace(source,'float(rst.time_values[k])','state_time(rst,k)')
            source=replace(source,'excluded=(1,2,3,4)','excluded=(*BONE_REFS,IMPLANT_REF)')
            source=replace(source,'range(1,13)','BODY_REFS')
            source=replace(source,'if not (1<=body<=12):continue',"if body not in BODY_REFS:raise ValueError('Unclassified solid body in section')")
            start="    labels={1:'proximal_host',2:'distal_host',3:'graft',4:'plate',**{i:f'screw_{i-4}' for i in range(5,13)}}"
            source=replace(source,start,'    labels=BODY_LABELS')
            source=replace(source,"'bone_or_graft' if body<=3 else 'implant'","'bone_or_graft' if body in BONE_REFS else 'implant'")
        if path.name=='loadshare_run.py':
            source=replace(source,'        plot_contact_maps(model,contact_maps,out)',
                '        plot_contact_maps(model,contact_maps,out)\n        from publication_views import write_contact_views\n        write_contact_views(model,surfaces,contact_maps,out,SETTINGS,rst,mesh,k1,fac,sf,disp)')

            source=replace(source,'from interface_nsl import load_translations','from initial_reference import load_translations, compute_contact')
            source=replace(source,'from loadshare_contact import compute_contact,cnd_read','from loadshare_contact import cnd_read')
            source=replace(source,'    try:values,ids,dof=rst.nodal_reaction_forces(k)',
                "    if k == -1:\n        from initial_reference import initial_reaction\n        return initial_reaction()\n    try:values,ids,dof=rst.nodal_reaction_forces(k)")
            source=replace(source,'range(1,13)','BODY_REFS')
            source=replace(source,'from loadshare_contact import cnd_read','from loadshare_contact import cnd_read\nfrom stage_timing import timed')
            source=replace(source,'states,maps=compute_contact(rst,mesh,off,model,name,',"states,maps=timed(f'{model}: {name} contact integration', compute_contact, rst,mesh,off,model,name,")
            source=replace(source,'        plot_contact_maps(model,contact_maps,out)',"        timed(f'{model}: contact map figures', plot_contact_maps, model,contact_maps,out)")
            source=replace(source,'rows,decoders=recover_sections(rst,mesh,off,cuts,',"rows,decoders=timed(f'{model}: section stress integration', recover_sections, rst,mesh,off,cuts,")
            source=replace(source,"        for prefix in ('final','proximal','distal'):\n            fig.savefig(folder/f'{prefix}_{base}.png',dpi=200)",
                "        primary=folder/f'final_{base}.png'\n        fig.savefig(primary,dpi=200)\n        from shutil import copyfile\n        for prefix in ('proximal','distal'):\n            copyfile(primary,folder/f'{prefix}_{base}.png')")
            source=replace(source,"chosen_id={'proximal':14,'distal':23}[name]","chosen_id=selected_contact_ids(model)[name]")
            source=replace(source,'(14,23),fac','tuple(selected_contact_ids(model).values()),fac')
            source=replace(source,'                pre,final=states',
                "                from contact_reporting import host_reporting_states\n                pre,final=host_reporting_states(states, surfaces[name]['selected']['body_ref'], surfaces[name]['host']['body_ref'])")
            source=replace(source,"row={'model':model,'junction':name,'status':'NORMAL_CONTACT_PRESSURE_ONLY',",
                "row={'model':model,'junction':name,'status':'NORMAL_CONTACT_PRESSURE_ONLY',\n                     'contact_side_real_id':surfaces[name]['selected']['real_id'],\n                     'selected_body_ref':surfaces[name]['selected']['body_ref'],\n                     'reporting_receiver_body_ref':surfaces[name]['host']['body_ref'],\n                     'reporting_convention':'normal contact action on host; raw selected-side states retained',\n                     'selected_to_reporting_sign':pre['selected_to_reporting_sign'],")
            source=replace(source,'native0,why0=integrate_native(samplefile,name,preload_time,origin,axis)',
                "from contact_reporting import integrate_native_on_host\n                native0,why0=integrate_native_on_host(samplefile,name,preload_time,origin,axis,surfaces[name]['host']['body_ref'])")
            source=replace(source,'native1,why1=integrate_native(samplefile,name,final_time,origin,axis)',
                "native1,why1=integrate_native_on_host(samplefile,name,final_time,origin,axis,surfaces[name]['host']['body_ref'])")
        if path.name=='solver_validation_v10.py':
            source=optional_solver_log_source(source)
            source=assign(source,'KINDS','CASES')
            source=replace(source,'        for state in states:\n',
                "        for state in states:\n            if state.get('status')=='USER_DEFINED_UNLOADED_INITIAL_NOT_SAVED_ECT':\n                rows.append({'model':model,'junction':junction,'time':0.,'status':'INITIAL_REFERENCE_NOT_A_SAVED_CND_STATE'});continue\n")
            source=replace(source,"if pre is None:warnings.append(f'No converged monitor row at preload time {preload_time:g}')",
                "if pre is None and SETTINGS.get('reference_state')!='initial_unloaded':warnings.append(f'No converged monitor row at preload time {preload_time:g}')")
        if path.name in configured:
            source=source.replace("'ABCD'",'CASES').replace('np.arange(4)','np.arange(len(CASES))')
            source=source.replace('range(4),KINDS','range(len(KINDS)),KINDS')
        presentation=configured|{'plot_plate.py','preview_fit.py','sensitivity.py','export_plate_and_axes.py'}
        if profile['implant_kind']=='nail' and path.name in presentation:
            # Preserve compatibility data fields/paths; change human plot titles.
            source=source.replace('fixation-plate','fixation-nail').replace('Actual fixation-plate','Actual fixation-nail')
            for old,new in [('in the plate','in the nail'),('actual plate','actual nail'),('full plate','full nail'),
                            ('Plate geometry','Nail geometry'),('Plate von Mises','Nail von Mises'),("'Plate':","'Nail':"),
                            ('plate elements intersecting','nail elements intersecting'),
                            ('Plate / implant','Nail / implant'),('Implant (plate and crossing screws)','Implant (nail and crossing screws)')]:source=source.replace(old,new)
        if path.name in configured:
            source=source.replace("'locked_preload_time':preload_time", "'reference_state':SETTINGS.get('reference_state','saved_preload'),'reference_time':preload_time,'locked_preload_time':preload_time")
        if profile.get('reference_state')=='initial_unloaded' and path.name in presentation:
            source=source.replace('from the preload-locked state t=2','from the user-defined unloaded initial state t=0')
            source=source.replace('locked-preload','unloaded initial reference').replace('locked preload','unloaded initial reference').replace('preload-locked','unloaded initial')
        if path.name in configured:source=runtime_ranges(source)
        if path.name=='plot_plate.py':
            start=source.index('def stress_limits(mesh):')
            end=source.index('\ndef save_render(',start)
            source=source[:start]+'''def stress_limits(mesh):
    """One display range for every model; original stress arrays are unchanged."""
    from figure_style import settings
    return (0.,settings()['stress_max_MPa'])

'''+source[end:]
            source=source.replace("cmap='viridis'", "cmap='turbo'")
            source=source.replace("cmap='turbo'", 'cmap=stress_cmap()')
            source=source.replace('clim=stress_limits(mesh)',"above_color='#7a0403', clim=stress_limits(mesh)")
            source=source.replace("BAR_ARGS = {", "from figure_style import settings,stress_cmap\nBAR_ARGS = {\n    'above_label': f\"Over {settings()['stress_max_MPa']:g}\",")
        # Presentation-only output resolution; frozen numerical kernels remain
        # byte-identical because they contain no figure output calls.
        source=re.sub(r'(dpi\s*[=:]\s*)(?:150|180|200|210|220|250)\b',r'\g<1>300',source)
        source=source.replace("'savefig.dpi': 220", "'savefig.dpi': 300")
        source=relocate_study_defaults(source)
        ast.parse(source)
        if source==original:
            (destination/path.name).write_bytes(path.read_bytes())
        else:
            (destination/path.name).write_text(source,encoding='utf-8',newline='\n')
        manifest.append({'module':path.name,'reference_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'configured_sha256':hashlib.sha256((destination/path.name).read_bytes()).hexdigest(),
                         'routing_or_geometry_adaptation':source!=original})
    for name in ('model_runtime.py','study_profile.py','surface_pairing.py','contact_reporting.py','initial_reference.py','fast_regions.py','stage_timing.py','fast_contact.py','publication_views.py','figure_style.py','figure_presentation.py'):
        (destination/name).write_bytes((support/name).read_bytes())
        digest=hashlib.sha256((destination/name).read_bytes()).hexdigest()
        manifest.append({'module':name,'reference_sha256':None,'support_sha256':digest,
                         'configured_sha256':digest,'routing_or_geometry_adaptation':True})
    (destination/'adaptation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
