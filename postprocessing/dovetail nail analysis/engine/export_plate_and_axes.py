"""Extract one ANSYS RST's plate-only SOLID187 mesh and stress, and optionally
calibrate screw-hole axes from original plate-side bonded contact surface nodes.

Read-only source RST. Needs ansys-mapdl-reader, PyVista, NumPy, SciPy.
Result set is ZERO-BASED here to match PyMAPDL reader; default is final saved set.
Every coordinate and stress conversion is EXPLICIT: --length-unit and --stress-unit.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pyvista as pv
from ansys.mapdl import reader
from fit_hole_axes import fit_two_coaxial_cylinders


def node_xyz(mesh, numbers):
    """Safely map original ANSYS node IDs to original global XYZ."""
    ids = np.asarray(numbers, dtype=np.int64)
    ix = np.searchsorted(mesh.nnum, ids)
    if np.any(ix >= len(mesh.nnum)) or not np.array_equal(mesh.nnum[ix], ids):
        raise ValueError('A requested ANSYS node number is missing')
    return np.asarray(mesh.nodes[ix], dtype=float)


def face6(conn):
    """Map the triangular degeneration of CONTA174 into six true face nodes."""
    a = np.asarray(conn, dtype=np.int64)
    if len(a) >= 8 and a[2] == a[3] == a[6]:
        q = a[[0,1,2,4,5,7]]
        if len(set(q)) != 6: raise ValueError('Duplicate tri6 nodes')
        return q
    raise ValueError('Contact element does not match expected triangular CONTA174 topology')


def get_plate_contact_points(mesh, plate_element_indices, contact_pairs, length_factor):
    """Use contact real constant IDs and membership in plate SOLID187 nodes.

    Contact coordinates use original reference configuration, not deformed mesh.
    """
    offsets = mesh._elem_off[:-1]
    # Collect every plate node (not just corner nodes) for plate-side matching.
    plate_nodes = set()
    for ix in plate_element_indices:
        pos = int(offsets[ix]); plate_nodes.update(map(int, mesh._elem[pos+10:pos+20]))
    real = np.asarray(mesh.elem_real_constant)
    types = np.asarray(mesh.etype)
    answer = {}
    for number, pair in enumerate(contact_pairs, start=1):
        candidates = np.flatnonzero(np.isin(real, pair) & np.isin(types, [170,174]))
        chosen=[]
        for ix in candidates:
            lo=int(offsets[ix]); hi=int(mesh._elem_off[ix+1])
            conn = mesh._elem[lo+10:lo+18]
            conn = np.asarray(conn[conn > 0], dtype=np.int64)
            if len(conn) and all(int(n) in plate_nodes for n in conn):
                if int(types[ix]) == 174:
                    chosen.append((174,face6(conn)))
        # Do NOT silently use differently ordered TARGE170 faces as CONTA174.
        if not chosen:
            raise ValueError(f'Hole {number}: no plate-member CONTA174 faces under pair {pair}; inspect contacts')
        unique = {tuple(sorted(int(v) for v in q[:3])):q for _,q in chosen}
        conn = np.stack(list(unique.values()))
        nums = np.unique(conn)
        points = node_xyz(mesh, nums) * length_factor
        xyz = node_xyz(mesh, conn.ravel()).reshape(-1,6,3)*length_factor
        # Outward normal sign is not relevant for an unsigned cylindrical fit.
        normals = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
        valid=np.linalg.norm(normals,axis=1)>1e-10
        normals=normals[valid]
        answer[number] = (points, normals, len(unique))
    return answer


def load_reference(reference_file):
    data=json.loads(Path(reference_file).read_text(encoding='utf-8'))
    if data.get('definition_case') != 'SYS-8':
        raise ValueError('Unexpected screw-geometry provenance in reference file')
    pairs=data['real_constant_pairs']
    if len(pairs)!=8: raise ValueError('Eight contact pairs are required')
    return data,pairs


def extract(rst_path, output, config_output, reference_file, fit_geometry,
            plate_ref, length_unit, stress_unit, result_set, reader_result=None):
    """Output actual quadratic tetrahedra and elementally averaged von Mises."""
    path=Path(rst_path)
    # Explicit input units avoid assuming a model-specific /UNITS convention.
    lf={'m':1000.0,'mm':1.0}[length_unit]
    sf={'Pa':1e-6,'MPa':1.0}[stress_unit]
    r=reader_result if reader_result is not None else reader.read_binary(path,read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
    m=r.mesh
    if r.grid is not None: raise RuntimeError('Unexpected entire-model VTK allocation')
    k=r.nsets-1 if result_set is None else result_set
    if not (0 <= k < r.nsets): raise ValueError(f'Invalid zero-based set {k}; nsets={r.nsets}')
    print('Saved sets:',r.nsets,'| selected zero-based:',k,'| time:',r.time_values[k],flush=True)
    off=m._elem_off[:-1]
    refs=np.asarray(m._elem[off+1],dtype=np.int64)
    plate=np.flatnonzero((refs==plate_ref) & (m.etype==187))
    if len(plate)<1:raise RuntimeError('No SOLID187 plate elements for requested type reference')
    print('Plate elements:',len(plate),flush=True)
    # Contact-based fit is run ONLY on the reference mesh SYS-8 by default.
    if fit_geometry:
        reference,pairs=load_reference(reference_file)
        print('Reading plate-side contact triangles and fitting coaxial cylinders...',flush=True)
        surfaces=get_plate_contact_points(m,plate,pairs,lf)
        prior={int(v['screw']):v for v in reference['sphere_definitions']}
        holes=[]
        for i in range(1,9):
            xyz,normals,nfaces=surfaces[i]
            anchor=np.array(prior[i]['center_m'])*1000.0
            fitted=fit_two_coaxial_cylinders(xyz, normals, anchor)
            fitted.update(id=i, number_contact_faces=nfaces,
                          reference_bbox_center_mm=anchor.tolist(),
                          reference_contact_pair=pairs[i-1])
            holes.append(fitted)
            print(f"Hole {i}: {fitted['fit_status']} | axis={np.round(fitted['axis'],4)} | "
                  f"radii={fitted['inner_radius_mm']:.3f}, {fitted['outer_radius_mm']:.3f} mm | "
                  f"median residual={fitted['median_radial_residual_mm']:.3f} mm",flush=True)
        cfg={'reference_mesh':'SYS-8','reference_source':str(path),
             'fit_method':'Robust nearest-two-coaxial-radii surface fit; real plate-side CONTA174 nodes',
             'default_diameter_mm':5.5,'default_height_mm':8.0,'default_axis':[0.0,0.0,1.0],
             'holes':[{'id':h['id'],'center_mm':h['center_mm'],'axis':h['axis'],
                       'fit_status':h['fit_status'],
                       'diameter_mm':5.5,'height_mm':8.0} for h in holes],
             'fit_diagnostics':holes,
             'review_approved':False,
             'warning':'Set review_approved true only after validating all eight axes and cylinder overlays in ParaView.'}
        Path(config_output).parent.mkdir(parents=True,exist_ok=True)
        Path(config_output).write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        print('Wrote unapproved geometry config:',config_output,flush=True)
    # Collect node numbers for the plate only, preserving SOLID187 10-node order.
    conn=np.empty((len(plate),10),dtype=np.int64)
    enums=np.empty(len(plate),dtype=np.int64)
    for a in range(0,len(plate),10000):
        sel=plate[a:a+10000]
        conn[a:a+len(sel)]=m._elem[off[sel,None]+np.arange(10,20)]
        enums[a:a+len(sel)]=m._elem[off[sel]+8]
    unique_nodes,inverse=np.unique(conn,return_inverse=True)
    xyz=node_xyz(m,unique_nodes)*lf
    cells=np.column_stack([np.full(len(plate),10,dtype=np.int64),inverse.reshape(-1,10)]).ravel()
    types=np.full(len(plate),pv.CellType.QUADRATIC_TETRA,dtype=np.uint8)
    grid=pv.UnstructuredGrid(cells,types,xyz)
    # Elemental stress: average the four recovered corner tensors then take VM.
    # Not equal to averaging four corner von Mises values or to GP integration.
    ix, _, base=r._element_solution_header(k)
    vm=np.empty(len(plate),dtype=float)
    key=r.ELEMENT_INDEX_TABLE_KEYS.index('ENS')
    for j,i in enumerate(plate):
        if ix[i] <= 0:raise ValueError(f'No saved solution pointer for plate element {int(enums[j])}')
        addr=int(base)+int(ix[i]); pointers=r.read_record(addr)
        ptr=int(pointers[key])
        if ptr<=0:raise ValueError(f'No ENS stress record for plate element {int(enums[j])}')
        stress=np.asarray(r.read_record(addr+ptr),dtype=float)
        if len(stress)!=24:raise ValueError('Expected SOLID187 4-corner x 6-component ENS')
        xx,yy,zz,xy,yz,xz=stress.reshape(4,6).mean(axis=0)*sf
        vm[j]=np.sqrt(.5*((xx-yy)**2+(yy-zz)**2+(zz-xx)**2)+3*(xy*xy+yz*yz+xz*xz))
        if j and j%50000==0:print('Stress records:',j,'/',len(plate),flush=True)
    if not np.all(np.isfinite(vm)):raise ValueError('Nonfinite recovered VM stresses')
    grid.cell_data['von_mises_MPa']=vm
    grid.cell_data['ansys_element_id']=enums
    grid.field_data['zero_based_result_set']=np.array([k],dtype=np.int32)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    grid.save(output)
    metadata={'rst_file':str(path),'plate_element_type_ref':plate_ref,'element_type':'SOLID187',
              'selected_result_set_zero_based':int(k),'time_value':float(r.time_values[k]),
              'n_plate_elements':len(plate),'n_plate_nodes':len(unique_nodes),
              'input_length_unit':length_unit,'input_stress_unit':stress_unit,
              'export_length_unit':'mm','export_stress_unit':'MPa',
              'stress_definition':'von Mises of mean of 4 saved ENS corner stress tensors',
              'requires_ANSYS_reference_validation':True}
    Path(output).with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Wrote plate mesh:',output, '| cells:',grid.n_cells,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rst',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=Path('config/reference_screw_regions.json'))
    p.add_argument('--config-output',type=Path,default=Path('config/holes_fitted.json'))
    p.add_argument('--fit-geometry',action='store_true',help='Only for matching SYS-8 reference geometry')
    p.add_argument('--plate-ref',type=int,default=4)
    p.add_argument('--length-unit',choices=['m','mm'],required=True)
    p.add_argument('--stress-unit',choices=['Pa','MPa'],required=True)
    p.add_argument('--result-set-zero-based',type=int,default=None)
    a=p.parse_args()
    extract(a.rst,a.output,a.config_output,a.reference,a.fit_geometry,a.plate_ref,
            a.length_unit,a.stress_unit,a.result_set_zero_based)
