from pathlib import Path
import sys,os,json,numpy as np
root=Path(__file__).resolve().parents[1]/'transverse nail analysis'
os.environ['FEMUR_MODEL_RUNTIME']=str(root/'run_state/torsion/runtime.json')
sys.path.insert(0,str(root/'engine'))
from model_runtime import SETTINGS,IMPLANT_REF
from ansys.mapdl import reader
import pyvista as pv
from analyze_plate import select_region
rst=reader.read_binary(root/SETTINGS['load_cases']['torsion']['studies']/'A/file.rst',read_mesh=True,parse_vtk=False,flag_vtk_parse=False)
m=rst.mesh;off=m._elem_off[:-1];refs=m._elem[off+1]
selected=np.flatnonzero((m.etype==187)&(refs==IMPLANT_REF));con=m._elem[off[selected,None]+np.arange(10,20)]
ids,inverse=np.unique(con,return_inverse=True)
factor=1000. if SETTINGS['unit_checks']['A']['length']=='m' else 1.
grid=pv.UnstructuredGrid(np.column_stack([np.full(len(selected),10),inverse.reshape(-1,10)]).ravel(),np.full(len(selected),pv.CellType.QUADRATIC_TETRA,dtype=np.uint8),m.nodes[np.searchsorted(m.nnum,ids)]*factor)
holes=json.loads((root/'run_state/torsion/holes_fitted.json').read_text())['holes']
rows=[]
for h in holes:
    for diameter in SETTINGS.get('sensitivity_diameters_mm',(5.5,6.,6.5,7.)):
        elements=select_region(grid,h['center_mm'],h['axis'],diameter,float(SETTINGS['roi']['height_mm']))
        rows.append({'hole_id':h['id'],'diameter_mm':diameter,'height_mm':float(SETTINGS['roi']['height_mm']),'selected_elements':len(elements)})
        print(rows[-1],flush=True)
(root/'run_state/torsion/roi_geometry_check_A.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
