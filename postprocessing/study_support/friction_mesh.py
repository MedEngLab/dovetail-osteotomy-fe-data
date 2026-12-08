"""Compare physical ANSYS meshes without depending on RST record order.

No input mesh is reordered or changed. Canonical copies match original IDs,
all ten element attributes, and physical connectivity. CONTA174 uses its eight
surface slots, consistently with the established inventory/micromotion methods;
optional following contact-search references are retained as diagnostic hashes.
"""
from __future__ import annotations
import hashlib
import numpy as np

COORDINATE_TOLERANCE_MM = 1e-9
# Exact supported record layouts observed in this study and used by v13.
LAYOUTS = {187:(10,(20,)), 174:(8,(18,20)), 170:(8,(18,)), 179:(3,(13,))}


def signature(*arrays):
    result = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        result.update(str(a.shape).encode()); result.update(str(a.dtype).encode())
        result.update(memoryview(a).cast('B'))
    return result.hexdigest()


def physical_mesh(mesh, length_factor):
    """Snapshot original coordinates/element identities into canonical ID order.

    Matching tolerates only 1e-9 mm absolute coordinate roundoff, with no relative
    tolerance. Integers/connectivity must match exactly. Unknown element layouts
    fail rather than skipping potentially load-bearing physical elements.
    """
    nnum = np.asarray(mesh.nnum)
    xyz = np.asarray(mesh.nodes,dtype=np.float64)*length_factor
    if nnum.ndim != 1 or xyz.shape != (len(nnum),3) or not np.isfinite(xyz).all():
        raise ValueError('Invalid original mesh coordinates/node IDs')
    order = np.argsort(nnum)
    ids = nnum[order].astype('<i8')
    if len(ids)==0 or ids[0]<=0 or np.any(np.diff(ids)<=0):
        raise ValueError('Original mesh node IDs must be positive and unique')
    offsets = np.asarray(mesh._elem_off)
    records = np.asarray(mesh._elem)
    types = np.asarray(mesh.etype)
    if len(offsets)!=len(types)+1 or offsets[0]!=0 or offsets[-1]!=len(records) or np.any(np.diff(offsets)<10):
        raise ValueError('Invalid element record offsets/layout')
    unknown = set(map(int,np.unique(types)))-set(LAYOUTS)
    if unknown:
        raise ValueError('Physical mesh comparison needs a verified layout for element types '+str(sorted(unknown)))
    starts = offsets[:-1]; lengths = np.diff(offsets)
    all_ids = records[starts+8]
    if np.any(all_ids<=0) or len(np.unique(all_ids))!=len(all_ids):
        raise ValueError('Original element IDs must be positive and unique')
    elements, original_order, trailers = {}, {}, None
    for kind in sorted(map(int,np.unique(types))):
        count, allowed_lengths = LAYOUTS[kind]
        indexes = np.flatnonzero(types==kind)
        if not np.isin(lengths[indexes],allowed_lengths).all():
            raise ValueError(f'Unexpected {kind} record length; physical node slots need verification')
        original_order[kind] = all_ids[indexes].astype('<i8')
        sorted_indexes = indexes[np.argsort(all_ids[indexes])]
        selected = starts[sorted_indexes]
        table = np.empty((len(selected),10+count),dtype='<i8')
        for first in range(0,len(selected),8192):
            end = min(len(selected),first+8192)
            table[first:end] = records[selected[first:end,None]+np.arange(10+count)]
        elements[kind] = table
        if kind==174:
            extra = lengths[sorted_indexes]-18
            trailers = np.zeros((len(selected),4),dtype='<i8')
            trailers[:,0] = all_ids[sorted_indexes]; trailers[:,1] = extra
            present = np.flatnonzero(extra==2)
            trailers[present,2:] = records[selected[present,None]+np.arange(18,20)]
    return {'node_ids':ids,'coordinates_mm':xyz[order], 'elements':elements,
            'original_element_order':original_order,
            'physical_topology_sha256':signature(ids,*[elements[k] for k in sorted(elements)]),
            'contact_search_trailer_sha256':None if trailers is None else signature(trailers)}


def compare_physical_mesh(reference, other):
    """Return explicit physical differences and harmless representation changes."""
    errors = []; max_difference = None; changed_nodes = None
    node_ids_equal = np.array_equal(reference['node_ids'],other['node_ids'])
    if not node_ids_equal:
        errors.append('Original mesh node ID set differs from mu=0.4')
    else:
        distance = np.linalg.norm(other['coordinates_mm']-reference['coordinates_mm'],axis=1)
        max_difference = float(distance.max())
        changed_nodes = int(np.count_nonzero(distance))
        if max_difference > COORDINATE_TOLERANCE_MM:
            errors.append(f'Original node coordinates differ by {max_difference:.6g} mm; tolerance is {COORDINATE_TOLERANCE_MM:g} mm')
    a, b = reference['elements'], other['elements']
    types_equal = set(a)==set(b)
    if not types_equal:
        errors.append('Physical element types differ from mu=0.4')
    reordered = []
    for kind in sorted(set(a)&set(b)):
        x,y = a[kind],b[kind]
        if x.shape!=y.shape or not np.array_equal(x[:,8],y[:,8]):
            errors.append(f'{kind}: original element ID set/count differs from mu=0.4')
            continue
        if not np.array_equal(x[:,:10],y[:,:10]):
            bad = np.flatnonzero(np.any(x[:,:10]!=y[:,:10],axis=1))
            errors.append(f'{kind}: material/body/contact/section/coordinate/death attributes differ at element IDs {x[bad[:5],8].tolist()}')
        if not np.array_equal(x[:,10:],y[:,10:]):
            bad = np.flatnonzero(np.any(x[:,10:]!=y[:,10:],axis=1))
            errors.append(f'{kind}: physical node connectivity differs at element IDs {x[bad[:5],8].tolist()}')
        if not np.array_equal(reference['original_element_order'][kind],other['original_element_order'][kind]):
            reordered.append(kind)
    return {'equivalent_physical_mesh':not errors, 'errors':errors,
            'comparison_basis':'Original IDs; exact element attributes and physical connectivity; absolute coordinate tolerance only',
            'coordinate_tolerance_mm':COORDINATE_TOLERANCE_MM,
            'original_node_ids_match':bool(node_ids_equal),
            'maximum_coordinate_difference_mm':max_difference,
            'nodes_with_coordinate_roundoff_or_change':changed_nodes,
            'reordered_element_types':reordered,
            'canonical_topology_sha256':other['physical_topology_sha256'],
            'reference_topology_sha256':reference['physical_topology_sha256'],
            'contact_search_trailers_differ':reference['contact_search_trailer_sha256']!=other['contact_search_trailer_sha256'],
            'ignored_contact_search_fields':'Only optional two trailing CONTA174 neighbor/search references beyond the established eight face slots; raw record hashes remain in the audit.'}
