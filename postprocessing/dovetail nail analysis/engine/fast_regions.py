"""Vectorized broad-phase ROI candidates; the exact intersection test is unchanged.

Quadratic tetrahedron bounds use all ten original nodes, just as VTK get_cell
bounds do. Bounds are rebuilt on every call, so edited coordinates cannot leave
a stale geometry cache. Mixed/other cell types retain the original VTK path.
"""
import numpy as np


def candidate_cells(mesh,center,extent,chunk_size=8192):
    count=mesh.n_cells
    celltypes=np.asarray(mesh.celltypes)
    connectivity=np.asarray(mesh.cell_connectivity)
    if count and len(connectivity)==10*count and np.all(celltypes==24):
        nodes=connectivity.reshape(count,10)
        points=np.asarray(mesh.points)
        lower=np.asarray(center)-extent;upper=np.asarray(center)+extent
        pieces=[]
        for start in range(0,count,chunk_size):
            xyz=points[nodes[start:start+chunk_size]]
            minimum=xyz.min(axis=1);maximum=xyz.max(axis=1)
            keep=~np.any((minimum>upper)|(maximum<lower),axis=1)
            pieces.append(np.flatnonzero(keep)+start)
        return np.concatenate(pieces),points,nodes
    candidates=[]
    for cell_id in range(count):
        bounds=mesh.get_cell(cell_id).bounds
        if not any(bounds[2*k]>center[k]+extent[k] or bounds[2*k+1]<center[k]-extent[k] for k in range(3)):
            candidates.append(cell_id)
    return np.asarray(candidates,dtype=int),None,None
