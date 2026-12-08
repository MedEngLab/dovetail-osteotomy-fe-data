"""Quadratic 3D reference-surface pairing for nonplanar dovetail osteotomies.

Uses original geometry and displacement interpolation, never nearest-node
displacements. The local host normal is fixed in reference geometry; this is
a small-motion measure, not accumulated solver frictional sliding or contact GAP.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from interface_pairing import tri6_shape,plane_fit


def project_triangle(uv):
    """Euclidean projection onto r>=0, s>=0, r+s<=1."""
    uv=np.asarray(uv,float)
    if min(uv)>=0 and uv.sum()<=1:return uv
    candidates=[np.array([np.clip(uv[0],0,1),0.]),np.array([0.,np.clip(uv[1],0,1)])]
    a=np.clip((uv[0]-uv[1]+1)/2,0,1);candidates.append(np.array([a,1-a]))
    return min(candidates,key=lambda q:np.linalg.norm(q-uv))


def closest_quadratic_triangle(nodes,query):
    """Constrained Gauss-Newton minimization on a six-node curved triangle."""
    nodes=np.asarray(nodes,float);query=np.asarray(query,float)
    linear=np.linalg.lstsq(np.column_stack((nodes[1]-nodes[0],nodes[2]-nodes[0])),query-nodes[0],rcond=None)[0]
    best=None
    for start in (project_triangle(linear),np.array([1/3,1/3])):
        uv=start.copy()
        for _ in range(35):
            shape,deriv=tri6_shape(uv);xyz=shape@nodes;residual=xyz-query;J=nodes.T@deriv
            step=np.linalg.lstsq(J,residual,rcond=None)[0]
            objective=np.dot(residual,residual);proposal=uv
            for scale in (1.,.5,.25,.125,.0625,.03125):
                candidate=project_triangle(uv-scale*step);trial=tri6_shape(candidate)[0]@nodes-query
                if np.dot(trial,trial)<=objective+1e-20:proposal=candidate;break
            if np.linalg.norm(proposal-uv)<1e-11:uv=proposal;break
            uv=proposal
        shape,deriv=tri6_shape(uv);xyz=shape@nodes;J=nodes.T@deriv
        normal=np.cross(J[:,0],J[:,1]);length=np.linalg.norm(normal)
        if length<1e-12:continue
        result=(float(np.linalg.norm(xyz-query)),shape,xyz,normal/length)
        if best is None or result[0]<best[0]:best=result
    if best is None:raise ValueError('Degenerate opposing quadratic triangle')
    return best


def nodal_normals(surface):
    """Area-weighted outward host normals; shared sharp edges use a nodal mean."""
    ids=np.asarray(surface['node_ids']);sums=np.zeros((len(ids),3))
    natural=np.array([[0,0],[1,0],[0,1],[.5,0],[.5,.5],[0,.5]])
    for conn,xyz in zip(surface['tri_nodes'],surface['tri_coords_mm']):
        for node,uv in zip(conn,natural):
            J=np.asarray(xyz).T@tri6_shape(uv)[1]
            sums[np.searchsorted(ids,node)]+=np.cross(J[:,0],J[:,1])
    length=np.linalg.norm(sums,axis=1)
    if np.any(length<1e-12):raise ValueError('Host normal undefined at a fold or degenerate node')
    return sums/length[:,None]


class OpposingSurface3D:
    def __init__(self,coordinates,element_ids):
        self.xyz=np.asarray(coordinates,float);self.ids=np.asarray(element_ids)
        # A quadratic patch can bulge outside its Lagrange-node bounds. Its
        # equivalent Bezier control hull bounds the complete curved surface.
        control=self.xyz.copy()
        for edge,(a,b) in enumerate(((0,1),(1,2),(2,0)),3):
            control[:,edge]=2*self.xyz[:,edge]-.5*(self.xyz[:,a]+self.xyz[:,b])
        self.centers=control.mean(axis=1)
        self.radius=np.max(np.linalg.norm(control-self.centers[:,None,:],axis=2),axis=1)
        self.tree=cKDTree(self.centers)

    def pair(self,queries,host_normals,max_gap_mm=1.):
        target=np.full(len(queries),-1,int);shapes=np.zeros((len(queries),6));dist=np.full(len(queries),np.nan)
        search_radius=float(self.radius.max()+max_gap_mm)
        for i,(point,normal) in enumerate(zip(queries,host_normals)):
            candidates=np.asarray(self.tree.query_ball_point(point,search_radius),dtype=int)
            # The complete curved face lies in its Bezier control-hull sphere.
            # Its sphere distance is therefore a conservative lower bound on
            # every point of that face. Visit nearer bounds first and omit only
            # faces that cannot improve an already found solution or its 1e-9
            # distance tie-break. The constrained face solve stays unchanged.
            lower=np.maximum(0.,np.linalg.norm(self.centers[candidates]-point,axis=1)-self.radius[candidates])
            margin=2e-9+1e-12*max(1.,float(np.linalg.norm(point)))
            best=None
            for position in np.argsort(lower,kind='stable'):
                if best is not None and lower[position]>best[3]+margin:break
                face=candidates[position]
                if np.linalg.norm(self.centers[face]-point)>self.radius[face]+max_gap_mm:continue
                distance,shape,xyz,n=closest_quadratic_triangle(self.xyz[face],point)
                # Reject a nearby back-facing flank rather than jumping across
                # a dovetail fold. Tie-break by opposing alignment then ID.
                alignment=float(np.dot(normal,n))
                if distance>max_gap_mm or alignment>-.1:continue
                rank=(round(distance,9),alignment,int(self.ids[face]))
                if best is None or rank<best[0]:best=(rank,face,shape,distance)
            if best is not None:_,target[i],shapes[i],dist[i]=best
        return target,shapes,dist


def scatter_data_surface(model,name,host,graft,bodies,n0,u0,n1,u1,coverage_min=.90,max_gap_mm=1.):
    from interface_micromotion import lookup
    normals=nodal_normals(host)
    target,shape,residual=OpposingSurface3D(graft['tri_coords_mm'],graft['element_ids']).pair(host['coords_mm'],normals,max_gap_mm)
    accepted=target>=0;coverage=float(accepted.mean())
    if coverage<coverage_min:raise ValueError(f'{model} {name}: 3D quadratic pairing coverage {coverage:.1%} below {coverage_min:.0%}; inspect opposing faces')
    ids=host['node_ids'][accepted];faces=graft['tri_nodes'][target[accepted]];weights=shape[accepted]
    xa=host['coords_mm'][accepted];xb=np.einsum('ni,nij->nj',weights,graft['tri_coords_mm'][target[accepted]])
    relative=(np.einsum('ni,nij->nj',weights,lookup(n1,u1,faces)-lookup(n0,u0,faces))-
              (lookup(n1,u1,ids)-lookup(n0,u0,ids)))
    normals=normals[accepted];opening=np.einsum('ni,ni->n',relative,normals)
    tangent=np.linalg.norm(relative-opening[:,None]*normals,axis=1)
    gap=np.einsum('ni,ni->n',xb-xa,normals);mismatch=np.linalg.norm(xb-xa-gap[:,None]*normals,axis=1)
    direction=bodies[graft['body_ref']]['centroid']-bodies[host['body_ref']]['centroid']
    center,normal,basis,fit=plane_fit(np.vstack((host['coords_mm'],graft['coords_mm'])),direction)
    fit['normal_definition']='local outward host reference normals; area-weighted nodal means at shared edges'
    fit['pairing']='closest compatible opposing quadratic face in 3D; plane is display projection only'
    imax=int(np.argmax(opening));it=int(np.argmax(tangent));maximum=max(0.,float(opening[imax]))
    flags=['LOCAL_REFERENCE_NORMALS_FOR_NONPLANAR_INTERFACE','NORMALS_AT_SHARP_EDGES_ARE_NODAL_AVERAGES']
    if max(float(np.max(np.abs(opening))),float(tangent.max()))>.5:flags.append('INCREMENT_OVER_0P5MM_CHECK_DEFORMATION_AND_UNITS')
    return {'model':model,'junction':name,'host':host,'graft':graft,'host_node_ids':ids,
            'target_face_element_ids':graft['element_ids'][target[accepted]],'source_xyz_mm':xa,'target_xyz_mm':xb,
            'host_uv_mm':(xa-center)@basis,'graft_uv_mm':(graft['coords_mm']-center)@basis,
            'normal_mm':opening,'tangent_mm':tangent,'initial_signed_gap_mm':gap,'projected_mismatch_mm':mismatch,
            'pairing_residual_mm':residual[accepted],'coverage':coverage,'requested_host_nodes':len(host['node_ids']),
            'accepted_host_nodes':len(ids),'max_normal_opening_mm':maximum,'max_signed_normal_increment_mm':float(opening.max()),
            'min_signed_normal_increment_mm':float(opening.min()),'max_tangential_increment_mm':float(tangent.max()),
            'max_opening_node_id':int(ids[imax]) if maximum>0 else None,'max_tangent_node_id':int(ids[it]),
            'normal_host_to_graft':normal,'local_reference_normals':normals,'plane_fit':fit,'quality_flags':flags}
