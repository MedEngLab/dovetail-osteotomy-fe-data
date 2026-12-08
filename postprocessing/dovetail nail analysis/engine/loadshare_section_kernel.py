"""Subbu-derived quadratic SOLID187 section quadrature kernel.
Geometry mm; stress MPa. Forces N; internally moments N-mm, converted by caller.
"""

import numpy as np

EDGES=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))

SUBTETS=np.array([[0,4,6,7],[1,5,4,8],[2,6,5,9],[3,7,9,8],[4,9,5,6],[4,9,6,7],[4,9,7,8],[4,9,8,5]])

TRI_Q=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])

def tetra_shape(L):
    L=np.asarray(L);N=np.empty(L.shape[:-1]+(10,));N[...,:4]=L*(2*L-1)
    for e,(a,b) in enumerate(EDGES,4):N[...,e]=4*L[...,a]*L[...,b]
    return N

def child_nodes(L4):
    return np.vstack([L4,np.array([(L4[a]+L4[b])/2 for a,b in EDGES])])

def traction(s,n):
    xx,yy,zz,xy,yz,xz=np.moveaxis(np.asarray(s),-1,0)
    return np.stack([xx*n[0]+xy*n[1]+xz*n[2],xy*n[0]+yy*n[1]+yz*n[2],xz*n[0]+yz*n[1]+zz*n[2]],axis=-1)

def cut_polygon(x4,L4,point,normal,tol=1e-13):
    """Cut an affine tetrahedron; use its negative interior side on faces.

    The half-open convention includes a coplanar face from the negative cell
    only, preventing adjacent/subdivided elements counting it twice.
    """
    phi=(x4-point)@normal
    if phi.min()>=-tol or phi.max()<-tol:return None
    xs=[];ls=[]
    def add(x,l):
        if not any(np.linalg.norm(x-y)<tol for y in xs):xs.append(x);ls.append(l)
    for i in range(4):
        if abs(phi[i])<=tol:add(x4[i],L4[i])
    for a,b in EDGES:
        if (phi[a]<-tol and phi[b]>tol) or (phi[b]<-tol and phi[a]>tol):
            t=phi[a]/(phi[a]-phi[b]);add(x4[a]+t*(x4[b]-x4[a]),L4[a]+t*(L4[b]-L4[a]))
    if len(xs)<3:return None
    xs=np.array(xs);ls=np.array(ls);center=xs.mean(axis=0)
    e=np.zeros(3);e[int(np.argmin(np.abs(normal)))]=1
    u=np.cross(normal,e);u/=np.linalg.norm(u);v=np.cross(normal,u)
    angles=np.arctan2((xs-center)@v,(xs-center)@u);order=np.argsort(angles)
    return xs[order],ls[order]

def integrate_polygon(poly,stress4,normal,origin):
    if poly is None:return np.zeros(3),np.zeros(3),0.,0
    x,L=poly;F=np.zeros(3);M=np.zeros(3);area=0.;ntri=0
    for j in range(1,len(x)-1):
        xx=x[[0,j,j+1]];ll=L[[0,j,j+1]]
        a=np.linalg.norm(np.cross(xx[1]-xx[0],xx[2]-xx[0]))/2
        if a<1e-24:continue
        qx=TRI_Q@xx;qL=TRI_Q@ll;t=traction(qL@stress4,normal)
        F+=a*t.mean(axis=0);M+=a*np.cross(qx-origin,t).mean(axis=0);area+=a;ntri+=1
    return F,M,area,ntri

def integrate_tet_levels(x10,stress4,point,normal,origin,max_depth=2):
    """Integrate recovered stress on progressively refined quadratic geometry.

    Quadratic isoparametric geometry is evaluated exactly at new natural nodes.
    Each level replaces it by straight sub-tets; the difference between levels
    measures this geometry approximation. Saved corner tensors are interpolated
    linearly in parent natural coordinates (the saved recovery field).
    """
    levels=[dict(F=np.zeros(3),M=np.zeros(3),area=0.,triangles=0) for _ in range(max_depth+1)]
    def visit(L4,depth):
        L10=child_nodes(L4);x=tetra_shape(L10)@x10
        p=(x-point)@normal
        bern=np.r_[p[:4],[2*p[e+4]-(p[a]+p[b])/2 for e,(a,b) in enumerate(EDGES)]]
        if bern.min()>1e-13 or bern.max()<-1e-13:return
        F,M,a,n=integrate_polygon(cut_polygon(x[:4],L4,point,normal),stress4,normal,origin)
        acc=levels[depth];acc['F']+=F;acc['M']+=M;acc['area']+=a;acc['triangles']+=n
        if depth<max_depth:
            for sub in SUBTETS:visit(L10[sub],depth+1)
    visit(np.eye(4),0)
    return levels

def candidate(x10,point,normal):
    p=(x10-point)@normal
    b=np.concatenate([p[...,:4],np.stack([2*p[...,e+4]-(p[...,a]+p[...,b])/2 for e,(a,b) in enumerate(EDGES)],axis=-1)],axis=-1)
    return (b.min(axis=-1)<=1e-13)&(b.max(axis=-1)>=-1e-13)
