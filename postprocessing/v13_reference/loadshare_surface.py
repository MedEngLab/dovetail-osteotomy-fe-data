"""Six-node CONTA174 geometry integration, adapted from Subbu's interface_metrics.py."""
import numpy as np

def tri6_shape(rs):
    r,s=np.asarray(rs,float);L=np.array([1-r-s,r,s]);dL=np.array([[-1.,-1.],[1,0],[0,1]])
    N=np.empty(6);D=np.empty((6,2));N[:3]=L*(2*L-1);D[:3]=(4*L-1)[:,None]*dL
    for k,(a,b) in enumerate(((0,1),(1,2),(2,0)),3):
        N[k]=4*L[a]*L[b];D[k]=4*(L[a]*dL[b]+L[b]*dL[a])
    return N,D

def quadrature_tri6():
    bary=[[1/3,1/3,1/3]];weights=[.225/2]
    for a,b,w in ((.470142064105115,.059715871789770,.132394152788506),
                  (.101286507323456,.797426985353087,.125939180544827)):
        bary.extend([[a,a,b],[a,b,a],[b,a,a]]);weights.extend([w/2]*3)
    return np.asarray(bary)[:,1:],np.asarray(weights)
