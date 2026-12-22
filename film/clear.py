"""Clearance of each camera path over the actual rendered terrain grid (metres)."""
import sys,importlib,numpy as np
from scipy.spatial import cKDTree
for s in sys.argv[1:]:
    M=importlib.import_module('shotdefs.'+s); v=np.load(M.D+'/t_v.npy').reshape(-1,3); P=np.array([M.SHOT['cam'](t)[0] for t in np.linspace(0,M.SHOT['dur'],25)]); lo,hi=P.min(0)-60,P.max(0)+60; v=v[(v[:,0]>lo[0])&(v[:,0]<hi[0])&(v[:,1]>lo[1])&(v[:,1]<hi[1])]; T=cKDTree(v[:,:2]); c=[]
    for p in P: i=T.query_ball_point(p[:2],25); c.append(round(float(p[2]-(v[i,2].max() if i else np.nan)),1))
    print(s,'min',np.nanmin(c),c)
