"""python check.py DIR shot... : every frame present and finite; flags jumps, flicker and chunk seams"""
import sys,os,glob,numpy as np,OpenEXR,cv2
from multiprocessing import Pool
import edit as E
def ld(p):
    with OpenEXR.File(p) as F: x=F.channels()['RGB'].pixels.astype('float32')
    bad=int((~np.isfinite(x)).sum()); x=np.nan_to_num(x); return bad,x
def go(a):
    d,s,f=a; p=f'{d}/{s}/{f:04d}.exr'
    if not os.path.exists(p): return f,None
    b,x=ld(p); x=cv2.resize(x,(480,201),interpolation=cv2.INTER_AREA); m=E.mod(s); e=E.EX.get(s,1.) if s not in('dawn','home') else float(m.expo(f/24)); e=float(np.interp(f/24,*e)) if isinstance(e,tuple) else e; y=x*e; y=np.clip(y*(2.51*y+.03)/(y*(2.43*y+.59)+.14),0,1)**(1/2.2); return f,(b,y.astype('f4'),float(x.max()))
if __name__=='__main__':
    d=sys.argv[1]
    with Pool(4) as P:
        for s in sys.argv[2:]:
            n=E.DUR[s]*24; R=dict(P.imap_unordered(go,[(d,s,f) for f in range(n)],8)); miss=[f for f in range(n) if R[f] is None]; bad=[f for f in range(n) if R[f] and R[f][0]]; D=np.full(n,np.nan); G=np.full(n,np.nan); L=np.full(n,np.nan)
            for f in range(1,n):
                if R[f] and R[f-1]: q=R[f][1]-R[f-1][1]; D[f]=np.abs(q).mean(); G[f]=q.mean()
            C=np.full(n,np.nan)       # second difference: flicker/pops show here, smooth motion cancels
            for f in range(1,n-1):
                if R[f] and R[f-1] and R[f+1]: q=R[f][1]-.5*(R[f-1][1]+R[f+1][1]); C[f]=np.abs(cv2.GaussianBlur(q,(0,0),3)).mean()
            fl=[]
            for f in range(n):
                w=C[max(0,f-9):f+10]; md=np.nanmedian(w) if np.isfinite(w).any() else np.nan
                if np.isfinite(C[f]) and C[f]>2.2*md and C[f]>.0009: fl.append((f,round(C[f]/md,1),round(float(C[f]),4)))
            print(f"{s}: {n-len(miss)}/{n} frames, nonfinite {bad[:5]}, motion {np.nanmean(D):.4f}, wobble {np.nanmean(C):.5f} max {np.nanmax(C):.5f}@{int(np.nanargmax(C))}, flagged {fl[:14]}",flush=True)
