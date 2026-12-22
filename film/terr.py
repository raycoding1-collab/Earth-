"""Terrain prep (system python): camera-adaptive polar grids from real DEMs + fractal detail."""
import numpy as np, os
from scipy import ndimage as nd
import nm
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
class Dem:
    def __init__(s,name,sharp=0.,sig=2.,shift=(0,0)):
        d=np.load(f'{ROOT}/data/{name}_dem.npz'); s.h=d['h'].astype('float32'); s.res=float(d['res']); s.ext=float(d['ext'])
        if sharp: s.h=s.h+sharp*(s.h-nd.gaussian_filter(s.h,sig))
        gy,gx=np.gradient(nd.gaussian_filter(s.h,1.2),s.res); s.sl=np.hypot(gx,gy)
        s.sh=shift
    def uv(s,x,y): return (x+s.ext/2)/s.res-.5,(s.ext/2-y)/s.res-.5
    def z(s,x,y): u,v=s.uv(x,y); return nm.bicubic(s.h[:,:,None],u.astype('float64'),v.astype('float64'))[:,0].reshape(x.shape)
    def slope(s,x,y): u,v=s.uv(x,y); return nm.bicubic(s.sl[:,:,None],u.astype('float64'),v.astype('float64'))[:,0].reshape(x.shape)
    def shadow(s,sun,soft=0):
        """height below which a point sits in terrain shadow for this sun"""
        import cv2; q=3 if s.h.shape[0]>1500 else 1; full=s.h; h0=full.reshape(full.shape[0]//q,q,-1,q).max((1,3)) if q>1 and full.shape[0]%q==0 else cv2.resize(full,None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA); res=s.ext/h0.shape[0]
        k=np.hypot(sun[0],sun[1]); dx,dy=sun[0]/k,sun[1]/k; tan=sun[2]/k; H=h0.copy()
        n=int(min(s.ext/2,(s.h.max()-s.h.min())/max(tan,.02))/res); 
        t=1.
        while t<n:
            H=np.maximum(H,nd.shift(h0,(dy*t,-dx*t),order=1,mode='constant',cval=-1e4,prefilter=False)-t*res*tan); t*=1.0+min(.04,2/t) if t>25 else 1; t+=1 if t<=25 else 0
        return cv2.resize(H,(full.shape[1],full.shape[0]),interpolation=cv2.INTER_LINEAR)
def img_at(name,ext,x,y):
    import cv2; a=cv2.imread(f'{ROOT}/data/{name}',cv2.IMREAD_COLOR)[:,:,::-1].astype('float32')/255; a=np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4).astype('float32'); r=ext/a.shape[0]
    return nm.bicubic(a,((x+ext/2)/r-.5).astype('float64'),((ext/2-y)/r-.5).astype('float64')).reshape(x.shape+(3,))
def polar(c,az0,az1,r0,r1,na,nr,p=1.):
    """grid of x,y with rows=radius(log), cols=azimuth(deg, compass)"""
    a=np.radians(np.linspace(az0,az1,na)); r=r0*(r1/r0)**(np.linspace(0,1,nr)**p); R,A=np.meshgrid(r,a,indexing='ij'); return c[0]+R*np.sin(A),c[1]+R*np.cos(A)
def normals(x,y,z):
    P=np.stack([x,y,z],-1); a=np.gradient(P,axis=0); b=np.gradient(P,axis=1); n=np.cross(a,b); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; n[n[...,2]<0]*=-1; return n
def save(path,x,y,z,col,rough=None):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    np.save(path+'_v.npy',np.stack([x,y,z],-1).astype('float32')); a=np.ones(x.shape+(4,),'float32'); a[...,:3]=np.clip(col,0,1.5)
    if rough is not None: a[...,3]=rough
    np.save(path+'_c.npy',a)
