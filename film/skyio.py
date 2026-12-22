import numpy as np, json, nm, cv2, os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
def wexr(p,a):
    import OpenEXR; a=np.ascontiguousarray(a.astype('float16')); OpenEXR.File({'compression':OpenEXR.ZIP_COMPRESSION,'type':OpenEXR.scanlineimage},{'RGB':a} if a.shape[2]==3 else {'RGBA':a}).write(p)
def make(D,SUN,alt,turb,E0,mod=None,lum=1.):
    """sky.npy (visible sky), world.exr (lighting), haze.exr (fog colour) + sun colour, all from one model"""
    os.makedirs(D,exist_ok=True); L=nm.trans_lut(turb); s=nm.sun_dir(*SUN); a=nm.sky_eq(L,s,alt,turb,1024,1024,E0)*lum
    if mod: a=mod(a)
    np.save(D+'/sky.npy',a.astype('float32')); w=cv2.resize(a,(1024,512),interpolation=cv2.INTER_AREA); w[256+3:]*=np.linspace(.8,.25,512-259)[:,None,None]
    wexr(D+'/world.exr',w[:,::-1]); h=cv2.GaussianBlur(np.concatenate([w]*3,1),(0,0),4)[:,1024:2048]; h[252:]=h[251]; wexr(D+'/haze.exr',h[:,::-1])
    json.dump(dict(dir=s.tolist(),sun=(nm.sun_col(L,SUN[0],alt,E0)*lum).tolist()),open(D+'/sky.json','w'))
