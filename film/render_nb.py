"""python render_nb.py shot f0 f1 out [scale]  -- space shots, no Blender needed"""
import sys,os,time,importlib,numpy as np
import orbit as O, shots as S, skyio
sh,f0,f1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; H,W=int(S.H*sc),int(S.W*sc); ss=3 if sc<1.5 else 2; M=importlib.import_module('shotdefs.'+sh); o=O.Orbit(); os.makedirs(f'{out}/{sh}',exist_ok=True)
import OpenEXR
for f in range(f0,f1+1):
    t=time.time(); r=o.frame(M.params(f/S.FPS),H,W,ss,f%64); q=f'{out}/{sh}/{f:04d}.exr'
    OpenEXR.File({'compression':OpenEXR.DWAA_COMPRESSION,'type':OpenEXR.scanlineimage},{'RGB':np.ascontiguousarray(np.clip(r,0,6e4).astype('float16'))}).write(q); print('FRAME',sh,f,'%.1fs'%(time.time()-t),flush=True)
