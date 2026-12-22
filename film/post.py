"""python post.py shot outdir [--keep] [--prev]: raw EXR -> sky + volumetrics -> linear half EXR. Watches for frames when --watch."""
import sys, os, json, time, glob, importlib, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import shots as S, nm, vol, skyio
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
def rexr(p):
    import OpenEXR
    with OpenEXR.File(p,separate_channels=True) as f: c={k:v.pixels for q in f.parts for k,v in q.channels.items()}
    g=lambda *e: next(v for k,v in c.items() if any(k.endswith(q) for q in e)); 
    return np.stack([g('Combined.R'),g('Combined.G'),g('Combined.B')],-1).astype('float32'),g('Combined.A').astype('float32'),g('Depth.Z','Depth.V').astype('float32')
def tone(x,ex=1.):
    x=np.maximum(x*ex,0); return np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0,1)**(1/2.2)
CQ=4.   # finer cloud sampling: less than a tenth of the frame-to-frame noise
class Ctx:
    def __init__(s,shot):
        s.M=importlib.import_module('shotdefs.'+shot); s.D=f'{ROOT}/cache/{shot}'; s.J=json.load(open(s.D+'/sky.json')) if os.path.exists(s.D+'/sky.json') else None; s.sky=np.load(s.D+'/sky.npy') if s.J else None; p=ROOT+'/cache/ctex.npy'
        if not os.path.exists(p): os.makedirs(ROOT+'/cache',exist_ok=True); np.save(p,nm.cloud_tex(128))
        s.t=np.load(p); s.sh=np.load(s.D+'/sh.npy') if os.path.exists(s.D+'/sh.npy') else np.zeros((2,2),'float32'); f=s.D+'/clouds.npy'; s.cl=np.load(f) if os.path.exists(f) else None
    def frame(s,raw,f):
        rgb,a,Z=rexr(raw); return s.comp(rgb,a,Z,f)
    def comp(s,rgb,a,Z,f):
        M=s.M; t=f/S.FPS; p,R,lens=M.SHOT['cam'](t)[:3]; H,W=Z.shape; tx=S.SENS/2/lens; ty=tx*H/W; Z=np.where(a<.5,1e9,Z).astype('float32'); R=R.astype('float64'); p=np.asarray(p,'float64')
        if s.sky is not None:
            bg=vol.sky_view(s.sky,R,tx,ty,H,W,0.); sd=np.array(s.J['dir'])
            if hasattr(M,'skyfx'): bg=M.skyfx(s,bg,R,tx,ty,H,W,t)
            rgb=rgb+bg*(1-np.clip(a,0,1))[...,None]
        for V in (getattr(M,'VOL',None) and ([M.VOL] if isinstance(M.VOL,dict) else M.VOL)) or []:
            h,w=(H+1)//2,(W+1)//2; Zl=Z[:h*2:2,:w*2:2]; Zl=np.ascontiguousarray(Zl); sd=np.array(s.J['dir']); sc=np.array(s.J['sun'])*V.get('sung',1.); zen=s.sky[20:200].mean((0,1)).astype('float64'); hor=s.sky[490:508].mean((0,1)).astype('float64')
            am=(zen*.9+hor*.12)*V.get('amb',1.); ab=hor*V.get('abot',.35); P=np.array([V['z0'],V['z1'],V['L'],V['cov'],*V.get('wind',(0,0,0))[:2],V.get('rough',600.),0.,*V.get('hole',())])
            lo=vol.march(V['kind'],s.t,p,R,tx,ty,Zl,sd,sc,am,ab,s.sh,np.array([V.get('ext',0.) if s.sh.shape[0]>2 else 0.,V.get('res',1.)]),P,V['sig'],int(V.get('steps',90)*V.get('cq',CQ)),V.get('Ld',900.),V.get('far',3e4),V.get('haze',0.),s.sky,t,(f%16)*1.,V.get('g',.72))
            v=cv2.GaussianBlur(vol.upsample(lo,Zl,Z),(0,0),.8*W/1920+.05); rgb=rgb*v[...,3:]+v[...,:3]
        if hasattr(M,'postfx'): rgb=M.postfx(s,rgb,a,Z,p,R,tx,ty,t)
        return rgb
if __name__=='__main__':
    shot,out=sys.argv[1:3]; prev='--prev' in sys.argv; watch='--watch' in sys.argv; c=Ctx(shot); import cv2
    while True:
        L=sorted(glob.glob(f'{out}/{shot}/*.raw.exr')); 
        for p in L:
            t=time.time(); f=int(os.path.basename(p)[:4]); o=c.frame(p,f)
            if prev: cv2.imwrite(p.replace('.raw.exr','.jpg'),(tone(o*np.array(c.M.SHOT.get('gain',(1,1,1)),'f4'),c.M.SHOT.get('ex',1.))[:,:,::-1]*255).astype('uint8'),[1,88])
            else:
                import OpenEXR; q=p.replace('.raw',''); OpenEXR.File({'compression':OpenEXR.DWAA_COMPRESSION,'type':OpenEXR.scanlineimage},{'RGB':np.ascontiguousarray(np.clip(o,0,6e4).astype('float16'))}).write(q+'.tmp'); os.rename(q+'.tmp',q); 
            if '--keep' not in sys.argv: os.remove(p)
            print('POST',shot,f,'%.1fs'%(time.time()-t),flush=True)
        if not watch or os.path.exists(f'{out}/{shot}/DONE') and not glob.glob(f'{out}/{shot}/*.raw.exr'): break
        time.sleep(.5)
