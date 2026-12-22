"""blender -b -P render.py -- shot "f f f" scale spp outdir"""
import sys, os, time, importlib
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
a=sys.argv[sys.argv.index('--')+1:]; shot=a[0]; fr=[int(q) for q in a[1].split()]; scale=float(a[2]); spp=int(a[3]); out=a[4]
import bpy, blib
t=time.time(); M=importlib.import_module('shotdefs.'+shot); blib.init(scale,spp or M.SHOT.get('spp',64),M.SHOT.get('noise',.02),M.SHOT.get('bounces',(4,2,2,2,8)))
M.build(blib,fr); blib.camera(M.SHOT,fr); print('BUILD %.1fs'%(time.time()-t),flush=True)
s=bpy.context.scene; os.makedirs(f'{out}/{shot}',exist_ok=True)
for f in fr:
    p=os.path.abspath(f'{out}/{shot}/{f:04d}.raw.exr')
    if os.path.exists(p.replace('.raw','')) : continue
    t=time.time(); s.frame_set(f); M.frame(blib,f) if hasattr(M,'frame') else None; s.render.filepath=p[:-4]+'_tmp.exr'; bpy.ops.render.render(write_still=True); os.rename(p[:-4]+'_tmp.exr',p); print('FRAME %s %d %.1fs'%(shot,f,time.time()-t),flush=True)
