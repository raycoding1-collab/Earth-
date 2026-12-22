import sys,os,importlib,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
fr=[int(q) for q in os.environ.get('FRAMES','').split()]
for s in sys.argv[1:]: t=time.time(); M=importlib.import_module('shotdefs.'+s); M.prep() if hasattr(M,'prep') else None; [M.prepframe(f) for f in fr] if hasattr(M,'prepframe') else None; print('PREP',s,'%.0fs'%(time.time()-t),flush=True)
