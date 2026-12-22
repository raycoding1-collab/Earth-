import sys,os,importlib,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
for s in sys.argv[1:]: t=time.time(); M=importlib.import_module('shotdefs.'+s); M.prep() if hasattr(M,'prep') else None; print('PREP',s,'%.0fs'%(time.time()-t),flush=True)
