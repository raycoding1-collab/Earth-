"""render/queue.json -> job matrix of small chunks (20 run at once; fast machines simply take more)."""
import json,os,importlib,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import shots as S
o=[]
for q in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','render','queue.json'))):
    M=importlib.import_module('shotdefs.'+q['shot']); n=int(round(M.SHOT['dur']*S.FPS)); a,b=q.get('frames',[0,n-1]); k=q.get('per',12); e=M.SHOT.get('engine','cy')
    for i in range(a,b+1,k): o.append(dict(shot=q['shot'],a=i,b=min(b,i+k-1),e=e,id=f"{q['shot']}-{i:04d}",v=str(q.get('v',1)),sc=str(q.get('scale',1.0)),spp=str(q.get('spp',0))))
print('matrix='+json.dumps({'include':o}))
