"""python need.py A B : fetch exactly the rendered chunks that timeline frames A..B use (runs inside GitHub Actions)"""
import sys,os,json,subprocess
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import edit as E
a,b=int(sys.argv[1]),int(sys.argv[2]); C=json.load(open(os.path.join(E.ROOT,'render','final.json'))); R=os.environ['GITHUB_REPOSITORY']; W={}
for f in range(a,b+1):
    s,t,n,tn,p,k=E.segs(f/E.FPS); W.setdefault(s,set()).add(min(int(round(min(t,E.DUR[s]-1/E.FPS)*E.FPS)),E.DUR[s]*E.FPS-1))
    if n: W.setdefault(n,set()).add(int(round(tn*E.FPS)))
def arts(run):
    o=[]
    for pg in range(1,9):
        q=json.loads(subprocess.check_output(['gh','api',f'repos/{R}/actions/runs/{run}/artifacts?per_page=100&page={pg}']))['artifacts']; o+=[x['name'] for x in q if not x['expired']]
        if len(q)<100: break
    return o
J=[]
for s,F in W.items():
    # sources are listed in order; later ones win, so a patch render can replace part of a shot
    best={}
    for run,v in C['src'][s]:
        L=sorted(int(x.split('-')[2]) for x in arts(run) if x.startswith(f'fr-{s}-') and x.endswith(f'-v{v}'))
        for f in F:
            c=[x for x in L if x<=f]
            if c: best.setdefault(f,[]).append((run,f'fr-{s}-{c[-1]:04d}-v{v}'))
    need=[]
    for f in F:
        for q in best.get(f,[]):
            if q not in need: need.append(q)
    J+=[(i,r,n) for i,(r,n) in enumerate(sorted(need,key=lambda q:[z[0] for z in C['src'][s]].index(q[0])))]
def get(q):
    i,r,n=q
    for k in range(4):
        if subprocess.run(['gh','run','download',r,'-R',R,'-n',n,'-D',f'dl/{r}-{n}']).returncode==0: return
    raise SystemExit('missing '+n)
with ThreadPoolExecutor(6) as X: list(X.map(get,J))
order={}
for s in W: order.update({(r,v):i for i,(r,v) in enumerate(C['src'][s])})
for i,r,n in sorted(J,key=lambda q:order.get((q[1],int(q[2].rsplit('v',1)[1])),order.get((q[1],q[2].rsplit('v',1)[1]),0))): subprocess.run(f'mkdir -p in && cp -rlf dl/{r}-{n}/. in/ && rm -rf dl/{r}-{n}',shell=True,check=True)
miss=[(s,f) for s,F in W.items() for f in F if not os.path.exists(f'in/{s}/{f:04d}.exr')]; print('frames ready',sum(map(len,W.values())),'missing',miss[:9]); sys.exit(bool(miss))
