"""The edit: timeline, transitions, optics, grade, titles. Linear half-float frames in, graded 16-bit frames out.
python edit.py frames DIR A B OUT.mkv [scale]   -> lossless-ish 10-bit chunk of timeline frames A..B
python edit.py sheet DIR out.jpg cols width t t t ...  -> contact sheet at timeline seconds"""
import sys, os, json, math, glob, importlib, functools, subprocess, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import shots as S, nm
from numba import njit, prange
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); FPS=24
# shot, transition into the next one, its length in seconds
CUT=[('dawn','cloud',1.7),('everest','mist',1.6),('zhangjiajie','petals',1.6),('fuji','mist',1.5),('moraine','dive',1.7),('borabora','plunge',1.3),('reef','glare',1.6),('canyon','dust',1.6),('dunes','light',1.7),('uyuni','lookup',2.0),('lofoten','stars',2.0),('home',None,0.)]
DUR=dict(dawn=21,everest=15,zhangjiajie=15,fuji=15,moraine=14,borabora=14,reef=14,canyon=15,dunes=15,uyuni=17,lofoten=16,home=25)
T0={}; _t=0.
for _s,_k,_d in CUT: T0[_s]=_t; _t+=DUR[_s]-_d
TAIL=3.5; TOTAL=_t+TAIL; NF=int(round(TOTAL*FPS))
# exposure curves in shot seconds (space shots carry their own)
EX=dict(everest=([0,2,6],[1.5,1.4,1.05]),zhangjiajie=.73,fuji=.60,moraine=.54,borabora=.56,reef=.86,canyon=([0,2.4,5.4,15],[1.0,.92,.53,.50]),dunes=.44,uyuni=1.,lofoten=1.5)
GAIN=dict(zhangjiajie=(1.02,1.,.97),reef=(1.06,1.,.97),canyon=(.93,1.,1.13),dunes=(1.03,.99,.97))
CAP=dict(everest=('Mount Everest','Himalaya','27.99° N   86.93° E'),zhangjiajie=('Zhangjiajie','China','29.32° N   110.43° E'),fuji=('Mount Fuji','Japan','35.36° N   138.73° E'),moraine=('Moraine Lake','Canada','51.32° N   116.19° W'),borabora=('Bora Bora','French Polynesia','16.50° S   151.74° W'),canyon=('Grand Canyon','Arizona','36.11° N   112.11° W'),dunes=('The Sahara','Morocco','31.15° N   3.97° W'),uyuni=('Salar de Uyuni','Bolivia','20.13° S   67.49° W'),lofoten=('Lofoten','Norway','68.21° N   13.60° E'))
CAPT={k:(2.0,6.6) for k in CAP}; CAPT.update(fuji=(2.2,6.8),canyon=(3.2,7.8),uyuni=(2.4,7.2),lofoten=(3.,7.8),borabora=(2.4,7.))
ss=S.ss
def sst(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
class Src:
    """linear frames by shot and time, at working size; optional nearest-frame fallback for rough cuts"""
    def __init__(s,d,W,H,loose=False): s.d,s.W,s.H,s.loose=d,W,H,loose; s.c={}
    def get(s,shot,f):
        n=int(DUR[shot]*FPS); f=min(max(int(f),0),n-1); p=f'{s.d}/{shot}/{f:04d}.exr'
        if not os.path.exists(p):
            if not s.loose: raise FileNotFoundError(p)
            L=sorted(glob.glob(f'{s.d}/{shot}/[0-9][0-9][0-9][0-9].exr'));
            if not L: return np.full((s.H,s.W,3),.18,'f4')
            p=min(L,key=lambda q:abs(int(os.path.basename(q)[:4])-f))
        if p in s.c: return s.c[p]
        import OpenEXR
        with OpenEXR.File(p) as F: x=F.channels()['RGB'].pixels.astype('float32')
        if x.shape[:2]!=(s.H,s.W): x=cv2.resize(x,(s.W,s.H),interpolation=cv2.INTER_AREA if x.shape[1]>s.W else cv2.INTER_CUBIC)
        x=np.nan_to_num(np.maximum(x,0),posinf=3e4); s.c[p]=x
        if len(s.c)>6: s.c.pop(next(iter(s.c)))
        return x
@functools.lru_cache(None)
def mod(shot): return importlib.import_module('shotdefs.'+shot)
def cam(shot,t):
    if shot in('dawn','home'): q=mod(shot).params(t); return np.asarray(q['R']),q['lens'],np.asarray(q['sun'])
    M=mod(shot); q=M.SHOT['cam'](t); s=getattr(M,'SUN',None); return q[1],q[2],(np.asarray(M.LA) if shot=='reef' else nm.sun_dir(*s) if s else None)
def sunpos(shot,t):
    """sun position in frame units (x in -1..1, y in -1..1), or None"""
    R,lens,d=cam(shot,t)
    if d is None: return None
    if shot=='reef': d=np.asarray(mod('reef').L)
    v=np.asarray(R).T@d
    if v[2]>=-.05: return None
    tx=18/lens; return v[0]/-v[2]/tx, v[1]/-v[2]/(tx*S.H/S.W)
def graded(src,shot,t):
    """one shot at one time: exposure, white balance and sun optics, still linear"""
    n=DUR[shot]*FPS; f=int(round(t*FPS)); x=src.get(shot,f); M=mod(shot); e=EX.get(shot,1.) if shot not in('dawn','home') else float(M.expo(t))
    if isinstance(e,tuple): e=float(np.interp(t,*e))
    x=x*(np.array(GAIN.get(shot,(1,1,1)),'f4')*e); return optics(x,shot,t)
def blur(x,s):
    """large gaussian through a pyramid"""
    k=1
    while s/k>6: k*=2
    H,W=x.shape[:2]; y=cv2.resize(x,(max(W//k,4),max(H//k,4)),interpolation=cv2.INTER_AREA) if k>1 else x; y=cv2.GaussianBlur(y,(0,0),max(s/k,.3),borderType=cv2.BORDER_REPLICATE); return cv2.resize(y,(W,H),interpolation=cv2.INTER_CUBIC) if k>1 else y
SUNV=1.   # flare strength of the unobstructed sun from orbit
FL=dict(dawn=1.,everest=.4,canyon=.5,dunes=.8,reef=.5,home=1.,zhangjiajie=.0)
def optics(x,shot,t):
    H,W=x.shape[:2]; k=W/1920.; hi=np.minimum(x,60.); hi=hi*sst(.55,2.2,hi.max(2))[...,None]
    amt=dict(uyuni=1.15,lofoten=1.1,dunes=.9).get(shot,1.); B=.050*blur(hi,7*k)+.030*blur(hi,28*k)+.017*blur(hi,95*k); o=x*.985+B*amt
    p=sunpos(shot,t) if shot in FL and FL[shot]>0 else None
    sp=shot in('dawn','home')
    if p is not None and abs(p[0])<1.35 and abs(p[1])<(2.5 if sp else 1.6):
        px,py=(p[0]+1)/2*W,(1-p[1])/2*H; r=int(26*k)+2; x0,y0=int(np.clip(px,0,W-1)),int(np.clip(py,0,H-1)); win=x[max(0,y0-r):y0+r,max(0,x0-r):x0+r].max(2); vis=float(np.clip(np.mean(np.minimum(win,8.))/3.2-.12,0,1)); off=max(abs(p[0]),abs(p[1]))
        if sp:   # high above the limb nothing hides the sun: the lens keeps flaring after it leaves the frame, and lets go slowly
            c=float(ss((p[1]-.55)/.25)); vis=(vis*(1-c)+SUNV*c)*float(1-ss((off-.80)/1.30))
        else: vis*=float(1-sst(.92,1.25,off))
        if vis>.004:
            col=np.array([1.,.78,.52],'f4') if shot!='reef' else np.array([.75,1.,.95],'f4'); yy,xx=np.mgrid[0:H,0:W].astype('f4'); dx,dy=(xx-px)/W,(yy-py)/W; r2=dx*dx+dy*dy; a=np.arctan2(dy,dx); rr=np.sqrt(r2); g=.10*np.exp(-r2/.0016)+.055*np.exp(-rr/.060)+.024*np.exp(-rr/.21); st=np.exp(-np.abs(dy)*430)*np.exp(-np.abs(dx)*5.2)*.10
            star=(np.abs(np.cos(a*4+.35))**60+.6*np.abs(np.cos(a*7+1.))**90)*np.exp(-rr*21)*.12; o=o+(FL[shot]*vis)*((g+star)[...,None]*col+st[...,None]*np.array([1.,.70,.42],'f4')*(1. if shot!='reef' else .0))
            for s_,rad,c in ((-.42,.030,(.35,.55,1.)),(-.75,.052,(.9,.5,.25)),(-1.25,.085,(.25,.8,.55)),(.38,.018,(1.,.6,.3))):
                cx,cy=W/2+(px-W/2)*s_,H/2+(py-H/2)*s_; d=np.sqrt((xx-cx)**2+(yy-cy)**2)/W; o=o+(FL[shot]*vis*.0034)*((1-sst(rad*.86,rad,d))*(.45+.55*(d/rad)**2))[...,None]*np.array(c,'f4')
    return o
# ---------------------------------------------------------------- transitions
@njit(parallel=True,fastmath=True)
def nfield(H,W,zoom,ox,oy,t,o,g):
    r=np.empty((H,W),'float32')
    for j in prange(H):
        for i in range(W): x=(i/W-.5)*zoom+ox; y=(j/W-.21)*zoom+oy; q=nm.fbm(x*.8+3,y*.8,t*.6,3); r[j,i]=nm.fbm(x+q*.55,y+q*.4,t,o,g)
    return r
def field(H,W,*a):
    h,w=H//2,W//2; return cv2.resize(nfield(h,w,*a),(W,H),interpolation=cv2.INTER_CUBIC)
def warp(x,dx,dy):
    H,W=x.shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype('f4'); return cv2.remap(x,xx+dx.astype('f4'),yy+dy.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
def zoomblur(x,s,n=10,cx=.5,cy=.5):
    """radial speed blur; s = fractional zoom over the shutter"""
    if abs(s)<.002: return x
    H,W=x.shape[:2]; o=np.zeros_like(x)
    for i in range(n): z=1+s*(i+.5)/n; M=np.array([[z,0,cx*W*(1-z)],[0,z,cy*H*(1-z)]],'f4'); o+=cv2.warpAffine(np.minimum(x,40.),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return o/n
@njit(parallel=True,fastmath=True)
def _fly(H,W,ph,sx,sy,t,sd):
    """one bank of vapour rushing past: billowy (abs-noise) density seen at a zoom that grows as it approaches"""
    r=np.empty((H,W),'float32'); z=5.2*math.pow(.11,ph)
    for j in prange(H):
        for i in range(W):
            x=(i/W-.5)*z+sx; y=(j/W-.21)*z*1.25+sy; b=nm.fbm(x*.55,y*.55,t*.12+sd,3); c=0.; a=.5; f=1.
            for o in range(6): c+=a*(1-2.2*abs(nm.pn(x*f*1.15+sd,y*f*1.15,t*.25+sd*3+o*7.3))); a*=.52; f*=2.07
            r[j,i]=b*1.5+(c-.55)*1.15
    return r
def tcloud(A,B,p,t,tint=None,peak=1.,dirn=(0,-.3),warm=.0):
    """fly through banks of cloud: they close over A, stream past the lens, and open onto B"""
    H,W=A.shape[:2]; h,w=H//2,W//2; e=1-abs(2*p-1); T=np.zeros((h,w),'f4'); C=np.zeros((h,w),'f4'); Ls=[]
    for l in range(4):
        q=p*1.55+l/4.; ph=q%1.; n=_fly(h,w,ph,3.1*l+dirn[0]*p,1.7*l+dirn[1]*p,t,11.+5*l+7*int(q)); n=cv2.GaussianBlur(n,(0,0),.6+5.*ph**3*w/960.*2); Ls.append((n,math.sin(math.pi*min(ph*1.02,1.))**.8))
    dens=lambda n,a,E:np.clip((n+1.20*E-.46)*2.2,0,1)*a*min(1.,E*1.6)
    # solve for the density that gives an even build-up of cover, so the bank closes and opens smoothly
    want=float(ss(min(1,e/.80))); lo,hi=0.,1.25; k=max(1,h//100)
    for _ in range(14):
        E=(lo+hi)/2; cov=float((1-np.exp(-1.5*sum(dens(n[::k,::k],a,E)*1.5 for n,a in Ls))).mean()); lo,hi=(E,hi) if cov<want else (lo,E)
    for n,a in Ls: d=dens(n,a,E); T+=d*1.5; C+=d*np.clip(.58+.80*n,0.25,1.3)
    T,C=[cv2.resize(q,(W,H),interpolation=cv2.INTER_CUBIC) for q in (T,C)]; o=1-np.exp(-np.maximum(T,0)*1.5); core=float(ss(np.clip((e-.76)/.22,0,1))); o=(o*(1-core)+np.maximum(o,1.)*core)*peak; sh=C/np.maximum(T/1.5,1e-3); sh=np.clip(sh,.3,1.25)
    ca,cb=[np.percentile(q.reshape(-1,3)[::97],93,axis=0) for q in (A,B)]; m=max(ca.mean(),cb.mean()); f=lambda c:c/max(c.mean(),1e-4)*np.clip(c.mean(),.42*m,.95); c=f(ca)*(1-p)+f(cb)*p; l=c.mean(); c=(c*.62+l*.38)*(np.array([1.06,1.,.93])**warm)*(1. if tint is None else np.array(tint)); c=c*(1+.55*want); c=c*min(1.,.60/max(float(c.mean()),1e-3)); w_=sst(.40,.60,p+(sh-.8)*.12)[...,None]
    return (A*(1-w_)+B*w_)*(1-o[...,None])+(c.astype('f4')*(.42+.74*sh)[...,None])*o[...,None]
def tluma(A,B,p,t,soft=.55,keep=.35):
    """light-led dissolve: the brightest parts of B arrive first, the lights of A leave last"""
    H,W=A.shape[:2]; k=W/1920.; la=blur(np.minimum(A,4.),60*k).mean(2); lb=blur(np.minimum(B,4.),60*k).mean(2); ra=la/(la+np.percentile(la,70)+1e-4); rb=lb/(lb+np.percentile(lb,70)+1e-4); n=field(H,W,3.,0,0,t*.5,4,.5); w=sst(0,1,np.clip((ss(p)*(1+2*soft)-soft)+soft*(1.3*(rb-.5)-keep*2*(ra-.5)*(1-p)+.5*n),0,1))[...,None]; w=w*float(ss(min(1,p*5)))+(1-w)*0; w=1-(1-w)*float(ss(min(1,(1-p)*5))); return A*(1-w)+B*w
def scale(x,z,cx,cy):
    H,W=x.shape[:2]; return cv2.warpAffine(x,np.array([[z,0,cx*W*(1-z)],[0,z,cy*H*(1-z)]],'f4'),(W,H),flags=cv2.INTER_CUBIC if z>1 else cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT)
def tdive(A,B,p,t):
    """one continuous push: down into the glacial lake, out over the lagoon. The turquoise is the match."""
    H,W=A.shape[:2]; k=W/1920.; c=(.56,.93); f=lambda q:3.3*min(max(q/.92,0),1.)**1.9; za=math.exp(f(p)); va=(f(p+.02)-f(p-.02))/.04/(1.7*FPS)*.55; g=lambda q:-.80*(1-min(max(q,0),1.))**2.2; zb=math.exp(g(p)); vb=(g(p+.02)-g(p-.02))/.04/(1.7*FPS)*.55
    a=zoomblur(np.maximum(scale(A,za,*c),0),va,20,*c); b=zoomblur(np.maximum(scale(B,zb,.5,.72),0),vb,8,.5,.72); n=field(H,W,7.,0,-p*2,t*.9,3,.4); n2=field(H,W,7.,9,-p*2,t*.9+5,3,.4); r=20*k*float(math.exp(-((p-.58)/.20)**2)); a=warp(a,n*r,n2*r*.6); b=warp(b,n*r,n2*r*.6); w=sst(-.36,.36,(p-.61)*2.6+n*.32)[...,None]; o=a*(1-w)+b*w
    e=float(math.exp(-((p-.61)/.15)**2)); tq=np.array([.035,.40,.44],'f4'); l=o.mean(2,keepdims=True); return o*(1-.50*e)+tq*(.75+.8*np.clip(l,0,1.2))*(1+.35*n[...,None])*.50*e
def tlookup(A,B,p,t):
    """raise your eyes to the stars over Bolivia, lower them over Norway"""
    ea=lambda q:.66*ss(min(max(q/.70,0),1.)); eb=lambda q:.66*(1-ss(min(max((q-.30)/.70,0),1.))); h=.02; a=zoomblur(np.maximum(scale(A,math.exp(ea(p)),.46,-.02),0),(ea(p+h)-ea(p-h))/(2*h)/(2.*FPS)*.5,10,.46,-.02); b=zoomblur(np.maximum(scale(B,math.exp(eb(p)),.60,-.02),0),(eb(p+h)-eb(p-h))/(2*h)/(2.*FPS)*.5,10,.60,-.02); w=float(sst(.30,.70,p)); return a*(1-w)+b*w
def tplunge(A,B,p,t):
    """break the surface: speed, a waterline sweeping up the glass, foam and bubbles"""
    H,W=A.shape[:2]; k=W/1920.; a=zoomblur(A,.28*ss(p*1.9)**2,36,.5,.55); b=zoomblur(B,.10*(1-ss((p-.35)/.6)),18); xx=np.arange(W)/W; q=sst(.18,.74,p)
    line=(1.16-1.36*q)+.030*np.sin(xx*7+t*9)+.017*np.sin(xx*17-t*13+1)+.008*np.sin(xx*39+t*19); yy=(np.arange(H)/H)[:,None]; d=yy-line[None]; w=sst(-.006,.010,d); rim=np.exp(-(d/.030)**2)*float(ss(min(1,p*5))*ss(min(1,(1-p)*4)))
    b=warp(b,0*d,(np.exp(-np.maximum(d,0)/.10)*np.sin(d*60+xx[None]*9)*14*k)); n=field(H,W,9.,0,p*5,t*2,6,.62); foam=np.clip(n*2.6+.34+1.0*np.exp(-np.maximum(d,0)/.07)-np.maximum(d,0)*3.0,0,1)*w*float((1-ss((p-.55)/.42))); c=np.array([.62,.86,.92],'f4'); o=a*(1-w[...,None])+b*w[...,None]; o=o*(1-.88*foam[...,None])+c*(.55+.9*np.clip(n+.4,0,1))[...,None]*foam[...,None]*.88; return o+rim[...,None]*c*(.45+.6*np.clip(n+.3,0,1))[...,None]
def tglare(A,B,p,t,pos):
    """the sun floods the lens underwater and lets go over the desert"""
    H,W=A.shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype('f4'); x=(pos[0]+1)/2*W; y=(1-pos[1])/2*H; r=np.sqrt((xx-x)**2+(yy-y)**2)/W; e=float(ss(np.clip(p/.46,0,1))*(1-ss(np.clip((p-.46)/.54,0,1)))); g=e*(2.6*np.exp(-r/(.05+.34*e))+.42*e*e); c=np.array([1.,.96,.86],'f4')*(1-p)+np.array([1.,.80,.55],'f4')*p; w=float(sst(.36,.60,p)); a=np.arctan2(yy-y,xx-x); rays=(1+.55*nm.fbm_a(np.cos(a)*5.,np.sin(a)*5.,np.full(a.shape,t*.8),4)*np.clip(r*5,0,1)).astype('f4'); return zoomblur(A,.10*ss(p*1.6),8,x/W,y/H)*(1-w)*(1+.25*e)+B*w*(1+.45*e)+(g*rays)[...,None]*c
_pet=None
def petal_sprites(seed=3):
    r=np.random.RandomState(seed); O=[]
    for i in range(10):
        n=256; yy,xx=np.mgrid[-1:1:n*1j,-1:1:n*1j]; q=r.uniform(.45,.95); u=xx/q; notch=.16*np.exp(-(xx/.10)**2); w=np.sqrt(np.clip(1-((yy+.12)/ (.82-notch*(yy>0)))**2,0,1))*(.62+.30*yy); m=np.clip((w-np.abs(u*.78))*26,0,1); v=.80+.22*yy+.10*np.sin(xx*24+yy*3)*np.clip(.6-yy,0,1)+.16*xx*r.choice([-1,1]); c=np.stack([.98*v,(.70+.16*yy)*v,(.77+.10*yy)*v],-1); O.append((c.astype('f4'),m.astype('f4')))
    return O
def petals(o,p,t,amount=1.,seed=9):
    """a gust of blossom crossing close to the lens, each petal with its own depth, blur and spin"""
    global _pet
    if _pet is None: _pet=petal_sprites()
    H,W=o.shape[:2]; k=W/1920.; r=np.random.RandomState(seed); N=int(150*amount); lum=float(np.percentile(o[::9,::9].mean(2),80)); D=np.sort(r.rand(N)**1.6)[::1]; L=[]
    for i,z in enumerate(D):
        sz=(26+210*z**2.2)*k; sp=(1.15+1.5*z)*W; x0=-.25*W-r.rand()*1.45*W; y0=r.uniform(-.15,1.15)*H; ph,wv=r.rand()*6.28,r.uniform(.03,.10); x=x0+sp*p*1.55; y=y0+H*(.10*p+wv*np.sin(p*7+ph)); a=ph*57+p*r.uniform(-420,420); fl=np.cos(p*r.uniform(5,11)+ph); s=r.randint(10); j=r.uniform(.8,1.15)
        if x<-sz*2 or x>W+sz*2: continue
        c,m=_pet[s]; M=cv2.getRotationMatrix2D((128,128),a,sz/128.); M=np.vstack([M,[0,0,1]]); F=np.array([[1,0,0],[0,max(abs(fl),.16),0],[0,0,1]]); ce=np.array([[1,0,128],[0,1,128],[0,0,1.]]); ci=np.array([[1,0,-128],[0,1,-128],[0,0,1.]]); n=int(sz*2.6)+6; T=np.array([[1,0,n/2-128],[0,1,n/2-128],[0,0,1.]])@M@ce@F@ci; cc=cv2.warpAffine(c,T[:2].astype('f4'),(n,n),flags=cv2.INTER_AREA); mm=cv2.warpAffine(m,T[:2].astype('f4'),(n,n),flags=cv2.INTER_AREA); cc=cc*mm[...,None]; bl=.6*k+sz*.07*abs(z-.45)*2; mb=max(1,int(sp*1.55/ (1.6*FPS)*.42)); K=np.zeros((1,mb*2+1),'f4'); K[0,mb//2:mb//2+mb]=1./mb; pad=mb+int(bl*3)+2; cc=cv2.copyMakeBorder(cc,pad//4+2,pad//4+2,pad,pad,cv2.BORDER_CONSTANT); mm=cv2.copyMakeBorder(mm,pad//4+2,pad//4+2,pad,pad,cv2.BORDER_CONSTANT); cc=cv2.GaussianBlur(cv2.filter2D(cc,-1,K),(0,0),max(bl,.3)); mm=cv2.GaussianBlur(cv2.filter2D(mm,-1,K),(0,0),max(bl,.3))
        h,w=mm.shape; X,Y=int(x-w/2),int(y-h/2); xa,ya,xb,yb=max(X,0),max(Y,0),min(X+w,W),min(Y+h,H)
        if xb<=xa or yb<=ya: continue
        q=mm[ya-Y:yb-Y,xa-X:xb-X,None]; o[ya:yb,xa:xb]=o[ya:yb,xa:xb]*(1-q*.97)+cc[ya-Y:yb-Y,xa-X:xb-X]*(lum*1.05*j)*.97
    return o
def tpetals(A,B,p,t):
    H,W=A.shape[:2]; xx=(np.arange(W)/W)[None]; n=field(H,W,3.,-p*4,0,t,5,.55); w=sst(-.16,.16,(-.30+1.60*sst(.10,.90,p))-xx+n*.42)[...,None]; o=A*(1-w)+B*w; e=np.exp(-((-.30+1.60*sst(.10,.90,p)-xx+n*.42)/.17)**2)[...,None]; c=np.percentile(B.reshape(-1,3)[::97],80,axis=0)*np.array([1.08,.97,.99]); o=o*(1-.42*e)+.42*e*c.astype('f4'); return petals(o.astype('f4').copy(),p,t)
def trans(kind,A,B,p,t,ctx):
    if kind in('cloud','mist'): return tcloud(A,B,p,t,**ctx)
    if kind=='dust': return tcloud(A,B,p,t,tint=(1.14,.97,.80),peak=.96,dirn=(-1.2,-.1))
    if kind=='petals': return tpetals(A,B,p,t)
    if kind=='lookup': return tlookup(A,B,p,t)
    if kind=='dive': return tdive(A,B,p,t)
    if kind=='plunge': return tplunge(A,B,p,t)
    if kind=='glare': return tglare(A,B,p,t,ctx['pos'])
    if kind=='light': return tluma(A,B,p,t,.45,.6)
    if kind=='stars': return tluma(A,B,p,t,.55,.5)
# ---------------------------------------------------------------- look
LOOK=dict(dawn=(1.,1.),everest=(1.02,1.02),zhangjiajie=(1.05,1.08),fuji=(1.04,1.04),moraine=(1.04,1.02),borabora=(1.03,1.03),reef=(1.05,1.08),canyon=(1.04,1.03),dunes=(1.02,1.03),uyuni=(1.03,1.08),lofoten=(1.03,1.08),home=(1.,1.02))
def grade(x,con,sat):
    """filmic curve, gentle split tone, saturation; returns display-referred 0..1"""
    x=np.maximum(x,0); m=np.array([[.90,.08,.02],[.03,.93,.04],[.015,.065,.92]],'f4'); x=x@m.T; y=np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0,1); inv=np.linalg.inv(m).astype('f4'); y=y*.35+np.clip(y@inv.T,0,1)*.65; y=y**(1/2.2); l=(y@np.array([.2126,.7152,.0722],'f4'))[...,None]; y=l+(y-l)*sat; y=.5+(y-.5)*con if con==1 else y+(con-1)*1.6*(y-.42)*(4*y*(1-y)); w=(1-l)**2*.012; y=y+w*np.array([-.5,.15,1.],'f4')+(l**2*.010)*np.array([1.,.35,-.8],'f4'); return np.clip(y,0,1)
@functools.lru_cache(4)
def vign(H,W): yy,xx=np.mgrid[0:H,0:W]; r=np.hypot((xx/W-.5)*1.0,(yy/H-.5)*.62); return (1-.20*sst(.30,.68,r)).astype('f4')[...,None]
def grain(y,f):
    """film grain: luminance-weighted, slightly soft, new every frame; doubles as dither against banding"""
    H,W=y.shape[:2]; r=np.random.RandomState(f*7919%2**31); g=r.standard_normal((H,W)).astype('f4'); k=W/1920.; g=cv2.GaussianBlur(g,(0,0),.62*k) if k>.8 else g; g/=g.std()+1e-6; l=y.mean(2); a=.0105*(.45+1.1*np.sqrt(np.clip(l,0,1))*(1-np.clip(l,0,1))**.7+.0); c=r.standard_normal((H,W,3)).astype('f4')*.0016; return np.clip(y+(g*a)[...,None]+c,0,1)
# ---------------------------------------------------------------- titles
from PIL import Image, ImageDraw, ImageFont
def font(n,s): return ImageFont.truetype(f'{ROOT}/data/fonts/{n}.ttf',s)
CG,CI,JO,CZ='cormorant-garamond-latin-300-normal','cormorant-garamond-latin-300-italic','jost-latin-400-normal','cinzel-latin-400-normal'
def line(txt,fn,size,track,W,H,x,y,anchor='m'):
    """tracked text rendered 3x oversampled -> alpha HxW; x,y are baseline position in px (float, sub-pixel)"""
    q=3; f=font(fn,int(round(size*q))); adv=[f.getlength(c) for c in txt]; tr=track*size*q; w=sum(adv)+tr*(len(txt)-1); pad=int(size*q); im=Image.new('L',(int(w)+pad*2,int(size*q*2)),0); d=ImageDraw.Draw(im); cx=pad*1.; base=size*q*1.35
    for c,a in zip(txt,adv): d.text((cx,base),c,font=f,fill=255,anchor='ls'); cx+=a+tr
    a=np.asarray(im).astype('f4')/255; ox=x-(w/q/2 if anchor=='m' else 0 if anchor=='l' else w/q)-pad/q; oy=y-base/q; M=np.array([[1/q,0,ox],[0,1/q,oy]],'f4'); a=cv2.GaussianBlur(a,(0,0),q*.42); return cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)
def fade(t,a,b,fi=1.1,fo=1.0): return float(ss((t-a)/fi)*(1-ss((t-(b-fo))/fo)))
def over(y,a,al,col=(1.,.985,.96),shadow=.30):
    if al<=.002: return y
    k=y.shape[1]/1920.
    if shadow: s=cv2.GaussianBlur(a,(0,0),9*k)*shadow*al*al; y=y*(1-np.clip(s*1.5,0,.55))[...,None]
    m=(a*al)[...,None]; return y*(1-m)+np.array(col,'f4')*m
HT=T0['home']
@functools.lru_cache(4)
def capshade(H,W): yy,xx=np.mgrid[0:H,0:W]; return np.exp(-(np.maximum(0,xx/W-.12)/.20)**2-(np.maximum(0,np.abs(yy/H-.85)-.02)/.125)**2).astype('f4')[...,None]
def titles(y,T):
    H,W=y.shape[:2]; k=W/1920.; L=lambda *a,**b: line(a[0],a[1],a[2]*k,a[3],W,H,a[4]*k,a[5]*k,*a[6:])
    al=fade(T,1.6,6.6,1.6,1.3)
    if al>0: y=over(y,L('Every moment, somewhere on Earth, the sun is rising.',CI,48,.018+.0022*(T-1.6),960,392),al*.94)
    al=fade(T,9.0,14.7,1.8,1.3)
    if al>0:
        g=ss((T-9.)/6.); a=L('ONE  DAY  ON  EARTH',CZ,100,.17+.045*g,960,268); y=y+(blur(a,16*k)*al*.20)[...,None]*np.array([1.,.82,.6],'f4'); y=over(y,a,al)
    for s,(n,c,q) in CAP.items():
        t=T-T0[s]; a0,b0=CAPT[s]; al=fade(t,a0,b0,1.1,.9)
        if al>0:
            g=(t-a0)*.0022; X=112; y=y*(1-(.20+.26*float(1-sst(.55,.85,np.median(y[int(H*.76):int(H*.92),:int(W*.3)]))))*al*capshade(H,W)); m1=L(n.upper(),CZ,52,.12+g,X,664,'l'); m2=L(c.upper()+'     '+q,JO,23,.17+g*.6,X+2,707,'l'); ha=1-np.exp(-blur(m1+m2*1.3,26*k)*2.6)+.55*(1-np.exp(-blur(m1+m2*1.2,7*k)*2.2)); y=soften(y,ha*al**1.8,k) if s=='fuji' else y*(1-.52*al**1.8*np.clip(ha,0,1.25)[...,None]); y=over(y,m1,al*.98,shadow=.5); y=over(y,m2,al*(.98 if s=='fuji' else .92),shadow=.5); w=0; b=np.zeros((H,W),'f4'); w=(66*ss((t-a0)/1.4))*k; cv2.rectangle(b,(int((X+2)*k),int(598*k)),(int((X+2)*k+w),int(598*k+max(1,1.8*k))),1.,-1); y=over(y,b,al*.8,shadow=.4)
    t=T-HT; al=fade(t,10.6,16.4,1.6,1.2); a2=fade(t,12.0,16.4,1.5,1.2)
    if al>0:
        m1=L('The most beautiful place in the universe',CI,50,.018+.002*(t-10.6),610,556); m2=L('is the one we already share.',CI,50,.018+.002*(t-10.6),610,622); ha=1-np.exp(-blur(m1*al+m2*a2,34*k)*3.2); y=y*(1-.62*np.clip(ha,0,1)[...,None]); y=over(y,m1,al*.97,shadow=.5); y=over(y,m2,a2*.97,shadow=.5)
    al=fade(t,22.6,27.4,1.4,1.2)
    if al>0: y=over(y,L('ONE  DAY  ON  EARTH',CZ,47,.17+.004*(t-22.6),1480,412),al)
    return y
def soften(y,ha,k):
    """busy blossoms behind small type: melt them slightly out of focus and darken, only right behind the letters"""
    H,W=y.shape[:2]; h0,w1=int(H*.70),int(W*.42); m=np.clip(ha[h0:,:w1],0,1)[...,None]; c=y[h0:,:w1]; b=cv2.GaussianBlur(np.ascontiguousarray(c),(0,0),9*k); y=y.copy(); y[h0:,:w1]=(c*(1-.85*m)+b*.85*m)*(1-.66*m); return y
def segs(T):
    """-> (shot, t, next, tn, p, kind)"""
    for i,(s,k,d) in enumerate(CUT):
        e=T0[s]+DUR[s]
        if k and T>=e-d and T<e: n=CUT[i+1][0]; return s,T-T0[s],n,T-T0[n],(T-(e-d))/d,k
        if T<e-(d if k else 0) or not k: return s,T-T0[s],None,0,0,None
CLOUD=dict(dawn=dict(warm=1.6),everest=dict(dirn=(.7,-.2),warm=1.),fuji=dict(dirn=(.2,-.9)))
def frame(src,f):
    T=f/FPS; s,t,n,tn,p,k=segs(T); A=graded(src,s,min(t,DUR[s]-1/FPS)); c0,s0=LOOK[s]
    if n:
        B=graded(src,n,tn); ctx=CLOUD.get(s,{}) if k in('cloud','mist') else {}
        if k=='glare': q=sunpos(s,t) or (0,.6); ctx=dict(pos=q)
        A=trans(k,A,B,float(p),T,ctx); w=float(ss(p)); c0,s0=c0*(1-w)+LOOK[n][0]*w,s0*(1-w)+LOOK[n][1]*w
    H,W=A.shape[:2]; x=A.astype('f4')*vign(H,W); x*=float(ss(T/2.2))**1.6; end=T-HT; x*=float(1-ss((end-24.6)/3.2)); y=grade(x,c0,s0); y=titles(y,T); return grain(np.clip(y,0,1),f)
def writer(out,W,H,extra):
    return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',str(FPS),'-i','-',*extra,out],stdin=subprocess.PIPE)
if __name__=='__main__':
    m,d=sys.argv[1:3]
    if m=='info': print(TOTAL,NF); [print(k,round(v,2)) for k,v in T0.items()]
    if m=='sheet':
        out,cols,w=sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); W=960; H=402; src=Src(d,W,H,True); I=[]
        for q in sys.argv[6:]: y=frame(src,int(round(float(q)*FPS))); y=cv2.resize((y[:,:,::-1]*255).astype('uint8'),(w,int(w*H/W)),interpolation=cv2.INTER_AREA); cv2.putText(y,q,(6,16),0,.45,(255,255,255),1,cv2.LINE_AA); I.append(y)
        while len(I)%cols: I.append(np.zeros_like(I[0]))
        cv2.imwrite(out,np.vstack([np.hstack(I[i:i+cols]) for i in range(0,len(I),cols)]),[1,90])
    if m=='frames':
        a,b,out=int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; sc=float(sys.argv[6]) if len(sys.argv)>6 else 1.; W,H=int(S.W*sc)//2*2,int(S.H*sc)//2*2; src=Src(d,W,H,'--loose' in sys.argv); enc=['-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p'] if '--draft' in sys.argv else ['-c:v','libx264','-preset','veryfast','-qp','9','-pix_fmt','yuv422p10le']
        cs=['-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']; w=writer(out,W,H,cs+enc)
        for f in range(a,b+1): w.stdin.write((frame(src,f)*65535+.5).astype('<u2').tobytes())
        w.stdin.close(); sys.exit(w.wait())
