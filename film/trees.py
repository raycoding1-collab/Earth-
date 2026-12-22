"""Procedural plants -> (verts, tris, colours)."""
import numpy as np
def _tube(P,R,n=6):
    P=np.asarray(P,float); k=len(P); d=np.gradient(P,axis=0); d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9; a=np.cross(d,[.3,.9,.1]); a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-9; b=np.cross(d,a); t=np.linspace(0,2*np.pi,n,endpoint=False)
    V=(P[:,None]+np.asarray(R)[:,None,None]*(np.cos(t)[None,:,None]*a[:,None]+np.sin(t)[None,:,None]*b[:,None])).reshape(-1,3); i=np.arange(k*n).reshape(k,n); j=np.roll(i,-1,1); q=np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4); return V,np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
class M:
    def __init__(s): s.v=[];s.f=[];s.c=[];s.n=0
    def add(s,v,f,c): v=np.asarray(v,'f4').reshape(-1,3); s.v.append(v); s.f.append(np.asarray(f,'i4')+s.n); c=np.asarray(c,'f4'); s.c.append(np.broadcast_to(c,(len(v),c.shape[-1]))[:,:3] if c.ndim==1 else c); s.n+=len(v)
    def out(s): c=np.concatenate(s.c); return np.concatenate(s.v),np.concatenate(s.f),np.concatenate([c,np.ones((len(c),1),'f4')],1)
def quads(m,p,a,b,c):
    """cards: centre p, half axes a,b (n,3)"""
    n=len(p); V=np.stack([p-a,p-b*.9,p+a,p+b*.9],1).reshape(-1,3); i=np.arange(n)[:,None]*4; m.add(V,np.concatenate([i+[0,1,2],i+[0,2,3]]),np.repeat(c,4,0))
def conifer(seed,h=18.,lod=1.):
    r=np.random.RandomState(seed); m=M(); m.add(*_tube([[0,0,-1.],[0,0,h*.5],[0,0,h]],[h*.014,h*.009,.02]),[.09,.065,.045]); W=int(44*lod); w=r.uniform(.14,.19)
    for k in range(W):
        u=(k+.5)/W; z=h*(.06+.93*u); L=h*w*(1-u)**.82*(.75+.4*r.rand())+.15; nb=int(6+3*(1-u))
        for a in r.rand()*6.28+np.arange(nb)*6.283/nb+r.randn(nb)*.18:
            l=L*r.uniform(.7,1.12); nt=max(3,int(13*lod*(l/L))); s=(np.arange(nt)+.6)/nt; d=np.array([np.cos(a),np.sin(a),0]); e=np.array([-np.sin(a),np.cos(a),0]); P=d*(s*l)[:,None]; P[:,2]=z-l*(.12*s+.42*s**2)+l*.16*s**4
            sd=np.where(np.arange(nt)%2,1,-1)[:,None]; tl=(l*.30*(1-s*.6)+.12)[:,None]; ax=(d*.55+e*sd)*tl*.62; ax[:,2]-=tl[:,0]*.22; bx=(d*.5-e*sd*.2)*tl*.2+np.array([0,0,1.])*r.uniform(.02,.12,(nt,1))
            g=(.45+.75*s)[:,None]*(.8+.4*r.rand(nt,1)); quads(m,P+ax*.6,ax,bx,np.array([.028,.055,.026])*g)
    return m.out()
def crown(seed,h=8.,rad=3.5,n=2600,col=(.05,.085,.025),leaf=.38,trunk=(.10,.075,.05),flat=.7,nb=9):
    r=np.random.RandomState(seed); m=M(); C=r.randn(nb,3); C/=np.linalg.norm(C,axis=1,keepdims=True); C*=rad*r.uniform(.2,.68,(nb,1)); C[:,2]=C[:,2]*flat+h-rad*flat*.8; R=rad*r.uniform(.35,.62,nb)
    m.add(*_tube([[0,0,-.6],[r.randn()*.2,r.randn()*.2,h*.35],[0,0,h*.8]],[h*.03,h*.022,h*.008]),trunk)
    for c in C[:6]: m.add(*_tube([[0,0,h*.3],(np.array([0,0,h*.35])+c)/2,c],[h*.016,h*.011,.02],4),trunk)
    k=r.randint(0,nb,n); d=r.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True); d[:,2]=np.abs(d[:,2])*.85+d[:,2]*.15; q=r.uniform(.72,1.05,(n,1)); P=C[k]+d*R[k][:,None]*q*[1,1,flat]
    a=np.cross(d+r.randn(n,3)*.55,[0,0,1.]); a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-9; b=np.cross(d+r.randn(n,3)*.5,a); b/=np.linalg.norm(b,axis=1,keepdims=True)+1e-9; s=leaf*r.uniform(.6,1.3,(n,1)); g=(.5+.7*(q-.72)/.33)*(.75+.5*r.rand(n,1)); quads(m,P,a*s,b*s*.7,np.array(col)*g); return m.out()
def palm(seed,h=11.):
    r=np.random.RandomState(seed); m=M(); b=r.randn(2)*h*.12; T=np.array([[b[0]*u*u,b[1]*u*u,h*u] for u in np.linspace(-.05,1,7)]); m.add(*_tube(T,np.linspace(.22,.13,7)),[.16,.13,.10]); t=T[-1]
    for a in np.arange(17)*2.4+r.rand():
        L=r.uniform(3.6,4.8); up=r.uniform(-.1,.95); s=np.linspace(.06,1,26); d=np.array([np.cos(a),np.sin(a),0]); e=np.array([-np.sin(a),np.cos(a),0]); P=t+d*(L*s*(1-.18*s))[:,None]; P[:,2]+=L*(up*s-(.55+up*.75)*s**2)
        for sd in(-1,1):
            tl=(1.0*np.sin(np.pi*np.clip(s*.93+.05,0,1))**.7)[:,None]; ax=(e*sd*.85+d*.55)*tl*.5; ax[:,2]-=tl[:,0]*.28; quads(m,P+ax,ax,np.repeat((d*.085)[None],26,0),np.array([.055,.10,.025])*(.6+.6*r.rand(26,1)))
    return m.out()
