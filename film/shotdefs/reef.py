"""Under the lagoon: coral gardens, a river of fish, and a manta ray that eclipses the sun."""
import numpy as np, os, math
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','reef'); DUR=14.; AZ=14.; EL=47.; SA=25.
def _d(el,az): e,a=np.radians(el),np.radians(az); return np.array([np.cos(e)*np.sin(a),np.cos(e)*np.cos(a),np.sin(e)])
L=_d(EL,AZ); LA=_d(SA,AZ); B=np.array([.095,.033,.025])
def cam(t):
    u=t/DUR; p=S.cr([(-1.5,-9.,-1.1),(-.6,-4.,-4.6),(.2,3.,-6.2),(.6,10.,-6.5),(.8,16.,-6.4),(.9,20.5,-6.1)],u)+S.drift(t,31,.10); e=np.interp(t,[0,2,4,7,9.,11.5,14],[-30,-17,-5,1.,9.,27.,34.]); k=np.arange(-6,7)*.16; e=np.mean([np.interp(t+q,[-3,0,2,4,7,9.,11.5,14,17],[-34,-30,-17,-6,0.,10.,34.,44.,46.]) for q in k]); a=np.mean([np.interp(t+q,[0,4,8,12,14],[4,-4,3,AZ-5,AZ-3.]) for q in k]); return p,S.look(p,p+_d(e,a),1.6*np.sin(t*.45)),21.
SHOT=dict(name='reef',dur=DUR,cam=cam,spp=30,near=.08,ex=.86,gain=(1.06,1.,.97),bounces=(2,2,1,1,8))
BOM=[(-2.6,3.2,1.25,1.7),(3.3,8.,1.5,2.4),(-2.2,13.6,1.5,2.5),(2.0,20.5,1.3,1.9),(-1.6,28.,2.1,3.3),(3.4,34.,2.2,3.6),(-3.,43.,2.4,3.8),(1.,52.,2.6,4.)]
def floor(x,y):
    import nm
    c=2.2*np.sin(y*.085)+.9*np.sin(y*.23+1); d=np.abs(x-c); w=nm.fbm_a(x/9,y/9,x*0+3,4); k=np.clip((d-3.0-2.2*w)/8.5,0,1); k=k*k*(3-2*k); z=-10.4+k*(4.6+2.6*nm.fbm_a(x/14,y/14,x*0+7,3)); r=nm.ridged_a(x/5.5,y/5.5,x*0+1,5,.55); z=z+k*(r-.4)*2.4+nm.fbm_a(x/1.6,y/1.6,x*0,5,.6)*.62*k; z=z+(1-k)*(.06*np.sin((y+w*3)*9+x*1.3)+.25*w); 
    for bx,by,br,bh in BOM: q=np.exp(-((((x-bx)*(1+.25*w))**2+((y-by)*.8)**2)/br**2)**1.6); z=z+bh*q*(.85+.5*r); k=np.maximum(k,np.clip(q*2.2,0,1))
    return np.minimum(z,-2.6),k
def tubes(m,segs,n=6,k=4):
    import trees
    for P,R,c in segs: v,f=trees._tube(P,R,n); u=np.linspace(0,1,len(P)).repeat(n)[:,None]; m.add(v,f,c[0]*(1-u)+c[1]*u)
def staghorn(seed,ca,cb):
    import trees; r=np.random.RandomState(seed); m=trees.M(); G=[]; ca,cb=np.array(ca),np.array(cb)
    def grow(p,d,l,rad,lv):
        q=[p]
        for i in range(4): d=d+r.randn(3)*.13+np.array([0,0,.10]); d/=np.linalg.norm(d); q.append(q[-1]+d*l/4)
        tip=lv==3; R=np.linspace(rad,rad*(.45 if tip else .78),5); u0,u1=lv/4.,(lv+1)/4.; G.append((np.vstack([q,q[-1]+d*rad*.35]),np.r_[R,.002],(ca*(1-u0)+cb*u0,ca*(1-u1)+cb*u1)))
        if not tip:
            for _ in range(r.randint(2,5)): a=r.randn(3); a-=a@d*d; a/=np.linalg.norm(a); s=r.uniform(.45,.95); e=d*np.cos(s)+a*np.sin(s); e[2]=abs(e[2])*.8+.12; e/=np.linalg.norm(e); grow(q[r.randint(2,5)],e,l*r.uniform(.6,.95),rad*.78,lv+1)
    for _ in range(9): a=r.rand()*6.28; s=r.uniform(.1,1.1); grow(np.array([np.cos(a)*.12,np.sin(a)*.12,-.08]),np.array([np.cos(a)*np.sin(s),np.sin(a)*np.sin(s),np.cos(s)]),r.uniform(.26,.42),.040,0)
    tubes(m,G,7); return m.out()
def table(seed,ca,cb):
    import trees; r=np.random.RandomState(seed); m=trees.M(); n=120; k=30; th=np.linspace(0,2*np.pi,n,endpoint=False); ph=r.rand(6)*6.28; rim=1+sum(.10/(i+1)**.7*np.sin((i+2)*th+ph[i]) for i in range(6)); q=np.linspace(0,1,k); T,Q=np.meshgrid(th,q); Rr=Q*rim[None]; ca,cb=np.array(ca),np.array(cb)
    for sgn in(1,-1): z=.50+.10*Q**2+(.0 if sgn>0 else -.05-.28*(1-Q)**2.2)+.02*np.sin(T*9+Q*13); V=np.stack([Rr*np.cos(T),Rr*np.sin(T),z],-1); i=np.arange(n*k).reshape(k,n); j=np.roll(i,-1,1); f=np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4)[:,::sgn]; c=ca*(1-Q[...,None]**3)+cb*Q[...,None]**3; m.add(V,np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]),(c*(1 if sgn>0 else .45)).reshape(-1,3))
    G=[]
    for _ in range(1500): a=r.rand()*6.28; s=np.sqrt(r.rand())*.985; R=s*np.interp(a,th,rim); h=r.uniform(.035,.085); p=np.array([R*np.cos(a),R*np.sin(a),.49+.10*s*s]); d=np.array([np.cos(a)*s*.7,np.sin(a)*s*.7,1.])+r.randn(3)*.2; c=ca*(1-s**3)+cb*s**3; G.append(([p,p+d*h*.6,p+d*h],[.016,.013,.004],(c*.8,c*1.5+.04)))
    tubes(m,G,5); v,f=trees._tube([[0,0,-.3],[0,0,.2],[0,0,.42]],[.20,.13,.30],10); m.add(v,f,ca*.5); return m.out()
def brain(seed,ca,cb):
    import nm, trees; m=trees.M(); n,k=260,110; T,P=np.meshgrid(np.linspace(0,2*np.pi,n,endpoint=False),np.linspace(0,1.75,k)); x,y,z=np.sin(P)*np.cos(T),np.sin(P)*np.sin(T),np.cos(P); lo=nm.fbm_a(x*1.3+seed,y*1.3,z*1.3,3); w=nm.fbm_a(x*4+seed,y*4,z*4,2); g=np.sin((nm.fbm_a(x*3.1+seed,y*3.1,z*3.1,3,.45)+w*.1)*34); g=np.clip(g*1.4,-1,1); r=.62*(1+.28*lo)+.016*g; V=np.stack([x*r,y*r,z*r*.82],-1); u=(g*.5+.5)[...,None]; c=np.array(ca)*(1-u)+np.array(cb)*u; i=np.arange(n*k).reshape(k,n); j=np.roll(i,-1,1); f=np.stack([i[:-1],i[1:],j[1:],j[:-1]],-1).reshape(-1,4); m.add(V,np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]),c.reshape(-1,3)); return m.out()
def fan(seed,ca,cb):
    import trees; r=np.random.RandomState(seed); m=trees.M(); G=[]; ca,cb=np.array(ca),np.array(cb)
    def grow(p,a,l,rad,lv):
        q=[p]
        for i in range(3): a+=r.randn()*.14; q.append(q[-1]+np.array([np.sin(a),r.randn()*.03,np.cos(a)])*l/3)
        u=lv/7.; G.append((q,np.linspace(rad,rad*.8,4),(ca*(1-u)+cb*u,ca*(1-u)+cb*u)))
        if lv<7:
            for s in ((-1,1) if r.rand()<.88 else (0,)): grow(q[-1],np.clip(a+s*r.uniform(.22,.52),-1.75,1.75),l*r.uniform(.72,.98),rad*.74,lv+1)
    for a in(-.5,0.,.5): grow(np.array([0,0,-.05]),a,.22,.026,0)
    tubes(m,G,4); return m.out()
def sponge(seed,ca,cb):
    import trees; r=np.random.RandomState(seed); m=trees.M(); G=[]
    for _ in range(9): a=r.rand()*6.28; h=r.uniform(.35,.95); b=np.array([np.cos(a),np.sin(a),0])*r.uniform(.03,.2); t=b*2.2+np.array([0,0,h]); R=r.uniform(.05,.085); G.append(([b-[0,0,.1],b*1.3+[0,0,h*.4],t,t+[0,0,.015],t-[0,0,.02],t-[0,0,h*.3]],[R*.8,R,R*1.15,R*1.0,R*.75,R*.5],(np.array(ca),np.array(cb))))
    tubes(m,G,12); return m.out()
def anemone(seed,ca,cb):
    import trees; r=np.random.RandomState(seed); m=trees.M(); G=[]
    for _ in range(330): d=r.randn(3); d[2]=abs(d[2])+.35; d/=np.linalg.norm(d); p=d*np.array([.24,.24,.10]); e=d+r.randn(3)*.35+[.25,.1,.15]; e/=np.linalg.norm(e); h=r.uniform(.14,.24); G.append(([p,p+d*h*.5,p+d*h*.6+e*h*.45,p+d*h*.65+e*h*.52],[.014,.012,.013,.004],(np.array(ca),np.array(cb))))
    tubes(m,G,5); return m.out()
def fish(phase,kind):
    """body lofted from ellipses; the swim wave is baked per phase"""
    import trees; m=trees.M(); n,k=12,20; s=np.linspace(0,1,k); h=(np.sin(np.pi*s**.62)**.85)*{0:.17,1:.125,2:.30}[kind]+.012; w=h*{0:.42,1:.55,2:.26}[kind]; th=np.linspace(0,2*np.pi,n,endpoint=False); bend=lambda x:.075*(x+.15)**2*np.sin(phase*2*np.pi/8-x*3.6)
    X=.5-s; V=np.stack([X[:,None]+0*th,bend(s)[:,None]+w[:,None]*np.sin(th),h[:,None]*np.cos(th)],-1); up=np.clip(V[...,2]/(h[:,None]+1e-6)*.5+.5,0,1)[...,None]; q=s[:,None,None]
    C={0:lambda:(np.array([.95,.26,.10])*(1-up)+np.array([.95,.40,.08])*up)*(1-.35*q)+np.array([.55,.08,.30])*.35*q,1:lambda:np.array([.72,.80,.84])*(1-up**2)+np.array([.06,.22,.42])*up**2,2:lambda:np.array([.95,.70,.06])*np.where((np.abs(q-.13)<.045),.05,1.)}[kind](); C=C*np.ones(V.shape); C[(np.abs(s-.11)<.03)]*=np.where((np.abs(np.cos(th)-.25)<.3)[:,None],.08,1.) if kind<2 else 1.
    i=np.arange(n*k).reshape(k,n); j=np.roll(i,-1,1); f=np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4); m.add(V,np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]),C.reshape(-1,3)); b,b2=bend(.97),bend(1.25); col=C[-3,0]*1.0; H=.17 if kind<2 else .13
    m.add([[-.45,b,0],[-.62,b2*.8,.02],[-.76,b2,H],[-.76,b2,-H],[-.62,b2*.8,-.02]],[[0,1,2],[0,3,4]],col); hm=h.max(); m.add([[.22,bend(.28),hm*.85],[.05,bend(.45),hm*1.65],[-.30,bend(.8),hm*.95],[-.30,bend(.8),hm*.3]],[[0,1,2],[0,2,3]],col*.9); m.add([[-.02,bend(.5),-hm*.8],[-.18,bend(.68),-hm*1.5],[-.32,bend(.82),-hm*.5]],[[0,1,2]],col*.9); return m.out()
NU,NV=70,60
def manta(ph,amp=.30,bank=0.):
    """half-span = 1 unit, nose +x; analytic wing beat"""
    y=np.linspace(-1,1,2*NU+1); v=(1-np.cos(np.linspace(0,np.pi,NV)))/2; Y,Q=np.meshgrid(y,v,indexing='ij'); a=np.abs(Y); le=.43-.655*a**2.15-.035*np.exp(-(a/.10)**2); te=-.47+.245*a+.17*np.sin(np.pi*np.clip(a,0,1)**.85); X=le+(te-le)*Q; ch=np.clip(le-te,1e-4,None)
    foil=np.sqrt(np.clip(Q,0,1))*(1-Q)*2.6; th=(.088*(1-a)**1.5+.004)*foil+.062*np.exp(-(a/.17)**2)*np.sin(np.pi*np.clip(Q,0,1)**.6); lag=a*1.25+(Q-.4)*.55*a; w=amp*a**1.7; flap=lambda A,qq:amp*A**1.7*np.sin(ph-A*1.25-(qq-.4)*.55*A)+.07*A**1.5+.02*np.sin(ph+1.2)*(1-A)
    z=flap(a,Q); sh=1-.10*a**2*np.abs(np.sin(ph-a*1.25)); tip=.05*a**3*np.cos(ph-a); T=np.stack([X+tip,Y*sh,z+th*1.0],-1); U=np.stack([X+tip,Y*sh,z-th*.62],-1); return T,U,flap
def mantaCol():
    import nm
    T,U,_=manta(0.,0.); x,y=T[...,0],np.abs(T[...,1]); n=nm.fbm_a(x*7,T[...,1]*7,x*0,4); dark=np.array([.018,.022,.028]); c=np.tile(dark,x.shape+(1,))*(1+.7*n[...,None]); sh=np.clip(1-np.abs(x-(.20-.30*(y-.16)))/.075+n*.9,0,1)*np.clip((y-.10)*9,0,1)*np.clip((.52-y)*6,0,1); c=c+(sh**.8)[...,None]*np.array([.50,.54,.56]); tipw=np.clip((y-.93)*14,0,1)[...,None]; c=c*(1-tipw)+tipw*.35
    b=np.array([.36,.39,.41])*(1+.16*n[...,None]); ch=np.clip((T[...,0]-x.min(1,keepdims=True))/(x.max(1,keepdims=True)-x.min(1,keepdims=True)+1e-6),0,1); mar=np.clip((.24-ch)*7+n,0,1)[...,None]*np.clip((y-.2)*4,0,1)[...,None]; b=b*(1-.72*mar)
    for k in range(5): gx=.17-.052*k; b=b*(1-.86*(np.exp(-((x-gx-.10*(y-.12))/.0085)**2)*np.clip((y-.055)*40,0,1)*np.clip((.165-.008*k-y)*40,0,1))[...,None])
    r=np.random.RandomState(4)
    for _ in range(26): sx,sy,s=r.uniform(-.34,.02),r.uniform(-.20,.20),r.uniform(.008,.024); b=b*(1-.88*np.exp(-(((x-sx)**2+(T[...,1]-sy)**2)/s**2)**2)[...,None])
    mo=np.exp(-((x-.375)/.030)**2)*np.clip((.15-y)*30,0,1); b=b*(1-.93*mo[...,None]); return np.clip(c,.004,1),np.clip(b,.004,1)
def mantaMesh(ph,amp,s):
    import trees; T,U,fl=manta(ph,amp); n,k=T.shape[:2]; m=trees.M(); i=np.arange(n*k).reshape(n,k); f=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); F=np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]); c,b=MC; m.add(T,F[:,::-1],c.reshape(-1,3)); m.add(U,F,b.reshape(-1,3)); z0=float(fl(np.array(0.),.5)); dk=[.02,.024,.03]
    for sg in(-1,1):
        u=np.linspace(0,1,14); roll=.05*np.sin(ph*.5+sg); P=np.stack([.36+.27*u-.05*u**3,sg*(.165+.035*np.sin(u*2.6)-.075*u**2.2),z0-.005-.085*u**1.6+roll*u],-1); W=.052*(1-u**3.5)**.6+.004; e=np.array([0,.35*sg,1.]); e/=np.linalg.norm(e); q=np.linspace(0,2*np.pi,10,endpoint=False); V=P[:,None]+W[:,None,None]*(np.cos(q)[None,:,None]*e+np.sin(q)[None,:,None]*.22*np.array([0,1.,-.35*sg])); a=np.arange(140).reshape(14,10); g=np.roll(a,-1,1); ff=np.stack([a[:-1],g[:-1],g[1:],a[1:]],-1).reshape(-1,4); m.add(V,np.concatenate([ff[:,[0,1,2]],ff[:,[0,2,3]]]),dk)
        v,ff=trees._tube([[.335,sg*.205,z0],[.335,sg*.222,z0],[.335,sg*.236,z0]],[.030,.026,.003],10); m.add(v,ff,[.01,.01,.012])
    u=np.linspace(0,1,24); v,ff=trees._tube(np.stack([-.44-.95*u,.05*np.sin(ph*.5-u*3)*u,z0+.012-.10*u**2+.02*np.sin(ph-u*4)*u],-1),.016*(1-u)**.7+.0025,7); m.add(v,ff,dk); m.add([[-.36,0,z0+.03],[-.46,.004,z0+.085],[-.50,0,z0+.015]],[[0,1,2]],dk); v,f,c=m.out(); return v*s,f,c
MC=None
def path(k):
    c=lambda t:cam(t)[0]; q=c(12.9)+L*6.6; h=np.array([.93,.37,0.])
    if k==0: return [(-2.,(-17.,-6.,-3.6)),(2.,(-9.,6.5,-3.3)),(5.,(-3.4,15.,-3.9)),(7.8,(-1.9,22.5,-3.9)),(10.4,tuple(q-h*4.6+[0,.9,-.55])),(12.9,tuple(q)),(15.5,tuple(q+h*4.8+[0,.4,.1])),(18.,tuple(q+h*9.5))]
    if k==1: return [(-2.,(19.,34.,-4.6)),(4.,(11.5,27.,-4.9)),(9.,(6.,33.,-4.4)),(14.,(1.5,41.,-3.5)),(18.,(-3.,49.,-3.2))]
    return [(-2.,(-15.,42.,-4.2)),(5.,(-9.,35.,-4.9)),(10.,(-7.5,41.,-3.7)),(15.,(-1.,47.,-2.9)),(19.,(5.,51.,-2.8))]
def at(k,t):
    """natural-ish cubic through the timed keys (numpy only: Blender has no scipy)"""
    K=path(k); x=np.array([q[0] for q in K]); y=np.array([q[1] for q in K],float); n=len(x); h=np.diff(x); A=np.zeros((n,n)); b=np.zeros((n,3)); A[0,0]=A[-1,-1]=1
    for i in range(1,n-1): A[i,i-1],A[i,i],A[i,i+1]=h[i-1],2*(h[i-1]+h[i]),h[i]; b[i]=6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
    m=np.linalg.solve(A,b); i=int(np.clip(np.searchsorted(x,t)-1,0,n-2)); u,w,H=t-x[i],x[i+1]-t,h[i]; a0,a1=y[i]/H-m[i]*H/6,y[i+1]/H-m[i+1]*H/6
    return m[i]*w**3/(6*H)+m[i+1]*u**3/(6*H)+a0*w+a1*u, -m[i]*w**2/(2*H)+m[i+1]*u**2/(2*H)-a0+a1, m[i]*w/H+m[i+1]*u/H
def pose(k,t):
    p,v,a=at(k,t); f=v/np.linalg.norm(v); l=np.cross([0,0,1.],f); l/=np.linalg.norm(l); bank=np.clip((a@l)*1.1,-.5,.5); u=np.cross(f,l); c,s=np.cos(-bank),np.sin(-bank); l,u=l*c+u*s,u*c-l*s; return p,np.stack([f,l,u],1)
PH=[(1.55,.4,.30,2.5),(1.35,2.4,.27,2.2),(1.42,4.4,.28,2.1)]
def school(f):
    """three kinds of traffic: anthias hovering over the coral, a ribbon of fusiliers, a few butterflyfish"""
    t=f/24.; r=np.random.RandomState(8); O=[]; q=np.load(D+'/anth.npy'); n=len(q); a=r.rand((n)); w=np.stack([np.sin(t*.7+q[:,3])*.32+np.sin(t*1.9+q[:,4])*.07,np.sin(t*.6+q[:,4])*.32+np.sin(t*2.1+q[:,5])*.07,np.sin(t*.9+q[:,5])*.17],1); P=q[:,:3]+w; hd=q[:,6]+.45*np.sin(t*.5+q[:,3]); O.append(np.c_[P,.12*np.sin(t*.9+q[:,4]),hd,q[:,7],(q[:,8]+t*q[:,9]*8)%8//1])
    n=420; s=np.r_[r.uniform(0,1,n)]; ox=r.randn(n,3)*np.array([.85,1.,.5])*(.45+.8*np.sin(np.pi*s))[:,None]; T=(s*13.-9.)+t*1.55; X=lambda T:np.stack([8.6-5.2*np.tanh((T-7)/7.)-1.1*np.sin(T*.24),6.+T*1.45,-5.3+.75*np.sin(T*.30)],-1); p=X(T); d=X(T+.05)-p; hd=np.arctan2(d[:,1],d[:,0]); w=.10*np.sin(t*1.3+ox*9); sz=r.uniform(.24,.33,n); O.append(np.c_[p+ox+w,-np.arcsin(d[:,2]/np.linalg.norm(d,axis=1)),hd+.08*np.sin(t*2+ox[:,0]*7),sz,8+(r.rand(n)*8+t*r.uniform(2.1,2.7,n)*8)%8//1])
    q=np.load(D+'/bfly.npy'); n=len(q); O.append(np.c_[q[:,0]+.7*np.sin(t*.35+q[:,3]),q[:,1]+.7*np.cos(t*.35+q[:,3]),q[:,2]+.12*np.sin(t*.8+q[:,4]),0*q[:,0],np.arctan2(-np.sin(t*.35+q[:,3]),np.cos(t*.35+q[:,3])),q[:,7],16+(q[:,8]+t*1.7*8)%8//1]); return np.concatenate(O).astype('f4')
def snow(t):
    q=np.load(D+'/snow.npy'); c=cam(t)[0]; b=np.array([13.,15.,7.]); return ((q[:,:3]*2*b+np.array([.10,.06,.03])*t+.05*np.sin(t*.8+q[:,3:6]*6.28)-c+b)%(2*b))-b+c
def bubbles(t):
    q=np.load(D+'/bub.npy'); c=np.array([-1.1,-6.8,-1.6]); T=t+.9; g=1-np.exp(-T*2.2); P=c+q[:,:3]*np.array([1.9,2.3,1.7])*(.35+.75*g)[...,None] if False else c+q[:,:3]*np.array([1.9,2.6,1.7])*(.35+.75*g); P[:,2]+=T*(.18+1.1*np.minimum(q[:,6],.03)*6)*1.0-1.1; P[:,:2]+=.05*np.sin(T*9+q[:,3:5]*6.28); s=np.where(P[:,2]>-.12,0.,q[:,6]*np.clip((3.6-t)/1.2,0,1)); return P,s
def prep():
    import nm, trees, skyio, aqua
    global MC
    os.makedirs(D,exist_ok=True); r=np.random.RandomState(2); W=aqua.waves(); np.save(D+'/waves.npy',W); e=aqua.env(L); skyio.wexr(D+'/world.exr',e); X,Y=np.meshgrid(np.linspace(-34,34,1150),np.linspace(-14,66,1350)); Z,K=floor(X,Y); n=np.stack(np.gradient(Z,Y[1,0]-Y[0,0],X[0,1]-X[0,0]),-1); sl=np.hypot(n[...,0],n[...,1]); q=nm.fbm_a(X/.9,Y/.9,Z,5,.6); q2=nm.fbm_a(X/3.2+4,Y/3.2,Z/3,4); q3=nm.fbm_a(X/2.1+14,Y/2.1+3,Z/3,4); sand=np.array([.66,.60,.47])*(1+.18*q[...,None]); rock=np.array([.19,.155,.125])*(1+.9*q[...,None]); u=np.clip(q2*3-.25,0,1)[...,None]; rock=rock*(1-u*.7)+u*.7*np.array([.40,.15,.26]); u=np.clip(q3*3.2-.5,0,1)[...,None]; rock=rock*(1-u*.7)+u*.7*np.array([.30,.30,.09]); k=np.clip(K*5-.5+q*.8,0,1)[...,None]; np.savez(D+'/f.npz',v=np.stack([X,Y,Z],-1).astype('f4'),c=np.clip(sand*(1-k)+rock*k,.01,1).astype('f4'))
    pal=[([.42,.24,.10],[.95,.72,.42]),([.34,.12,.30],[.86,.52,.88]),([.16,.24,.36],[.50,.72,.98]),([.55,.17,.10],[1.,.55,.42]),([.30,.30,.08],[.82,.85,.30]),([.50,.14,.24],[1.,.52,.62])]
    G=[staghorn(i,*pal[i]) for i in range(6)]+[table(10+i,*pal[[0,2,1,4][i]]) for i in range(4)]+[brain(20+i,*[([.20,.13,.05],[.52,.44,.16]),([.10,.17,.09],[.40,.56,.28]),([.30,.14,.12],[.70,.42,.34])][i]) for i in range(3)]+[fan(30+i,*[([.30,.05,.25],[.85,.22,.62]),([.50,.12,.03],[1.,.42,.12]),([.45,.05,.07],[.95,.18,.20])][i]) for i in range(3)]+[sponge(40+i,*[([.45,.33,.04],[.98,.80,.18]),([.28,.10,.36],[.70,.36,.85])][i]) for i in range(2)]+[anemone(50+i,*[([.30,.26,.16],[.85,.80,.55]),([.20,.28,.14],[.72,.62,.95])][i]) for i in range(2)]
    np.save(D+'/gen.npy',np.array(G,dtype=object),allow_pickle=True); N=60000; x,y=r.uniform(-30,30,N),-12+76*r.rand(N)**1.15; z,k=floor(x,y); e=.12; nx=-(floor(x+e,y)[0]-floor(x-e,y)[0])/(2*e); ny=-(floor(x,y+e)[0]-floor(x,y-e)[0])/(2*e); cl=nm.fbm_a(x/4.,y/4.,x*0+2,3); C=np.array([cam(t)[0] for t in np.linspace(0,DUR,60)]); from scipy.spatial import cKDTree; dc=cKDTree(C).query(np.c_[x,y,z])[0]; ok=(k>.24)&(r.rand(N)<np.clip(.30+cl*1.6,.03,.75))&(dc>2.2); x,y,z,nx,ny,cl,dc=[v[ok] for v in (x,y,z,nx,ny,cl,dc)]
    n=len(x); zone=nm.fbm_a(x/6+9,y/6,x*0+8,2); kk=r.rand(n); typ=np.where(kk<.56,((zone*15+2+r.randn(n)*.9)%6).astype(int),np.where(kk<.615,6+r.randint(0,4,n),np.where(kk<.74,10+r.randint(0,3,n),np.where(kk<.82,13+r.randint(0,3,n),np.where(kk<.90,16+r.randint(0,2,n),18+r.randint(0,2,n)))))); typ=np.where((typ==2)&(r.rand(n)<.6),5,typ); typ=np.where((typ==1)&(r.rand(n)<.35),3,typ); sc=np.where(typ<6,r.uniform(.6,1.75,n),np.where(typ<10,r.uniform(.5,1.5,n),np.where(typ<13,r.uniform(.35,1.35,n),np.where(typ<16,r.uniform(.6,1.4,n),r.uniform(.6,1.2,n))))); sc=np.minimum(sc,np.maximum((dc-1.3)*.8,.3)); T=cKDTree(np.c_[x,y]); keep=np.ones(n,bool); o=np.argsort(-sc)
    for i in o:
        if keep[i]:
            for j in T.query_ball_point([x[i],y[i]],sc[i]*np.array([.50]*6+[.72]*4+[.52]*3+[.30]*3+[.25]*4)[typ[i]]): keep[j]=keep[j] and j==i
    q=np.c_[x,y,z-.04,np.clip(-ny*.55,-.7,.7),np.clip(nx*.55,-.7,.7),r.rand(n)*6.28,sc,typ][keep]; fl=(q[:,7]>=6)&(q[:,7]<10); q[fl,3:5]*=.25; q[(q[:,7]>=13)&(q[:,7]<16),5]=r.randn(((q[:,7]>=13)&(q[:,7]<16)).sum())*.5; m=26000; x,y=r.uniform(-15,15,m),-11+48*r.rand(m)**1.2; z,k=floor(x,y); nx=-(floor(x+e,y)[0]-floor(x-e,y)[0])/(2*e); ny=-(floor(x,y+e)[0]-floor(x,y-e)[0])/(2*e); dc=cKDTree(C).query(np.c_[x,y,z])[0]; ok=(k>.16)&(r.rand(m)<np.clip(k*1.4,0,.85))&(dc>1.5); x,y,z,nx,ny=[v[ok] for v in (x,y,z,nx,ny)]; m=len(x); g=nm.fbm_a(x/1.7,y/1.7,x*0+5,3); ty=np.where(r.rand(m)<.62,((g*12+3+r.randn(m)*.7)%6).astype(int),r.choice([10,11,12,16,17,18,19],m)); q0=q
    q=np.concatenate([q,np.c_[x,y,z-.02,np.clip(-ny*.8,-1.,1.),np.clip(nx*.8,-1.,1.),r.rand(m)*6.28,r.uniform(.14,.46,m),ty]]); np.save(D+'/coral.npy',q.astype('f4')); print('coral',len(q0),'+',m); q=q0
    s=q[(q[:,7]<10)&(q[:,1]<30)&(cKDTree(C).query(q[:,:3])[0]<8.5)]; c=s[r.randint(0,len(s),70)]; m=2400; i=r.randint(0,70,m); p=c[i,:3]+r.randn(m,3)*np.array([.8,.8,.42])+[0,0,1.05]; p[:,2]=np.maximum(p[:,2],floor(p[:,0],p[:,1])[0]+.45); np.save(D+'/anth.npy',np.c_[p,r.rand(m,3)*6.28,r.randn(m)*.8+1.4,r.uniform(.12,.21,m),r.rand(m)*8,r.uniform(1.8,3.2,m)]); c=s[r.randint(0,len(s),34)]; np.save(D+'/bfly.npy',np.c_[c[:,:3]+[0,0,1.1],r.rand(34,3)*6.28,r.rand(34),r.uniform(.17,.25,34),r.rand(34)*8]); np.save(D+'/snow.npy',r.rand(5200,7)); b=r.randn(2600,3); b/=np.linalg.norm(b,axis=1,keepdims=True); np.save(D+'/bub.npy',np.c_[b*r.rand(2600)[:,None]**.45,r.rand(2600,3),.0045+.042*r.rand(2600)**4.5]); MC=mantaCol(); np.save(D+'/mc.npy',np.array(MC))
def prepframe(f):
    import aqua, skyio; W=np.load(D+'/waves.npy'); c=aqua.caustic(W,f/24.); np.save(D+f'/ca_{f}.npy',c.astype('f4')); skyio.wexr(D+f'/ca_{f}.exr',np.minimum(c,8.)/8.)
OB={}
def build(b,fr):
    import bpy; global MC
    MC=np.load(D+'/mc.npy'); b.set_fog(D+'/world.exr',[(B[1],1e6,0.)],tuple(B/B[1])); b.FOG['zmin']=-1.; b.world(D+'/world.exr'); b.sun(L,np.array([.60,.98,1.02])*6.6*8,.9)
    im=bpy.data.images.load(D+f'/ca_{fr[0]}.exr'); im.colorspace_settings.name='Non-Color'; OB['im']=im
    def gob(n):
        lp=n('ShaderNodeLightPath').outputs['Is Shadow Ray']; g=n('ShaderNodeNewGeometry'); d=n.vm('DOT_PRODUCT',g.outputs['Incoming'],tuple(-L),out=1); s=n.m('GREATER_THAN',d,.9993); s2=n.m('LESS_THAN',d,-.9993); s=n.m('MULTIPLY',lp,n.m('MAXIMUM',s,s2)); uv=n.vm('SCALE',n.vm('SUBTRACT',g.outputs['Position'],tuple(np.array([L[0],L[1],0])/L[2]*.02)),scale=1/14.); t=n('ShaderNodeTexImage',{0:uv},image=im,interpolation='Linear',extension='REPEAT').outputs[0]; return n('ShaderNodeBsdfTransparent',{0:n.mix(s,(1,1,1),t)})
    m=b.mat('gobo',gob,False); o=b.mesh('gobo',[(-90,-70,-.02),(90,-70,-.02),(90,130,-.02),(-90,130,-.02)],[[0,1,2,3]],None,m); o.visible_camera=False; o.visible_glossy=False; o.visible_diffuse=False; o.visible_transmission=False
    def rock(n): P=n('ShaderNodeNewGeometry').outputs['Position']; h=n.noise(P,5.,9,.68); g=n.noise(P,1.6,6,.6); c=n.mix(1.,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],n.ramp(h,[(.3,(.5,.5,.52)),(.5,(1,1,1)),(.7,(1.5,1.45,1.4))]),'MULTIPLY'); return b.bsdf(n,c,.85,n('ShaderNodeBump',{'Height':n.m('MULTIPLY_ADD',g,.5,h),'Distance':.10,'Strength':.8}).outputs[0],.2)
    q=np.load(D+'/f.npz'); v=q['v']; c=np.ones(v.shape[:2]+(4,),'f4'); c[...,:3]=q['c']; b.mesh('F',v,b.gridf(*v.shape[:2]),c,b.mat('F',rock))
    def coral(n): P=n('ShaderNodeNewGeometry').outputs['Position']; h=n.noise(P,38.,4,.6); c=n.mix(1.,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],n.mix(n('ShaderNodeObjectInfo').outputs['Random'],(.7,.72,.8),(1.25,1.2,1.1)),'MULTIPLY'); c=n.mix(1.,c,n.ramp(h,[(.35,(.72,.72,.72)),(.6,(1.2,1.2,1.2))]),'MULTIPLY'); return n('ShaderNodeMixShader',{0:.18,1:b.bsdf(n,c,.7,n('ShaderNodeBump',{'Height':h,'Distance':.012,'Strength':.7}).outputs[0],.25),2:n('ShaderNodeBsdfTranslucent',{0:c})})
    G=np.load(D+'/gen.npy',allow_pickle=True); q=np.load(D+'/coral.npy'); cm=b.mat('coral',coral); b.inst('C',[b.mesh(f'c{i:02d}',*g[:2],g[2],cm) for i,g in enumerate(G)],q[:,:3],q[:,5],q[:,6],q[:,7].astype(int),q[:,3:5])
    fm=b.mat('fish',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.32,spec=.6)); s=school(fr[0]); OB['s']=b.inst('S',[b.mesh(f's{k*8+p:02d}',*fish(p,k),fm) for k in range(3) for p in range(8)],s[:,:3],s[:,4],s[:,5],s[:,6].astype(int),np.c_[0*s[:,3],s[:,3]])
    mm=b.mat('manta',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.42,spec=.45)); OB['m']=[]
    for k in range(3): v,f,c=mantaMesh(0.,PH[k][2],PH[k][3]); OB['m'].append(b.mesh(f'M{k}',v,f,c,mm))
    r=np.load(D+'/snow.npy'); i=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float); F=[[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]; OB['n']=b.inst('N',[b.mesh('sn',i,F,np.ones((6,4)),b.mat('sn',lambda n:b.bsdf(n,(.75,.8,.78,1),.8)))],snow(fr[0]/24.),r[:,5],.0014+.0042*r[:,6]**3,np.zeros(len(r),int))
    u=np.linspace(0,np.pi,13); w=np.linspace(0,2*np.pi,20,endpoint=False); U,Wv=np.meshgrid(u,w,indexing='ij'); V=np.stack([np.sin(U)*np.cos(Wv),np.sin(U)*np.sin(Wv),np.cos(U)*.82],-1); P,s=bubbles(fr[0]/24.)
    def bub(n): fr_=n('ShaderNodeLayerWeight',{'Blend':.42}).outputs['Facing']; return n('ShaderNodeMixShader',{0:n.m('MULTIPLY_ADD',n.m('POWER',fr_,1.7),.93,.05),1:n('ShaderNodeBsdfTransparent'),2:n('ShaderNodeBsdfGlossy',{'Roughness':.04,'Color':(1,1,1,1)})})
    OB['b']=b.inst('B',[b.mesh('bb',V,b.gridf(20,13,False) if False else np.array([[a*20+c,a*20+(c+1)%20,(a+1)*20+(c+1)%20,(a+1)*20+c] for a in range(12) for c in range(20)]),None,b.mat('bb',bub,False))],P,0*s,np.maximum(s,1e-6),np.zeros(len(s),int)); frame(b,fr[0])
def frame(b,f):
    from mathutils import Matrix; t=f/24.; im=OB['im']; im.filepath=os.path.abspath(D+f'/ca_{f}.exr'); im.reload(); im.update_tag()
    def put(o,P,R=None,s=None,i=None):
        m=o.data; m.vertices.foreach_set('co',np.asarray(P,'f4').ravel())
        if R is not None: m.attributes['r'].data.foreach_set('vector',np.asarray(R,'f4').ravel())
        if s is not None: m.attributes['s'].data.foreach_set('vector',np.repeat(np.asarray(s,'f4')[:,None],3,1).ravel())
        if i is not None: m.attributes['i'].data.foreach_set('value',np.asarray(i,'int32'))
        m.update(); o.update_tag()
    q=school(f); put(OB['s'],q[:,:3],np.c_[0*q[:,3],q[:,3],q[:,4]],None,q[:,6].astype(int)); put(OB['n'],snow(t)); P,s=bubbles(t); put(OB['b'],P,None,np.maximum(s,1e-6))
    for k,o in enumerate(OB['m']):
        w,p0,amp,sz=PH[k]; g=1. if k else 1-.45*float(np.clip((t-11.4)/1.,0,1)*np.clip((14.8-t)/1.5,0,1)); v,_,_=mantaMesh(w*t+p0,amp*g,sz); p,R=pose(k,t); o.data.vertices.foreach_set('co',(v@R.T+p).astype('f4').ravel()); o.data.update(); o.update_tag()
def postfx(c,rgb,a,Z,p,R,tx,ty,t):
    import aqua, vol, cv2
    W=np.load(D+'/waves.npy') if not hasattr(c,'aw') else c.aw; c.aw=W; H,Ww=Z.shape; bg=cv2.GaussianBlur(aqua.surface(W,p,R,tx,ty,H,Ww,t,L,LA,B),(0,0),1.5*Ww/1920+.05); rgb=rgb+bg*(1-np.clip(a,0,1))[...,None]; f=int(round(t*24)); C=np.load(D+f'/ca_{f}.npy').mean(2); n=16; C=cv2.GaussianBlur(np.pad(C,n,'wrap'),(0,0),4.5)[n:-n,n:-n]; C=np.maximum(C-.35,0)**1.5; h,w=(H+1)//2,(Ww+1)//2; Zl=np.ascontiguousarray(Z[:h*2:2,:w*2:2]); lo=aqua.shafts(C.astype('f4'),p,R,tx,ty,Zl,t,L,B,42.,56,.0175,np.array([np.r_[pose(k,t)[0],pose(k,t)[1].T.ravel(),PH[k][3]] for k in range(3)])); v=cv2.GaussianBlur(vol.upsample(lo,Zl,Z),(0,0),1.6*Ww/1920+.05); return rgb+v[...,:3]
