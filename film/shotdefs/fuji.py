"""Chureito pagoda, Mount Fuji and the week the cherry trees open."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','fuji'); SUN=(24.,118.); E0=20.; PG=np.array([3750.,6800.]); FJ=np.array([-2950.,-8800.])
_f=(FJ-PG)/np.linalg.norm(FJ-PG); _r=np.array([_f[1],-_f[0]])
def L(f,r,z): return np.array([*(PG+_f*f+_r*r),z])
ZP=float(np.load(D+'/zp.npy')) if os.path.exists(D+'/zp.npy') else 860.
def cam(t):
    u=t/15.; zp=float(np.load(D+'/zp.npy')); p=S.cr([L(-88,-17.,zp+8.),L(-80,-10.5,zp+13.5),L(-74,-3.,zp+18.5),L(-68,4.5,zp+22.)],u)+S.drift(t,25,.12); g=S.cr([L(0,-1.,zp+15.),L(0,4.5,zp+18.5),L(0,9.5,zp+19.8),L(0,13.5,zp+20.5)],u); return p,S.look(p,g,0),27.
SHOT=dict(name='fuji',dur=15.,cam=cam,spp=48,near=.15,ex=.60)
def pagoda():
    import trees; m=trees.M(); red=[.42,.040,.020]; white=[.78,.76,.70]; roof=[.075,.085,.095]; gold=[.75,.52,.16]; dark=[.05,.035,.03]
    def box(c,s,col): q=np.array([[i,j,k] for k in(-1,1) for j in(-1,1) for i in(-1,1)],float)*np.array(s)/2+c; m.add(q,[[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[1,5,4],[2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]],col)
    box((0,0,-1.6),(11.,11.,3.8),[.42,.40,.37]); box((0,0,.45),(9.6,9.6,.5),[.50,.48,.44]); z=.7
    for k in range(5):
        w=5.6*(1-.085*k); h=3.0-.16*k; e=w*.5+2.15-.12*k
        box((0,0,z+h*.5),(w,w,h),white); box((0,0,z+.10),(w+1.5,w+1.5,.16),red)
        for a in range(4):
            R=np.array([[0,-1],[1,0]]); R=np.linalg.matrix_power(R,a); P=lambda x,y:R@np.array([x,y])
            for i in range(4): c=P(-w/2+w*i/3,w/2+.02); box((*c,z+h*.5),(.30,.30,h),red)
            for zz,hh in ((.55,.16),(h-.25,.22),(h*.62,.12)): c=P(0,w/2+.03); s=(w,.16) if a%2==0 else (.16,w); box((*c,z+zz),(*s,hh),red)
            c=P(0,w/2+.05); s=(w/3-.4,.10) if a%2==0 else (.10,w/3-.4); box((*c,z+h*.42),(*s,h*.72),dark); 
            for i in range(-1,2,2): c=P(i*w/3,w/2+.05); s=(w/3-.55,.08) if a%2==0 else (.08,w/3-.55); box((*c,z+h*.44),(*s,h*.30),[.03,.10,.06])
            c=P(0,w/2+.68); s=(w+1.5,.07) if a%2==0 else (.07,w+1.5)
            for zz in (.42,.78): box((*c,z+zz),(*s,.08),red)
            for i in np.linspace(-w/2-.7,w/2+.7,9): c=P(i,w/2+.68); box((*c,z+.45),(.08,.08,.78),red)
        zt=z+h; ns=26; nr=12; s=np.linspace(-1,1,ns); q=np.linspace(0,1,nr); top=w*.5*(1-.085)*.86; zr=1.28 if k<4 else 2.35; topw=top if k<4 else .32
        for a in range(4):
            R=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),a); S_,Q=np.meshgrid(s,q); rad=e+(topw-e)*Q; x=S_*rad; y=rad; lift=.62*np.abs(S_)**3.2*(1-Q)**1.5; zz=zt-.28+zr*(Q**1.45)+lift; V=np.stack([R[0,0]*x+R[0,1]*y,R[1,0]*x+R[1,1]*y,zz],-1); i=np.arange(ns*nr).reshape(nr,ns); f=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); F=np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]); m.add(V,F,roof); U=V.copy(); U[...,2]-=.20+.05*(1-Q); m.add(U,F[:,::-1],red)
            E=np.concatenate([V[0],U[0]]); j=np.arange(ns-1); m.add(E,np.concatenate([np.stack([j,j+ns,j+1],1),np.stack([j+1,j+ns,j+ns+1],1)]),[.36,.05,.03])
            for i in range(26): xx=-e*.93+i*e*1.86/25; a0=R@np.array([xx,w/2+.1]); a1=R@np.array([xx*1.0,e*.95]); v,f=trees._tube([[*a0,zt+.10],[*a1,zt-.38+.55*abs(xx/e)**3.2]],[.055,.055],4); m.add(v,f,[.45,.055,.03])
        z=zt+(zr*.62 if k<4 else zr-.35)
    v,f=trees._tube([[0,0,z],[0,0,z+8.2]],[.13,.05],8); m.add(v,f,gold)
    for i in range(9): zz=z+1.3+i*.52; r=.62-.035*i; v,f=trees._tube([[0,0,zz-.05],[0,0,zz-.05],[0,0,zz+.05],[0,0,zz+.05]],[.1,r,r,.1],16); m.add(v,f,gold)
    for zz,r in ((z+.35,.6),(z+7.0,.26),(z+7.7,.2)): v,f=trees._tube([[0,0,zz-.25],[0,0,zz-.1],[0,0,zz+.12],[0,0,zz+.28]],[.05,r,r*.8,.02],14); m.add(v,f,gold)
    return m.out()
def sakura(seed,h=7.,n=9000):
    """forking branches that carry the blossom, so the cloud of petals has a skeleton inside it"""
    import trees; r=np.random.RandomState(seed); m=trees.M(); tips=[]
    def grow(p,d,l,rad,lv):
        q=[p]; 
        for i in range(4): d=d+r.randn(3)*.17+np.array([0,0,.05 if lv<2 else -.05]); d/=np.linalg.norm(d); q.append(q[-1]+d*l/4)
        v,f=trees._tube(q,np.linspace(rad,rad*.62,5),7 if lv<2 else 4); m.add(v,f,np.array([.060,.042,.036])*r.uniform(.8,1.2))
        if lv>=2: tips.extend([(q[i],q[i+1]) for i in range(4)])
        if lv<4:
            for _ in range(3 if lv<2 else 2+(r.rand()<.45)): a=r.randn(3); a-=a@d*d; a/=np.linalg.norm(a); s=r.uniform(.5,.95); e=d*np.cos(s)+a*np.sin(s); e[2]=e[2]*.75+.10; e/=np.linalg.norm(e); grow(q[-1] if r.rand()<.7 else q[3],e,l*r.uniform(.62,.86),rad*.60,lv+1)
    grow(np.array([0,0,-.4]),np.array([r.randn()*.12,r.randn()*.12,1.]),h*.30,h*.030,0); T=np.array(tips); k=r.randint(0,len(T),n); u=r.rand((n)) if False else r.rand(n); c=T[k,0]+(T[k,1]-T[k,0])*u[:,None]+r.randn(n,3)*.13
    d=r.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True); a=np.cross(d,[.1,.2,1.]); a/=np.linalg.norm(a,axis=1,keepdims=True); b=np.cross(d,a); s=.052*r.uniform(.8,1.45,n); V=[c-d*s[:,None]*.25]; an=np.arange(5)*2*np.pi/5+r.rand(n)[:,None]*6.28
    for i in range(5):
        for o,q in ((-.42,.86),(.42,.86)): V.append(c+(a*np.cos(an[:,i:i+1]+o)+b*np.sin(an[:,i:i+1]+o))*(s*q*1.25)[:,None]+d*(s*.20)[:,None])
    V=np.stack(V,1); i=np.arange(n)[:,None]*11; F=np.concatenate([i+[0,1+2*j,2+2*j] for j in range(5)]); g=r.uniform(.78,1.08,(n,1)); C=np.stack([np.array([.80,.40,.50])*g]+[np.array([.90,.66,.73])*g]*10,1).reshape(-1,3); m.add(V.reshape(-1,3),F,C); return m.out()
def prep():
    import nm, terr, skyio
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('fuji',.5,2.); zp=float(d.z(np.array([PG[0]]),np.array([PG[1]]))[0]); np.save(D+'/zp.npy',zp); az=np.degrees(np.arctan2(*_f)); o=PG-_f*125; x,y=terr.polar(o,az-52,az+52,12,33000,2500,2300,1.); z=d.z(x,y); sl=d.slope(x,y); X,Y=x*1.,y*1.; print('pagoda z',zp,'az',az)
    rd=np.hypot(x-PG[0],y-PG[1]); pad=np.clip((34-rd)/22,0,1); z=z*(1-pad)+pad*np.minimum(zp,z+30); ff=(x-PG[0])*_f[0]+(y-PG[1])*_f[1]; z=np.where((ff>14)&(ff<900),z-np.clip((ff-14)*.20,0,26)*np.clip((900-ff)/500,0,1),z); lat=np.abs((x-PG[0])*_r[0]+(y-PG[1])*_r[1]); cap=zp+np.clip(-ff-16,0,400)*.085+np.clip(lat-55,0,300)*.35; z=np.where(ff<14,np.minimum(z,cap),z); z=np.where((ff<14)&(ff>-150)&(lat<90),np.maximum(z,zp-3-np.clip(lat-40,0,90)*.3),z)
    k=np.clip(sl*1.3-.2,0,1); hi=np.clip((z-1500)/900,0,1); rg=nm.ridged_a(X/420,Y/420,z/1200,6,.55); z=z+(k*(rg-.35)*55*(.35+.65*hi))+nm.fbm_a(X/30,Y/30,X*0,5)*1.0*np.clip((rd-30)/60,0,1); n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/220,Y/220,z/220,6)
    s2=np.maximum(terr.img_at('fuji_s2.jpg',44000,x,y),0); cl=np.clip((s2.min(-1)-.42)*8,0,1)[...,None]*(z<2300)[...,None]; s2=s2*(1-cl)+cl*np.array([.055,.075,.035]); s2=s2*.5*np.array([.95,1.,.85])+s2.mean(-1,keepdims=True)*.5*np.array([.98,1.12,.62]); fr=np.hypot(x-FJ[0],y-FJ[1]); vol=np.clip((z-1900)/500,0,1)[...,None]; rock=np.array([.105,.070,.058])*(1+.5*det[...,None]); col=s2*(1-vol)+rock*vol; col=np.where((z<1900)[...,None],np.minimum(col,.42),col)*(1+.25*det[...,None]); a=np.arctan2(y-FJ[1],x-FJ[0]); rib=nm.fbm_a(np.cos(a)*9,np.sin(a)*9,fr/6000,5,.6); snow=np.clip((z-2330+rib*900+det*160)/420,0,1); snow=np.where(z<1800,-1.,np.where(snow<.02,-.6,snow)); gd=np.clip((120-rd)/40,0,1)[...,None]; pk=np.clip(nm.fbm_a(X/3.,Y/3.,X*0+4,5)*2.6+.1,0,1)[...,None]; ly=np.array([.075,.092,.036])*(1+.8*nm.fbm_a(X/1.2,Y/1.2,X*0,4)[...,None])*(1-pk*.6)+pk*.6*np.array([.62,.42,.46]); col=col*(1-gd)+ly*gd; terr.save(D+'/t',x,y,z,np.maximum(col,.004),snow)
    from scipy.spatial import cKDTree; near=rd<1500; T=cKDTree(np.stack([x[near],y[near]],1)); zz=z[near]; r=np.random.RandomState(6); Z=lambda q:zz[T.query(q)[1]]; path=np.array([cam(t)[0] for t in np.linspace(0,15,40)])
    def scatter(n,f0,f1,r0,r1,gap,cl_): 
        P=[]
        for _ in range(n*40):
            f,s=r.uniform(f0,f1),r.uniform(r0,r1); q=PG+_f*f+_r*s
            if np.hypot(f,s)<11 or np.hypot(path[:,0]-q[0],path[:,1]-q[1]).min()<cl_ : continue
            if P and np.min(np.hypot(*(np.array(P)[:,:2]-q).T))<gap: continue
            P.append([*q,0]); 
            if len(P)>=n: break
        P=np.array(P); P[:,2]=Z(P[:,:2]); return P
    A=scatter(120,-80,26,-50,50,4.4,6.4); C1=np.array([cam(t)[0] for t in (0,5,10,15)]); low=np.array([[*(PG+_f*f+_r*s),0] for f,s in ((-74,-29),(-62,-25),(-55,11),(-46,-18),(-42,16),(-68,6.5),(-30,-11),(-28,12.5))]); low[:,2]=Z(low[:,:2]); A=np.concatenate([A,low]); q=np.c_[A,r.rand(len(A))*6.28,r.uniform(.75,1.25,len(A)),r.randint(0,5,len(A))]; dd=np.hypot(A[:,None,0]-path[None,:,0],A[:,None,1]-path[None,:,1]); j=dd.argmin(1); hmax=path[j,2]-A[:,2]; close=dd.min(1)<13; q[:,4]=np.where(close,np.minimum(q[:,4],np.maximum(hmax-2.2,2.5)/8.2),q[:,4]); np.save(D+'/sak.npy',q.astype('f4'))
    n=60000; f=20+1500*r.rand(n)**1.1; s=r.uniform(-1,1,n)*(60+f*.95); g=PG+_f*f[:,None]+_r*s[:,None]; hz=Z(g); c2=terr.img_at('fuji_s2.jpg',44000,g[:,0],g[:,1]); ok=(c2.max(1)<.16)|(f<130); g,hz=g[ok],hz[ok]; m=len(g); np.save(D+'/for.npy',np.c_[g,hz-.4,r.rand(m)*6.28,r.uniform(.7,1.3,m),np.where(r.rand(m)<.13,8,r.randint(0,8,m))].astype('f4')); print('sakura',len(q),'forest',m)
    n=120000; f=170+6500*r.rand(n)**1.25; s=r.uniform(-1,1,n)*(90+f*.85); g=PG+_f*f[:,None]+_r*s[:,None]; c2=terr.img_at('fuji_s2.jpg',44000,g[:,0],g[:,1]); sat=(c2.max(1)-c2.min(1))/(c2.max(1)+1e-3); hz=d.z(g[:,0],g[:,1]); ok=(c2.max(1)>.13)&(r.rand(n)<.8)&(sat<.52)&(d.slope(g[:,0],g[:,1])<.16)&(hz<zp+60); g=np.round(g[ok]/np.array([15.,17.]))*np.array([15.,17.])+r.uniform(-2.,2.,(ok.sum(),2)); hz=hz[ok]; ff=(g-PG)@_f; hz=hz-np.where(ff<900,np.clip((ff-14)*.20,0,26)*np.clip((900-ff)/500,0,1),0); m=len(g); np.save(D+'/town.npy',np.c_[g,hz-.6,np.round(r.rand(m)*3.3)*1.571+.35+r.randn(m)*.06,r.uniform(.75,1.35,m),r.randint(0,9,m)].astype('f4')); print('houses',m)
    N=1500; np.save(D+'/pet.npy',np.c_[r.uniform(-30,30,N),r.uniform(-26,26,N),r.uniform(-14,16,N),r.rand(N,3)*6.28,r.uniform(.6,1.3,N)].astype('f4')); skyio.make(D,SUN,900.,1.5,E0)
def house(k):
    import trees; m=trees.M(); r=np.random.RandomState(k); l,b,h,g=r.uniform(4,6.5),r.uniform(3.4,4.8),r.uniform(3.2,6.2),r.uniform(1.2,2.); w=np.array([[.44,.42,.38],[.50,.49,.46],[.33,.28,.22],[.38,.39,.40]][k%4]); rf=np.array([[.085,.095,.12],[.16,.075,.055],[.10,.10,.105],[.07,.11,.17],[.20,.19,.18]][k%5]); e=.5
    V=np.array([[-l,-b,0],[l,-b,0],[l,b,0],[-l,b,0],[-l,-b,h],[l,-b,h],[l,b,h],[-l,b,h],[-l,0,h+g],[l,0,h+g]]); m.add(V,[[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[3,0,4],[3,4,7],[5,6,9],[7,4,8]],w); V=np.array([[-l-e,-b-e,h-.3],[l+e,-b-e,h-.3],[l+e,0,h+g+.12],[-l-e,0,h+g+.12],[l+e,b+e,h-.3],[-l-e,b+e,h-.3]]); m.add(V,[[0,1,2],[0,2,3],[3,2,4],[3,4,5]],rf)
    for sd in(-1,1):
        for x in np.linspace(-l*.65,l*.65,3):
            for z in ((1.,) if h<4.4 else (1.,3.7)): y=sd*(b+.04); V=np.array([[x-.7,y,z],[x+.7,y,z],[x+.7,y,z+1.3],[x-.7,y,z+1.3]]); m.add(V,[[0,1,2],[0,2,3]],[.04,.05,.065])
    return m.out()
def petals(t):
    q=np.load(D+'/pet.npy'); c=np.array(cam(7.)[0]); a=q[:,0]+1.5*t+.7*np.sin(t*1.1+q[:,3]); b=(q[:,1]+1.9*t+.9*np.sin(t*.9+q[:,4])+26)%52-26; z=(q[:,2]-.62*t+.35*np.sin(t*1.7+q[:,5])+14)%30-14; a=(a+30)%60-30; P=np.c_[c[0]+_f[0]*a+_r[0]*b,c[1]+_f[1]*a+_r[1]*b,c[2]+z]; R=np.c_[q[:,3]+t*(1.5+q[:,6]),q[:,4]+t*(2.2-q[:,6]),q[:,5]+t]; return P,R
def build(b,fr):
    import json, trees; J=json.load(open(D+'/sky.json')); zp=float(np.load(D+'/zp.npy')); b.set_fog(D+'/haze.exr',[(1/38e3,1300.,800.),(1/9.5e3,140.,780.)],(.78,1.,1.4)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun']); b.load_grid('T',D+'/t',b.mat('T',b.rocksnow(1.6,.5)))
    v,f,c=pagoda(); o=b.mesh('Pagoda',v,f,c,b.mat('Pag',lambda n:b.bsdf(n,n.mix(1.,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],n.ramp(n.noise(n('ShaderNodeNewGeometry').outputs['Position'],2.2,6,.65),[(.3,(.72,.70,.68)),(.7,(1.15,1.15,1.15))]),'MULTIPLY'),.55,spec=.4)),False); o.location=(*PG,zp+1.6); o.rotation_euler=(0,0,np.arctan2(_f[1],_f[0])+np.radians(24)); q=np.load(D+'/sak.npy'); b.plants('S',[sakura(i+3,8.,8500) for i in range(5)],q[:,:3],q[:,3],q[:,4],b.leafmat('sak',.42,(1.05,1.,1.02)),q[:,5].astype(int)); q=np.load(D+'/for.npy'); b.plants('F',[trees.conifer(i+40,14.,1.) for i in range(4)]+[trees.crown(i+50,9.,4.,8000,(.055,.088,.024),.205,nb=13) for i in range(4)]+[trees.crown(77,8.,4.,15000,(.75,.48,.55),.145,nb=15)],q[:,:3],q[:,3],q[:,4],b.leafmat('leaf',.3),q[:,5].astype(int))
    q=np.load(D+'/town.npy'); b.plants('H',[house(i) for i in range(9)],q[:,:3],q[:,3],q[:,4],b.mat('hs',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.6)),q[:,5].astype(int))
    u=np.linspace(0,2*np.pi,7)[:-1]; pv=np.array([[np.cos(a)*.014*(1.25 if i==0 else 1),np.sin(a)*.010,.003*np.cos(2*a)] for i,a in enumerate(u)]); P,R=petals(0.); global PET; PET=b.inst('Pet',[b.mesh('pt',pv,[[0,1,2],[0,2,3],[0,3,4],[0,4,5]],np.tile([.92,.68,.75,1],(6,1)),b.leafmat('pt',.4))],P,R[:,2],np.load(D+'/pet.npy')[:,6],np.zeros(len(P),int),R[:,:2])
def frame(b,f):
    P,R=petals(f/24.); m=PET.data; m.vertices.foreach_set('co',P.astype('f4').ravel()); m.attributes['r'].data.foreach_set('vector',R.astype('f4').ravel()); m.update(); PET.update_tag()
VOL=dict(kind=2,z0=5600.,z1=6700.,sig=.0045,L=4300.,cov=.225,steps=70,Ld=420.,far=42000.,wind=(10.,-4.),haze=1/45e3,amb=.8,abot=.5,g=.6,sung=.7)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.32,.44,(2.8,1.1),71.)
