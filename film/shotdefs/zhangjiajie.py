"""Zhangjiajie: drifting between quartz-sandstone pillars as the morning mist burns gold."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','zhangjiajie'); SUN=(17.,72.); E0=20.
def cam(t):
    u=t/15.; p=S.cr([(-20,-350,150),(4,-248,166),(-6,-138,186),(-16,-24,212)],u)+S.drift(t,21,.7); g=S.cr([(24,60,118),(34,160,124),(26,330,136),(36,560,146)],u); return p,S.look(p,g,1.2*np.sin(t*.33)),25.
SHOT=dict(name='zhangjiajie',dur=15.,cam=cam,spp=40,near=.5,ex=.66,gain=(1.02,1.,.97))
def layout():
    r=np.random.RandomState(12); path=np.array([cam(t)[0] for t in np.linspace(0,15,40)]); H=[(-58,-215,13,176),(-84,-150,17,205),(58,-140,14,188),(96,-95,18,214),(-66,-62,12,190),(47,-28,11,178),(-112,-20,20,236),(74,42,15,206),(-24,96,12,184),(28,150,17,214),(-78,132,16,222),(-52,230,14,205),(98,190,19,238),(66,300,14,216),(-10,330,18,236),(148,90,17,205),(-150,90,19,214),(-128,250,20,240)]; P=[np.array(h,float) for h in H]
    for _ in range(9000):
        a=r.uniform(-75,75); d=r.uniform(120,2300)**1.; x,y=d*np.sin(np.radians(a)),-250+d*np.cos(np.radians(a)); R=r.uniform(8,24)*(1.35 if d>900 else 1.); h=r.uniform(105,235)*(1+.12*r.randn())*(1+min(d/6000,.25))
        if any(np.hypot(x-q[0],y-q[1])<(R+q[2])*1.15+9 for q in P): continue
        if np.hypot(path[:,0]-x,path[:,1]-y).min()<R*1.5+22: continue
        P.append(np.array([x,y,R,h]));
        if len(P)>=210: break
    return P
def pillar(nm,x0,y0,R,h,seed,na,nz):
    th=np.linspace(0,2*np.pi,na,endpoint=False); v=np.linspace(0,1,nz); vv=np.where(v<.93,v/.93,1.); cap=np.clip((v-.93)/.07,0,1); T,Z=np.meshgrid(th,vv*h); C=np.meshgrid(th,cap)[1]; c,s=np.cos(T),np.sin(T); se=np.full(T.shape,seed*3.17)
    lob=nm.fbm_a(c*1.5+seed,s*1.5,se*0+Z/260.,3); sq=(np.abs(c)**5+np.abs(s)**5)**(-1/5.); lean=nm.fbm_a(Z*0+seed,Z/190.,se,2)*.30
    X=c*R*8/8; Y=s*R; w=nm.fbm_a(X/16,Y/16,Z/40+seed,3); fis=nm.ridged_a((X+w*5)/15+seed,(Y+w*5)/15,Z/170.,4,.5); led=nm.fbm_a(Z*0+seed,X/130+Y/130,(Z+w*1.1)/9.5,5,.62); led2=nm.fbm_a(X/90+seed,Y/90,(Z+w*1.5)/2.6,3); f=nm.fbm_a(X/5+seed,Y/5,Z/6.,5,.55); bul=nm.fbm_a(X/60+seed,Y/60,Z/55.,3)
    q=vv[:,None]; rs=np.random.RandomState(int(seed*77)); tap=1.42-rs.uniform(.45,.85)*q+.5*np.exp(-q*6)+rs.uniform(-.05,.28)*np.exp(-((q-rs.uniform(.6,.9))/.13)**2)-rs.uniform(0,.22)*np.exp(-((q-rs.uniform(.35,.7))/.10)**2); r=R*(1+.52*lob+.34*bul)*(.72+.28*sq)*tap-np.clip(fis-.42,0,1)*R*.52+led*2.1+led2*.75+f*.95; r=np.maximum(r,2.); k=np.sqrt(np.clip(1-C**2,0,1)); r=r*k; dome=C*(6+R*.30)+nm.fbm_a(X/11*k,Y/11*k,Z*0+seed,3)*R*.55*np.clip(q*3-1.9,0,1)
    asp=rs.uniform(1.,1.55); ph=rs.uniform(0,3.14); ex=r*np.cos(T)*asp; ey=r*np.sin(T)/asp**.6; px=x0+ex*np.cos(ph)-ey*np.sin(ph)+lean*R*q*1.6; py=y0+ex*np.sin(ph)+ey*np.cos(ph)+lean*R*q*1.; pz=Z+dome+led*.5; V=np.stack([px,py,pz],-1); a=np.gradient(V,axis=0); b=np.roll(V,-1,1)-np.roll(V,1,1); n=np.cross(b,a); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
    st=nm.fbm_a(X/150+seed,Y/150,(Z+w*2)/4.4,5,.62); run=nm.fbm_a(c*R/3.2+seed,s*R/3.2,Z/75.,5,.6); base=np.array([.36,.275,.205])*(1+.34*st[...,None]+.22*f[...,None]); pink=np.clip(bul*1.5+.3,0,1)[...,None]; base=base*(1-pink*.45)+pink*.45*np.array([.40,.25,.19]); dark=np.clip(run*2.1-.05,0,1)[...,None]; base=base*(1-.58*dark)+.58*dark*np.array([.095,.082,.070]); g=np.clip((n[...,2]-.22+f*.25)*3.2,0,1)[...,None]; col=base*(1-g)+g*np.array([.040,.062,.020])*(1+f[...,None]*.6)
    return V,n,col
def prep():
    import nm, skyio
    os.makedirs(D,exist_ok=True); P=layout(); r=np.random.RandomState(3); Vs,Cs,Fs,T=[],[],[],[]; off=0
    for i,(x,y,R,h) in enumerate(P):
        d=min(np.hypot(x-c[0],y-c[1]) for c in (cam(0)[0],cam(7)[0],cam(15)[0])); q=float(np.clip(85/max(d,45),.10,1.)); na,nz=int(max(520*q*R/14,48)),int(1500*q); V,n,c=pillar(nm,x,y,R,h,i+1.,na,nz); idx=np.arange(na*nz,dtype='i4').reshape(nz,na); j=np.roll(idx,-1,1); Fs.append(np.stack([idx[:-1],j[:-1],j[1:],idx[1:]],-1).reshape(-1,4)+off); off+=na*nz; Vs.append(V.reshape(-1,3).astype('f4')); Cs.append(c.reshape(-1,3).astype('f4'))
        # plants: thick on the crown, clinging to ledges, none on sheer rock
        a=np.linalg.norm(np.cross(np.roll(V,-1,1)-V,np.gradient(V,axis=0)),axis=-1).ravel(); nzv=n[...,2].ravel(); z=V[...,2].ravel(); top=z>h*.985; w=a*np.where(top,1.*np.clip(nzv*2,0,1),np.clip((nzv-.30)*3.,0,1)*1.0+.013); m=int(min(w.sum()/(4.2 if d<500 else 8.),1700)); k=r.choice(len(w),m,p=w/w.sum()); p=V.reshape(-1,3)[k]; tp=top[k]; T.append(np.stack([p[:,0],p[:,1],p[:,2]-.35,r.rand(m)*6.28,r.uniform(.45,1.1,m)*np.where(tp,1.15,np.where(nzv[k]>.33,.62,.40)),np.where(r.rand(m)<np.where(tp,.62,.35),r.randint(0,4,m),r.randint(4,8,m))],1))
    np.savez(D+'/p.npz',v=np.concatenate(Vs),c=np.concatenate(Cs),f=np.concatenate(Fs)); gx,gy=np.meshgrid(np.linspace(-1500,1500,700),np.linspace(-420,2300,700)); gz=nm.fbm_a(gx/210,gy/210,gx*0,5)*34+6; 
    for x,y,R,h in P: gz=np.maximum(gz,(R*3.0-np.hypot(gx-x,gy-y))*.62+4)
    np.save(D+'/g.npy',np.stack([gx,gy,gz],-1).astype('f4')); n=70000; i,j=r.randint(0,700,n),(700*r.rand(n)**1.5).astype(int); q=np.stack([gx[j,i],gy[j,i],gz[j,i]],1)+np.c_[r.uniform(-2,2,(n,2)),np.zeros(n)]; T.append(np.c_[q-[0,0,.5],r.rand(n)*6.28,r.uniform(.8,1.7,n),r.randint(0,8,n)]); T=np.concatenate(T).astype('f4'); np.save(D+'/trees.npy',T); print('pillars',len(P),'plants',len(T),'quads',sum(len(f) for f in Fs)); skyio.make(D,SUN,900.,2.6,E0)
def build(b,fr):
    import json, trees; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/3600.,260.,60.),(1/520.,24.,14.)],(.88,1.,1.13)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun']); q=np.load(D+'/p.npz')
    def rock(n):
        a=n('ShaderNodeVertexColor',layer_name='Col').outputs[0]; P=n('ShaderNodeNewGeometry').outputs['Position']; f=n.noise(P,.55,9,.68); l=n.noise(n.vm('MULTIPLY',P,(.05,.05,1.3)),1.,6,.66); c=n.mix(1.,a,n.ramp(f,[(.3,(.52,.50,.48)),(.5,(1,1,1)),(.7,(1.5,1.45,1.38))]),'MULTIPLY'); c=n.mix(1.,c,n.ramp(l,[(.34,(.55,.50,.47)),(.48,(1.05,1.04,1.02)),(.66,(1.22,1.18,1.12))]),'MULTIPLY'); bp=n('ShaderNodeBump',{'Height':n.m('MULTIPLY_ADD',l,.85,n.m('MULTIPLY',f,1.15)),'Distance':1.1,'Strength':.85}); return b.bsdf(n,c,.9,bp.outputs[0],.2)
    c=np.ones((len(q['c']),4),'f4'); c[:,:3]=q['c']; b.mesh('P',q['v'],q['f'],c,b.mat('R',rock)); g=np.load(D+'/g.npy'); b.mesh('G',g,b.gridf(700,700),None,b.mat('G',lambda n:b.bsdf(n,(.035,.05,.018,1),.95)))
    T=np.load(D+'/trees.npy'); b.plants('F',[trees.conifer(i+20,10.,.62) for i in range(4)]+[trees.crown(i+30,6.6,2.9,1900,(.052,.078,.022),.34,flat=.62) for i in range(4)],T[:,:3],T[:,3],T[:,4],b.leafmat('leaf',.30),T[:,5].astype(int))
VOL=[dict(cq=1,kind=1,z0=-5.,z1=118.,sig=.0062,L=330.,cov=.56,steps=80,Ld=130.,far=3200.,wind=(-3.2,1.4),haze=1/3500.,amb=.75,abot=.4,g=.72,sung=.42)]
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.40,.48,(2.4,1.3),61.)
