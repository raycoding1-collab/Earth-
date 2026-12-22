"""Moraine Lake, Valley of the Ten Peaks: gliding over the forest onto glacial turquoise."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','moraine'); SUN=(40.,92.); E0=20.; ZL=1887.
def cam(t):
    u=t/14.; p=S.cr([(1300,1600,2262),(1120,1270,2160),(925,925,2032),(760,610,1934)],u)+S.drift(t,3,1.6); g=S.cr([(-330,-1700,2010),(-340,-1750,2040),(-330,-1650,2055),(-300,-1500,2064)],u); return p,S.look(p,g,.8*np.sin(t*.35)),24.
SHOT=dict(name='moraine',dur=14.,cam=cam,spp=30,near=1.,ex=.54)
def prep():
    import nm, terr, skyio
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('moraine',1.0,3.); c=cam(5.)[0]
    lab,_=nd.label((np.abs(d.h-np.median(d.h[int((10000-400)/10)-3:int((10000-400)/10)+3,1060:1066]))<2.5)&(d.sl<.12)); l=lab[960,1063]; m=nd.binary_dilation(nd.binary_fill_holes(lab==l),iterations=1); zl=float(np.median(d.h[lab==l])); print('lake px',m.sum(),'level',zl); dist=nd.distance_transform_edt(~m)*10-nd.distance_transform_edt(m)*10; dist=nd.gaussian_filter(dist,1.).astype('float32')
    x,y=terr.polar(c[:2]+np.array([350,450]),150,285,60,14000,2500,2100,1.); z=d.z(x,y); sl=d.slope(x,y); u,v=d.uv(x,y); ds=nm.bicubic(dist[:,:,None],u,v)[:,0].reshape(x.shape); X,Y=x*1.,y*1.
    w=nm.fbm_a(X/500,Y/500,X*0,3)*60; k=np.clip(sl*1.25-.55,0,1.2)*np.clip((ds-10)/80,0,1); rg=nm.ridged_a((X+w)/260,(Y+w)/260,z/480,6,.55); z=z+k*(rg-.35)*62+nm.fbm_a(X/25,Y/25,X*0,5)*1.6*np.clip(ds/30,0,1)
    z=np.where(ds<8,np.minimum(z,zl-2.+ds*.25),np.maximum(z,zl+.3+np.clip(ds-8,0,30)*.05)); n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/60,Y/60,z/60,6); st=nm.fbm_a(X/600,Y/600,(z+.25*X+.1*Y)/21.,5)
    rock=np.array([.205,.185,.165])*(1+.42*st[...,None])*(1+.5*det[...,None]); scree=np.array([.27,.245,.215])*(1+.25*det[...,None]); a=np.clip((nz-.62)*6,0,1)[...,None]; col=rock*(1-a)+scree*a
    veg=np.clip((2330-z+det*160)/130,0,1)*np.clip((nz-.60)*6,0,1); col=col*(1-veg[...,None])+veg[...,None]*(np.array([.045,.055,.022])*(1+.6*det[...,None]))
    snow=np.clip((z-2380+det*320)/420,0,1)*np.clip((nz-.56+det*.28)*5,0,1)*np.clip(nm.fbm_a(X/420,Y/420,X*0+5,4)*2.4+.55+(z-2800)/700,0,1); snow=np.where(snow<.02,-.6,snow*.9); terr.save(D+'/t',x,y,z,col,snow)
    # forest: denser where the satellite shows dark green, none on water/cliffs
    r=np.random.RandomState(4); N=520000; a=np.radians(r.uniform(150,285,N)); q=np.where(r.rand(N)<.45,40+760*np.sqrt(r.rand(N)),40+4600*r.rand(N)**.75); px,py=c[0]+350+q*np.sin(a),c[1]+450+q*np.cos(a); zz=d.z(px,py); s=d.slope(px,py); u,v=d.uv(px,py); dd=nm.bicubic(dist[:,:,None],u,v)[:,0]; im=terr.img_at('moraine_s2.jpg',20000,px,py); lum=im.mean(1); den=nm.fbm_a(px/90,py/90,px*0+2,4)
    keep=(dd>16)&(s<1.0)&(zz<2290+den*170)&(lum<.055+.035*(den>0))&(den>-.42); 
    for k_ in range(1): 
        d2=np.hypot(px[:,None]-c[0],0)
    tb=cam(0.)[0]; path=np.array([cam(t)[0] for t in np.linspace(0,14,30)]); near=np.min(np.hypot(px[:,None]-path[None,:,0],py[:,None]-path[None,:,1]),1); top=zz+26; pz=path[np.argmin(np.hypot(px[:,None]-path[None,:,0],py[:,None]-path[None,:,1]),1),2]; keep&=~((near<22)&(top>pz-10)); i=np.where(keep)[0]; print('trees',len(i)); u,v=d.uv(px[i],py[i])
    np.save(D+'/trees.npy',np.stack([px[i],py[i],zz[i]-.6,r.rand(len(i))*6.28,r.uniform(.62,1.28,len(i))*np.clip(1.15-(zz[i]-1900)/900,.45,1.1)],1).astype('f4')); np.save(D+'/zl.npy',zl)
    skyio.make(D,SUN,2000.,1.1,E0); np.save(D+'/sh.npy',nd.gaussian_filter(d.shadow(nm.sun_dir(*SUN)),1.))
def build(b,fr):
    import json, trees; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/42e3,2500.,1900.)],(.7,1.,1.55)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun'])
    b.load_grid('T',D+'/t',b.mat('T',b.rocksnow(2.6,.55))); T=np.load(D+'/trees.npy'); b.plants('F',[trees.conifer(i,19.,1.) for i in range(6)],T[:,:3],T[:,3],T[:,4],b.leafmat('leaf',.18)); zl=float(np.load(D+'/zl.npy'))
    b.water('L',lambda n,P:n.ramp(n.noise(P,.004,3,.5),[(.3,(.004,.125,.165)),(.7,(.014,.225,.250))]),[(.35,.05,.5),(1.4,.012,1.1),(.05,.10,.2)],1600,zl,(300,100),.03,.55)
VOL=dict(kind=2,z0=3050.,z1=3750.,sig=.010,L=2600.,cov=.36,steps=56,Ld=450.,far=16000.,wind=(9.,-6.),haze=1/42e3,amb=.75,abot=.5,g=.6)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.30,.40,(2.4,1.4),11.)
