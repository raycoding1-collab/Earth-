"""Ama Dablam, Lhotse wall and Everest at first light, above a sea of cloud."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','everest'); AMA=np.array([-3340.,-7050.]); EVE=np.array([2950.,6990.])
SUN=(4.6,142.); E0=20.
def cam(t):
    u=.17+.83*t/15.; p=S.cr([(-11700,-12700,4950),(-11350,-11900,5480),(-10900,-11050,5900),(-10350,-10150,6150)],u)+S.drift(t,1,8); g=S.cr([(-4200,-5200,5450),(-3900,-4700,5900),(-3700,-4200,6150),(-3500,-3700,6250)],u)
    return p,S.look(p,g+np.array([0,0,60.+620.*(1-u)**2.2]),.6*np.sin(t*.3)),41.+4.*u
SHOT=dict(name='everest',dur=15.,cam=cam,spp=48,near=5.)
def stair(z,s,a,b): q=z/s; f=np.floor(q); r=np.clip((q-f-a)/(b-a),0,1); return s*(f+r*r*(3-2*r))
def prep():
    import nm, terr
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('everest',1.9,3.); c=cam(7.)[0]
    x,y=terr.polar(c[:2]-np.array([300,900]),4,100,500,34000,2700,2000,.9); z=d.z(x,y); sl=d.slope(x,y); X,Y=x*1.,y*1.
    w=nm.fbm_a(X/900,Y/900,X*0+3.1,4)*90; rg=nm.ridged_a((X+w)/420,(Y+w)/420,z/700,6,.55); fl=nm.ridged_a((X+w*.6)/130,(Y-w*.6)/130,z/900.,5,.55); k=np.clip(sl*1.1-.3,0,1.2)
    z=z+k*((rg-.35)*40)+np.clip(sl*1.3-1.05,0,1)*(fl-.4)*30; dip=.10*X-.12*Y; q=z+dip+w*.35; stp=stair(q,150.,.30,.74)*.55+stair(q+20,52.,.28,.80)*.45-dip-w*.35; nd_=1/np.sqrt(1+sl*sl); kk=np.clip(sl*1.4-.62,0,1)*np.clip(.55+1.2*nm.fbm_a(X/2600,Y/2600,X*0+3,3),.12,.9); z=z+(stp-z)*kk*.62+nm.fbm_a(X/60,Y/60,X*0,5)*3.
    n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/170,Y/170,z/170,5); st=nm.fbm_a(X/900,Y/900,(z+.12*X)/38.,5)
    gl=np.clip((.36-fl)*3.2,0,1)*np.clip(sl*1.3-1.05,0,1); big=nm.fbm_a(X/1500,Y/1500,X*0+8,4); snow=np.clip((nd_*.55+nz*.45-.565+det*.03+big*.20+gl*.13+np.clip((z-5600)/6000,-.35,.12))*4.0,0,1)*np.clip((z-4950-det*600)/500,0,1)
    rock=np.array([.098,.088,.082])*(1+.5*st[...,None])+np.clip(det,0,1)[...,None]*np.array([.05,.035,.02]); lowr=np.clip((5200-z)/900,0,1)[...,None]; rock=rock*(1-lowr)+lowr*np.array([.10,.085,.055])*(1+det[...,None]*.5); band=np.exp(-((z-8250-.08*X)/90)**2)[...,None]; rock=rock*(1-band*.6)+band*.6*np.array([.33,.25,.15])
    col=rock; terr.save(D+'/t',x,y,z,col,snow)
    sky(nm); np.save(D+'/sh.npy',nd.gaussian_filter(d.shadow(nm.sun_dir(*SUN)),1.))
def sky(nm):
    import skyio; skyio.make(D,SUN,5500.,1.15,E0)
def build(b,fr):
    import json; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/95e3,5000.,3000.)],(.7,1.,1.6)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun'])
    b.load_grid('T',D+'/t',b.mat('T',b.alpine(.40,1.,.10,ledge=.8)))
VOL=dict(cq=2,kind=0,amb=.62,sung=1.15,abot=.12,z0=3600.,z1=5250.,sig=.0065,L=5200.,steps=90,Ld=900.,ext=40000.,res=20.,far=30000.,wind=(14.,5.,0.),cov=.55,haze=1/95e3)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.42,.55,(3.,1.2),5.)
