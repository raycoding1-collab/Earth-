"""Grand Canyon: skimming the rim forest, then the ground falls away into late gold light."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','canyon'); SUN=(8.5,283.); E0=20.
def prog(t):
    """race over the forest, cross the rim on the downbeat (t=4.15 s), then ease into a glide"""
    x=np.linspace(0,max(t,1e-6),200); q=np.clip((x-3.4)/3.,0,1); r=.0640+(.0402-.0640)*q*q*(3-2*q); return .274+float(np.sum((r[1:]+r[:-1])*.5*np.diff(x)))
def cam(t):
    u=prog(t); p=S.cr([(-3800,-7750,2196),(-3400,-6720,2206),(-2980,-5650,2262),(-2520,-4450,2318)],u)+S.drift(t,5,2.); g=S.cr([(-1500,-1000,2120),(-900,500,1900),(-100,2200,1640),(300,3400,1560)],u); return p,S.look(p,g,-1.2*np.sin(t*.28)),25.
SHOT=dict(name='canyon',dur=15.,cam=cam,spp=32,near=1.,ex=.5,gain=(.93,1.,1.13))
def stair(z,s,a,b): q=z/s; f=np.floor(q); r=np.clip((q-f-a)/(b-a),0,1); return s*(f+r*r*(3-2*r))
def prep():
    import nm, terr, skyio
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('canyon',.7,2.); c=cam(0.)[0]
    x,y=terr.polar(c[:2]-np.array([110,230]),-36,82,45,24000,2700,3300,.93); z=d.z(x,y); sl=d.slope(x,y); X,Y=x*1.,y*1.
    w=nm.fbm_a(X/300,Y/300,X*0,4); k=np.clip(sl*1.5-.35,0,1); zz=z+w*14+.012*X; st=stair(zz,62.,.35,.75)*.55+stair(zz,17.,.3,.8)*.45-w*14-.012*X; z=z+(st-z)*k*.72
    rg=nm.ridged_a((X+w*30)/150,(Y-w*30)/150,z/600,6,.55); z=z+k*(rg-.4)*24+nm.fbm_a(X/22,Y/22,X*0,5)*1.1
    n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/45,Y/45,z/20,6); b1=nm.fbm_a(X/2500,Y/2500,(z+w*10+.012*X)/13.,5); b2=nm.fbm_a(X/3500,Y/3500,(z+.012*X)/70.+9,3); im=terr.img_at('canyon_s2.jpg',30000,x,y); im=np.maximum(im,0)
    lum=im.mean(-1,keepdims=True); im=np.maximum(lum+(im-lum)*1.22,0)*np.array([1.10,.97,.90])/(1+np.maximum(lum-.22,0)*2.2); gq=np.clip((im[...,1]/np.maximum(im[...,0],1e-3)-.76)/.14,0,1)*np.clip((2090-z)/60,0,1); im=im+(im.mean(-1,keepdims=True)*np.array([1.24,.98,.74])-im)*gq[...,None]*.85; steep=np.clip((.80-nz)*4,0,1)[...,None]
    layer=np.interp(z.ravel(),[700,900,1050,1150,1300,1460,1500,1660,1720,1960,2010,2120,2140,2400],[.35,.5,.75,.9,.8,1.,1.1,.95,.75,.85,1.5,1.55,1.05,1.2]).reshape(z.shape)[...,None]
    tint=np.stack([np.interp(z.ravel(),[700,1100,1300,1500,1750,1980,2030,2150],c_).reshape(z.shape) for c_ in ([.16,.25,.36,.42,.40,.36,.52,.50],[.115,.18,.23,.21,.17,.165,.41,.42],[.095,.13,.145,.12,.095,.10,.29,.32])],-1)
    col=im*(1-steep*.72)+tint*layer*steep*.72; col=col*(1+.55*b1[...,None]*steep+.25*b2[...,None])*(1+.35*det[...,None]); terr.save(D+'/t',x,y,z,col,np.full(z.shape,-1.))
    r=np.random.RandomState(2); N=900000; a=np.radians(r.uniform(-60,100,N)); q=np.where(r.rand(N)<.5,1+4200*np.sqrt(r.rand(N)),1+7000*r.rand(N)**.8); o=c[:2]-np.array([110,230]); px,py=o[0]+q*np.sin(a),o[1]+q*np.cos(a); zz=d.z(px,py); s=d.slope(px,py); den=nm.fbm_a(px/70,py/70,px*0+2,4); path=np.array([cam(t)[0] for t in np.linspace(0,15,40)]); dd=np.hypot(px[:,None]-path[None,:,0],py[:,None]-path[None,:,1]); j=dd.argmin(1); near=dd.min(1)
    keep=(s<.75)&(zz>1500)&(den>np.where(zz>1950,-.22,.22))&~((near<16)&(zz+9>path[j,2]-6)); i=np.where(keep)[0]; print('trees',len(i)); np.save(D+'/trees.npy',np.stack([px[i],py[i],zz[i]-.3,r.rand(len(i))*6.28,r.uniform(.5,1.25,len(i))*np.where(zz[i]>1950,1.,.45)],1).astype('f4'))
    skyio.make(D,SUN,2200.,1.9,E0); np.save(D+'/sh.npy',nd.gaussian_filter(d.shadow(nm.sun_dir(*SUN)),1.))
def strata(b):
    """sedimentary layering resolved per pixel: thin hard bands on cliffs, talus on the ledges"""
    def m(n):
        a=n('ShaderNodeVertexColor',layer_name='Col').outputs[0]; g=n('ShaderNodeNewGeometry'); P=g.outputs['Position']; nz=n('ShaderNodeSeparateXYZ',{0:g.outputs['Normal']}).outputs[2]; st=n('ShaderNodeMapRange',{0:nz,1:.86,2:.55}).outputs[0]
        L=n.noise(n.vm('MULTIPLY',P,(.0022,.0022,.16)),1.,7,.68); L2=n.noise(n.vm('MULTIPLY',P,(.0045,.0045,.62)),1.,4,.6); f=n.noise(P,.10,9,.70); v=n.noise(n.vm('MULTIPLY',P,(.11,.11,.012)),1.,5,.62)
        lay=n.ramp(L,[(.28,(.50,.42,.38)),(.42,(1.12,.98,.88)),(.50,(.72,.62,.58)),(.58,(1.25,1.18,1.08)),(.72,(.62,.50,.44))]); c=n.mix(st,a,n.mix(1.,a,lay,'MULTIPLY')); c=n.mix(1.,c,n.ramp(f,[(.30,(.55,.52,.50)),(.5,(1,1,1)),(.70,(1.45,1.4,1.32))]),'MULTIPLY'); c=n.mix(n.m('MULTIPLY',st,.6),c,n.mix(1.,c,n.ramp(v,[(.35,(.5,.46,.45)),(.6,(1.15,1.15,1.15))]),'MULTIPLY'))
        h=n.m('ADD',n.m('MULTIPLY',n.m('ADD',L,n.m('MULTIPLY',L2,n.m('MULTIPLY',f,.34))),n.m('MULTIPLY',st,13.)),n.m('ADD',n.m('MULTIPLY',f,5.),n.m('MULTIPLY',v,n.m('MULTIPLY',st,7.)))); bp=n('ShaderNodeBump',{'Height':h,'Distance':1.,'Strength':.9}); return b.bsdf(n,c,.92,bp.outputs[0],.15)
    return m
def build(b,fr):
    import json, trees; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/36e3,2200.,1500.)],(.72,1.,1.5)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun'])
    b.load_grid('T',D+'/t',b.mat('T',strata(b))); T=np.load(D+'/trees.npy'); g=[trees.crown(i,5.2,2.3,1500,(.060,.070,.030),.26,nb=8) for i in range(4)]+[trees.conifer(9,9.,.6)]; b.plants('J',g,T[:,:3],T[:,3],T[:,4],b.leafmat('leaf',.15))
VOL=dict(kind=2,z0=4300.,z1=5300.,sig=.006,L=4200.,cov=.33,steps=70,Ld=700.,far=60000.,wind=(12.,4.),haze=1/60e3,amb=.7,abot=.4,g=.65,sung=.62)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.42,.55,(2.6,1.2),21.)
