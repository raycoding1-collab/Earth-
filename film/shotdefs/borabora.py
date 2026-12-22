"""Bora Bora: down from the trade-wind clouds, over the reef and into the lagoon."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','borabora'); SUN=(47.,98.); E0=20.
def cam(t):
    u=t/14.; p=S.cr([(-4300,-7700,1750),(-3500,-6500,1330),(-2650,-5400,900),(-1900,-4500,470),(-1450,-3900,120)],u)+S.drift(t,7,3); g=S.cr([(500,-300,120),(520,-300,60),(300,-900,20),(-300,-2000,0),(-1130,-3420,-60)],u); return p,S.look(p,g,-2.2*np.sin(t*.3)),27.
SHOT=dict(name='borabora',dur=14.,cam=cam,spp=36,near=1.,ex=.62)
def prep():
    import nm, terr, skyio, cv2
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('borabora',1.2,3.); hh=d.h; pk=np.clip((hh-230)/330,0,1); d.h=(np.maximum(hh,0)*(1+.34*pk)).astype('f4'); im=cv2.imread(terr.ROOT+'/data/borabora_s2.jpg')[:,:,::-1].astype('f4')/255; land=((im[...,2]<im[...,1]*1.05+.02)&(d.h>.7))|(d.h>14); land=nd.binary_opening(land,iterations=1); ld=nd.gaussian_filter((nd.distance_transform_edt(land)-nd.distance_transform_edt(~land)).astype('f4'),.8)*10
    x,y=terr.polar((800,-2600),-75,75,400,9500,2300,1500,1.); c=cam(8.)[0]; x,y=terr.polar(c[:2],-35,120,300,11500,2700,1900,1.); z=d.z(x,y); sl=d.slope(x,y); u,v=d.uv(x,y); l=nm.bicubic(ld[:,:,None],u,v)[:,0].reshape(x.shape); X,Y=x*1.,y*1.
    k=np.clip(sl*1.3-.35,0,1.1); rg=nm.ridged_a(X/190,Y/190,z/420,6,.55); z=z+k*(rg-.35)*48+nm.fbm_a(X/18,Y/18,X*0,5)*2.2*np.clip(l/40,0,1); z=np.where(l>0,np.maximum(z,np.minimum(l*.10,2.5)),np.maximum(-6,l*.12-.4)); n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/40,Y/40,z/40,6)
    s2=terr.img_at('borabora_s2.jpg',16000,x,y); s2=np.maximum(s2,0); s2=(s2*.45+s2.mean(-1,keepdims=True)*np.array([.52,.62,.30])*1.1*.55*1.3); rock=np.array([.10,.085,.07])*(1+.6*det[...,None]); a=np.clip((.60-nz)*6,0,1)[...,None]*np.clip((z-160)/160,0,1)[...,None]; col=s2*(1+.7*det[...,None])*(1-a)+rock*a; sand=np.clip(1-l/14,0,1)[...,None]*(z<5)[...,None]; col=col*(1-sand)+sand*np.array([.62,.55,.42]); terr.save(D+'/t',x,y,z,col,np.full(z.shape,-1.))
    r=np.random.RandomState(3); N=900000; px,py=r.uniform(-7800,7800,N),r.uniform(-7800,7800,N); zz=d.z(px,py); u,v=d.uv(px,py); l=nm.bicubic(ld[:,:,None],u,v)[:,0]; s=d.slope(px,py); c2=terr.img_at('borabora_s2.jpg',16000,px,py); ok=(l>10)&(s<1.5)&(c2.max(1)<.16); i=np.where(ok)[0][:240000]; print('trees',len(i)); pl=(zz[i]<14)&(r.rand(len(i))<.8)
    np.save(D+'/trees.npy',np.stack([px[i],py[i],np.maximum(zz[i],.8)-.3,r.rand(len(i))*6.28,r.uniform(.75,1.35,len(i))*np.where(pl,1.15,1.45),np.where(pl,r.randint(0,3,len(i)),r.randint(3,7,len(i)))],1).astype('f4'))
    # lagoon colour: satellite, de-hazed, gently boosted; saved with an ocean falloff
    a=np.where(im<.04045,im/12.92,((im+.055)/1.055)**2.4).astype('f4'); lu=a.mean(2,keepdims=True); a=np.maximum(lu+(a-lu)*.86,0)*np.array([.50,.60,.585],'f4')+np.array([.0,.004,.010],'f4'); m=nd.binary_dilation(land,iterations=2); idx=nd.distance_transform_edt(m,return_distances=False,return_indices=True); a=np.where(m[...,None],cv2.GaussianBlur(a[idx[0],idx[1]],(0,0),2),a); a=cv2.resize(a,(3200,3200),interpolation=cv2.INTER_CUBIC); skyio.wexr(D+'/lagoon.exr',np.maximum(a,0)); skyio.make(D,SUN,600.,1.2,E0)
def boats():
    """moored catamarans and sails: small, but they give the eye a scale"""
    import trees; m=trees.M(); r=np.random.RandomState(6)
    for x,y,k in ((-1750,-3500,1),(-1450,-3150,0),(-900,-3650,1),(-1050,-2900,0),(-350,-3250,1),(-2050,-2950,0),(-2300,-3650,1),(-650,-2350,0),(150,-3000,0)):
        a=r.rand()*6.28; c,s_=np.cos(a),np.sin(a); T=lambda q:np.stack([q[:,0]*c-q[:,1]*s_+x,q[:,0]*s_+q[:,1]*c+y,q[:,2]],1)
        for o in (-2.1,2.1):
            u=np.linspace(-1,1,9); w=.65*(1-np.abs(np.maximum(u,-.75))**2.4*.96); P=np.concatenate([np.stack([u*6.5,o+w,0*u+1.25],1),np.stack([u*6.5,o-w,0*u+1.25],1),np.stack([u*6.1,o+0*u,0*u-.4],1)]); f=[]
            for i in range(8): f+=[[i,i+1,i+10],[i,i+10,i+9],[i,i+18,i+19],[i,i+19,i+1],[i+9,i+10,i+19],[i+9,i+19,i+18]]
            m.add(T(P),f,[.8,.8,.78])
        b=np.array([[-3,-2.2,1.2],[2.4,-2.2,1.2],[2.4,2.2,1.2],[-3,2.2,1.2],[-2.6,-1.6,2.5],[1.2,-1.6,2.5],[1.2,1.6,2.5],[-2.6,1.6,2.5]]); m.add(T(b),[[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],[.62,.64,.66]); v,f=trees._tube([[.8,0,1.2],[.8,0,17]],[.13,.07],5); m.add(T(v),f,[.7,.7,.7])
        if k: q=np.array([[.6,0,3],[.6,0,16.6],[-5.6,.7,3.2],[-1.9,.55,10.2]]); m.add(T(q),[[0,3,1],[0,2,3]],[.9,.88,.84]); q=np.array([[6.2,0,1.6],[1.,0,14.6],[1.2,.8,3.2]]); m.add(T(q),[[0,2,1]],[.9,.88,.84])
    return m.out()
def build(b,fr):
    import json, trees, bpy; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/60e3,1500.,0.)],(.7,1.,1.6)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun']); im=bpy.data.images.load(D+'/lagoon.exr'); im.colorspace_settings.name='Non-Color'
    b.load_grid('T',D+'/t',b.mat('T',b.rocksnow(4.,.4))); T=np.load(D+'/trees.npy'); g=[trees.palm(i,12.) for i in range(3)]+[trees.crown(i+5,8.5,4.4,1700,(.052,.088,.022),.55) for i in range(4)]; b.plants('P',g,T[:,:3],T[:,3],T[:,4],b.leafmat('leaf',.25),T[:,5].astype(int)); v,f,c=boats(); b.mesh('boats',v,f,c,b.mat('boat',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.35)),False)
    def col(n,P):
        uv=n('ShaderNodeMapping',{'Vector':P,'Location':(.5,.5,0),'Scale':(1/16000,1/16000,1)}); t=n('ShaderNodeTexImage',{0:uv.outputs[0]},image=im,interpolation='Cubic',extension='EXTEND').outputs[0]; s=n('ShaderNodeSeparateColor',{0:t}); sh=n('ShaderNodeMapRange',{0:s.outputs[1],1:.10,2:.42}).outputs[0]
        a=n('ShaderNodeMapRange',{0:n.noise(P,.030,6,.62),1:.53,2:.66}).outputs[0]; ca=n('ShaderNodeTexVoronoi',{'Vector':n.vm('ADD',P,n.vm('SCALE',n.noise(P,.12,3,.5,out=1),scale=9.)),'Scale':.16},feature='SMOOTH_F1').outputs[0]; dk=n.m('MULTIPLY',n.m('MULTIPLY',a,.52),sh); c=n.mix(dk,t,(.035,.12,.10)); return n.mix(1.,c,n.mix(sh,(1,1,1),n.ramp(ca,[(.0,(.86,.9,.9)),(.5,(1,1,1)),(1.,(1.3,1.22,1.18))])),'MULTIPLY')
    b.water('L',col,[(.045,.30,.35),(.22,.075,.7),(.9,.02,1.3)],60000,0.,(0,0),.06,.9)
VOL=dict(cq=2,kind=2,z0=980.,z1=1750.,sig=.011,L=1750.,cov=.285,hole=(-4350.,-7780.,1780.,-2500.,-5220.,800.,430.),steps=70,Ld=420.,far=30000.,wind=(-16.,3.),haze=1/70e3,amb=.72,abot=.4,g=.6,sung=.56)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; return vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.28,.42,(2.2,1.6),31.)
