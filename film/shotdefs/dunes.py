"""Sahara, last light: over knife-edge crests to a caravan, sinking until the sun goes behind the sand."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','dunes'); SUN=(5.4,263.); E0=20.
import math
def cam(t):
    u=t/15.; p=S.cr(PATH,u)+S.drift(t,13,.5); g=S.cr(AIM,u); return p,S.look(p,g,1.*np.sin(t*.3)),30.
PATH=[(365,-690,112),(330,-440,90),(255,-200,76),(140,-28,60)]; AIM=[(330,150,20),(120,120,24),(-150,40,36),(-300,4,57)]
SHOT=dict(name='dunes',dur=15.,cam=cam,spp=48,near=.3,ex=.44,gain=(1.03,.99,.97))
def height(x,y):
    """barchanoid ridges: gentle windward face, 32-degree slip face, sinuous crests"""
    import nm
    def layer(x,y,ang,lam,amp,warp,seed,fall):
        c,s=np.cos(ang),np.sin(ang); a,b=x*c+y*s,-x*s+y*c; w=nm.fbm_a(a/lam*.35+seed,b/lam*.42,a*0+seed,3)*warp+nm.fbm_a(a/lam*1.1+seed,b/lam*1.2,a*0+seed+4,2)*warp*.18; q=(a+w)/lam; i=np.floor(q); f=q-i; m=.55+.45*np.clip(nm.fbm_a(b/lam*.55+i*7.3,i*3.1+seed,a*0,3)*1.6+.4,0,1); r=1-fall; up=f/r; up=up*up*(3-2*up)*.55+up**1.5*.45; dn=(1-f)/fall; h=np.where(f<r,up,np.clip(dn,0,1)**1.12); return amp*h*m,f
    h1,f=layer(x,y,.10,330.,46.,150.,1.7,.25); h2,_=layer(x,y,-.35,96.,7.5,36.,5.2,.24); big=nm.fbm_a(x/1500,y/1500,x*0+3,3)*34; return h1+h2*np.clip(1.15-f*1.1,0,1)+big+nm.fbm_a(x/40,y/40,x*0,3)*.7
def hp(x,y): return height(np.atleast_1d(np.asarray(x,float)),np.atleast_1d(np.asarray(y,float)))
def camel(r,load=True):
    import trees; m=trees.M(); col=np.array([.20,.125,.07])*r.uniform(.8,1.15); E=lambda P,R,n=10:trees._tube(P,R,n)
    m.add(*E([[-.95,0,1.62],[-.8,0,1.66],[-.35,0,1.70],[.15,0,1.68],[.6,0,1.70],[.85,0,1.72]],[.08,.30,.42,.44,.36,.14]),col); m.add(*E([[-.05,0,1.7],[-.02,0,2.15],[0,0,2.42]],[.42,.30,.05]),col)
    m.add(*E([[.75,0,1.72],[1.12,0,1.60],[1.42,0,1.78],[1.58,0,2.15],[1.66,0,2.42]],[.24,.17,.13,.11,.10]),col); m.add(*E([[1.55,0,2.46],[1.78,0,2.45],[2.08,0,2.33],[2.14,0,2.30]],[.09,.13,.085,.03]),col); m.add(*E([[-.92,0,1.7],[-1.08,0,1.35],[-1.08,0,1.05]],[.05,.035,.05],5),col)
    if load:
        c=[np.array(q) for q in ([.30,.05,.035],[.06,.10,.17],[.36,.25,.10])][r.randint(3)]
        for s in (-1,1): m.add(*E([[-.45,s*.50,1.50],[-.4,s*.58,1.52],[.35,s*.58,1.52],[.4,s*.50,1.5]],[.05,.30,.30,.05],8),c)
        m.add(*E([[-.5,0,2.02],[-.45,0,2.1],[.42,0,2.1],[.5,0,2.02]],[.05,.42,.42,.05],8),c*.8)
    return m.out(),col
def person(r):
    import trees; m=trees.M(); c=np.array([.05,.09,.17]) if r.rand()<.6 else np.array([.55,.50,.42]); m.add(*trees._tube([[0,0,.08],[0,0,.75],[0,0,1.28],[0,0,1.46]],[.27,.23,.21,.07],9),c); m.add(*trees._tube([[0,0,1.45],[0,0,1.58],[0,0,1.72],[0,0,1.78]],[.08,.135,.13,.04],8),[.50,.46,.38]); m.add(*trees._tube([[0,-.27,1.35],[.12,-.30,1.05],[.28,-.25,.95]],[.07,.06,.04],6),c); return m.out()
def prep():
    import nm, terr, skyio
    os.makedirs(D,exist_ok=True); x,y=terr.polar((PATH[0][0]+25,PATH[0][1]-10),225,402,3,9000,3100,3300,1.); z=height(x,y); n=terr.normals(x,y,z); d=nm.fbm_a(x/9,y/9,x*0,5); b=nm.fbm_a(x/700,y/700,x*0+9,3); col=np.array([.60,.335,.150])*(1+.10*d[...,None]+.16*b[...,None]); st=np.clip((n[...,2]-.86)*8,0,1); terr.save(D+'/t',x,y,z,col,st)
    # caravan route: follow the crest line crossing the frame
    yy=np.linspace(-95,150,140); xs=np.linspace(-150,20,400); X,Y=np.meshgrid(xs,yy); Z=height(X,Y); k=Z.argmax(1); import scipy.ndimage as nd; cx=nd.gaussian_filter1d(xs[k],5.); cz=height(cx,yy); np.save(D+'/route.npy',np.stack([cx,yy,cz],1)); print('crest',np.round(np.stack([cx,yy,cz],1)[::20],1).tolist()); P=np.array([cam(t)[0] for t in np.linspace(0,15,16)]); print('clear',np.round(P[:,2]-hp(P[:,0],P[:,1]),1).tolist()); skyio.make(D,SUN,300.,2.0,E0,lambda a:a*np.array([1.16,.93,.96],'f4'))
def build(b,fr):
    import json, trees, bpy, random; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/16e3,500.,0.),(1/2600.,16.,4.)],(.8,1.,1.25)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun'])
    def m(n):
        a=n('ShaderNodeVertexColor',layer_name='Col'); P=n('ShaderNodeNewGeometry').outputs['Position']; cd=n('ShaderNodeCameraData').outputs['View Distance']; w=n.vm('ADD',P,n.vm('SCALE',n.noise(P,.35,2,.5,out=1),scale=1.6)); rp=n('ShaderNodeTexWave',{'Vector':w,'Scale':1.05,'Distortion':3.2,'Detail':2.,'Detail Scale':1.2},wave_type='BANDS',bands_direction='X').outputs[1]; r2=n('ShaderNodeTexWave',{'Vector':w,'Scale':.16,'Distortion':5.,'Detail':2.,'Detail Scale':.6},wave_type='BANDS',bands_direction='X').outputs[1]; g=n.noise(P,9.,3,.7); fd=n.m('DIVIDE',1.,n.m('MULTIPLY_ADD',cd,1/90.,1.))
        h=n.m('ADD',n.m('MULTIPLY',rp,n.m('MULTIPLY',.050,n.m('MULTIPLY',fd,a.outputs[1]))),n.m('ADD',n.m('MULTIPLY',r2,.10),n.m('MULTIPLY',g,.012))); bp=n('ShaderNodeBump',{'Height':h,'Distance':1.,'Strength':.8}); c=n.mix(1.,a.outputs[0],n.ramp(g,[(.3,(.88,.86,.84)),(.7,(1.12,1.12,1.12))]),'MULTIPLY'); return b.bsdf(n,c,.75,bp.outputs[0],.25,**{'Sheen Weight':.15})
    b.load_grid('T',D+'/t',b.mat('T',m)); R=np.load(D+'/route.npy'); s=np.r_[0,np.cumsum(np.hypot(np.diff(R[:,0]),np.diff(R[:,1])))]; mt=b.mat('C',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.85)); r=np.random.RandomState(8); at=lambda q:np.array([np.interp(q,s,R[:,i]) for i in range(3)])
    F=list(range(min(fr)-2,max(fr)+3,3))+[max(fr)+3]
    for i in range(13):
        isP=i in(0,5); s0=128.-i*7.2-(0 if i<1 else 1.6)+r.randn()*.7; v=1.15; (V,f,c),col=(person(r),None) if isP else camel(r,i%4!=3); o=b.mesh(f'c{i}',V,f,c,mt); legs=[]
        if not isP:
            for j,(lx,ly) in enumerate(((.62,.2),(.62,-.2),(-.68,.2),(-.68,-.2))): lv,lf=trees._tube([[0,0,.12],[.03 if lx>0 else -.05,0,-.45],[0,0,-.82],[.02,0,-1.45],[.10,0,-1.52]],[.17 if lx<0 else .13,.10,.065,.05,.075],7); L=b.mesh(f'l{i}{j}',lv,lf,np.tile(np.append(col*.85,1),(len(lv),1)),mt); L.parent=o; L.location=(lx,ly,1.5); legs.append(L)
        else:
            for ly in(-.09,.09): lv,lf=trees._tube([[0,0,0],[0,0,-.45],[.04,0,-.86]],[.08,.06,.07],6); L=b.mesh(f'l{i}{ly}',lv,lf,np.tile([.05,.05,.06,1],(len(lv),1)),mt); L.parent=o; L.location=(0,ly,.86); legs.append(L)
        ph=r.rand()*6.28
        for q in F:
            t=q/24.; p=at(s0+v*t); p2=at(s0+v*t+1.2); d=p2-p; o.location=(p[0],p[1],p[2]-.06+.025*np.sin(2*t*4.4+ph)); o.rotation_euler=(0,-np.arctan2(d[2],np.hypot(*d[:2])),np.arctan2(d[1],d[0])); o.keyframe_insert('location',frame=q); o.keyframe_insert('rotation_euler',frame=q)
            for j,L in enumerate(legs): L.rotation_euler=(0,.30*np.sin(t*4.4+ph+(0,np.pi,.6,np.pi+.6)[j]),0); L.keyframe_insert('rotation_euler',frame=q)
def skyfx(c,bg,R,tx,ty,H,W,t):
    import vol; o=vol.cirrus(bg,R,tx,ty,np.array(c.J['dir']),np.array(c.J['sun']),t,.55,.62,(3.2,1.1),41.); return sun_disc(o,R,tx,ty,H,W,c.J)
def sun_disc(o,R,tx,ty,H,W,J,gain=26.):
    x=((np.arange(W)+.5)/W*2-1)*tx; y=(1-(np.arange(H)+.5)/H*2)*ty; X,Y=np.meshgrid(x,y); d=np.stack([X,Y,-np.ones_like(X)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True); m=(d@R.T)@np.array(J['dir']); a=np.degrees(np.arccos(np.clip(m,-1,1))); s=np.array(J['sun']); s=s/s.max(); return (o+(np.clip((.34-a)/.05,0,1)*gain+np.exp(-(a/1.1)**2)*1.6+np.exp(-a/4.)*.55)[...,None]*s*np.array([1,.86,.62])).astype('f4')
