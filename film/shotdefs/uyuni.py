"""Salar de Uyuni: a flooded salt flat turns from sunset to Milky Way, one small lantern in the middle of it."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','uyuni'); VA=262.
def dirv(az,el): a,e=np.radians(az),np.radians(el); return np.array([np.cos(e)*np.sin(a),np.cos(e)*np.cos(a),np.sin(e)])
F_=dirv(VA,0); R_=dirv(VA+90,0); FIG=F_*21-R_*3.1
def cam(t):
    u=t/17.; p=F_*(-3+7.5*u)+R_*(1.2-1.9*u)+np.array([0,0,1.15+.75*u]); el=-1.2+14.5*S.ss((t-8.5)/8.5)**1.15; g=p+dirv(VA+1.5-3*u,el)*50; return p+S.drift(t,17,.02),S.look(p,g,0),20.+0*u
SHOT=dict(name='uyuni',dur=17.,cam=cam,spp=48,near=.05,ex=1.)
SE=lambda t:np.interp(t,[0,4,8,12,17],[.9,-2.2,-6.2,-11.5,-17.])
C=dirv(VA-3,27.); _r=np.cross(C,[0,0,1.]); _r/=np.linalg.norm(_r); _u=np.cross(_r,C); A=np.cross(C,_r*np.cos(np.radians(62))+_u*np.sin(np.radians(62)))
def state(nm,t):
    global LUT
    try: LUT
    except NameError: LUT=nm.trans_lut(1.5)
    el=SE(t); s=nm.sun_dir(el,VA-2.5); q=nm.sky_eq(LUT,s,3700.,1.5,64,64,20.)[24:32].mean(); g=(.36/max(q,1e-5))**np.interp(el,[-17,-10,-4,1],[.66,.76,.93,1.]); n=S.ss((t-6.)/6.5); return el,s,g,n
def base(nm,t,W,H):
    import cv2; el,s,g,n=state(nm,t); q=nm.sky_eq(LUT,s,3700.,1.5,512,256,20.)*g; q=cv2.resize(np.concatenate([q[:,-4:],q,q[:,:4]],1),(W+8*W//512,H),interpolation=cv2.INTER_CUBIC)[:,4*W//512:4*W//512+W]; q=q*(1-.45*n)+np.array([.003,.005,.011],'f4')*n; return np.maximum(q,0).astype('f4'),el,s,g,n
def cl(nm,el,g): return nm.sun_col(LUT,max(el,-4.2)+ .6,9500.,20.)*g*np.interp(el,[-9,-4,0],[0.,.7,1.])*.55
def prep():
    import nm, terr, skyio, json
    os.makedirs(D,exist_ok=True); d=terr.Dem('uyuni',.8,2.); th=np.radians(-(VA-0)); y,x=np.meshgrid(np.linspace(-13000,13000,900),np.linspace(-13000,13000,900),indexing='ij'); z=np.clip(d.z(x,y)-3666,-40,None); k=np.clip(d.slope(x,y)*1.5-.1,0,1); z=z+k*(nm.ridged_a(x/500,y/500,z/900,5)-.35)*110; ed=np.minimum(13000-np.abs(x),13000-np.abs(y))/1000.; ed=ed+1.6*nm.fbm_a(x/2600,y/2600,3.+0*x,4); w=np.clip(ed/4.2,0,1); w=w*w*(3-2*w); z=(z+40)*w-40; c,s=np.cos(np.pi-np.radians(VA)),np.sin(np.pi-np.radians(VA)); o=F_*27000-R_*2500; X=x*c-y*s+o[0]; Y=x*s+y*c+o[1]; terr.save(D+'/t',X,Y,z,np.zeros(z.shape+(3,))+np.array([.14,.10,.08]),np.clip((z-1230)/620+.75*nm.fbm_a(x/900,y/900,1.+0*x,5)+.40*nm.fbm_a(x/210,y/210,5.+0*x,4),-1,1)); o,*_=base(nm,8.,512,256); skyio.wexr(D+'/world.exr',o[:,::-1]); skyio.wexr(D+'/haze.exr',o[:,::-1]); json.dump(dict(dir=[0,0,1.],sun=[0,0,0]),open(D+'/sky.json','w')); np.save(D+'/sky.npy',np.zeros((1024,1024,3),'f4'))
def prepframe(f):
    import nm, vol, night, skyio; t=f/24.; W,H=4096,2048; o,el,s,g,n=base(nm,t,W,H); o=vol.cirrus_eq(o,s,cl(nm,el,g),t*2.2,.75*(1-.8*n),.62,(2.6,1.15),51.); o=o+night.eq(H,W,t,A,C,.95*n,.115*n,0.,4,0.,0.); o[H//2:]=o[H//2-1:H//2]*.6; skyio.wexr(D+f'/w{f:04d}.exr',o[:,::-1]); h=o[:H//2:16,::16]; h=np.repeat(h[-3:].mean(0,keepdims=True),128,0); skyio.wexr(D+f'/h{f:04d}.exr',h[:,::-1])
def ring(P,rx,ry,n=20):
    """closed tube of horizontal ellipses along P"""
    P=np.asarray(P,float); P=np.concatenate([P[:1],P,P[-1:]]); rx=np.r_[.002,rx,.002]; ry=np.r_[.002,ry,.002]; k=len(P); t=np.linspace(0,2*np.pi,n,endpoint=False)
    V=(P[:,None]+np.stack([rx[:,None]*np.cos(t),ry[:,None]*np.sin(t),0*rx[:,None]*t],-1)).reshape(-1,3); a=np.arange(k*n).reshape(k,n); b=np.roll(a,-1,1); q=np.stack([a[:-1],b[:-1],b[1:],a[1:]],-1).reshape(-1,4); return V,np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
def ball(c,r,n=14):
    a=np.linspace(-1.45,1.45,n); return ring(np.array(c)+np.stack([0*a,0*a,r[2]*np.sin(a)],1),r[0]*np.cos(a),r[1]*np.cos(a))
def figure():
    """a traveller seen from behind: each garment is a set of closed volumes, fused and softened in Blender"""
    A=lambda *q:np.array(q,float); coat=[ring([[0,0,.47],[0,0,.60],[-.005,0,.80],[-.005,0,1.02],[0,0,1.20],[.005,0,1.34],[.005,0,1.42],[.01,0,1.475],[.01,0,1.52]],A(.155,.150,.132,.112,.122,.125,.112,.085,.062),A(.222,.212,.190,.166,.184,.200,.186,.120,.070)),
     ring([[.005,.150,1.425],[.005,.185,1.385],[.0,.212,1.28],[.0,.228,1.13],[.03,.236,.98],[.05,.236,.90]],A(.050,.064,.060,.054,.049,.046),A(.050,.056,.052,.048,.044,.042)),
     ring([[.005,-.150,1.425],[.01,-.185,1.385],[.05,-.225,1.28],[.11,-.268,1.17],[.19,-.308,1.10],[.245,-.330,1.065]],A(.050,.064,.062,.058,.050,.044),A(.050,.056,.054,.050,.044,.040))]
    legs=[ring([[.0,y*.9,.62],[x*.5,y,.34],[x,y,.10]],A(.080,.066,.060),A(.080,.066,.060)) for x,y in((.05,.088),(-.05,-.088))]; boots=[q for x,y in((.05,.090),(-.05,-.090)) for q in(ring([[x,y,.0],[x,y,.12],[x,y,.24]],A(.062,.062,.068),A(.056,.056,.066)),ball((x+.055,y+np.sign(y)*.012,.036),(.125,.052,.046)))]
    skin=[ball((.022,0,1.655),(.094,.076,.118)),ring([[.005,0,1.48],[.012,0,1.60]],A(.050,.050),A(.050,.050)),ball((.065,.236,.855),(.036,.026,.058)),ball((.285,-.338,1.03),(.040,.030,.036))]
    hat=[ball((.008,0,1.715),(.112,.094,.108)),ring([[.012,0,1.668],[.008,0,1.725]],A(.117,.116),A(.099,.098)),ball((-.012,0,1.838),(.036,.036,.034))]
    scarf=[ball((.012,0,1.515),(.108,.112,.052)),ball((-.03,.01,1.482),(.098,.112,.040))]; tail=[ring([[0,0,0],[-.035,.010,-.10],[-.045,.022,-.24],[-.040,.036,-.38],[-.036,.040,-.44]],A(.020,.018,.016,.015,.014),A(.040,.046,.050,.052,.054))]
    return dict(coat=(coat,(.030,.040,.070)),legs=(legs,(.022,.022,.028)),boots=(boots,(.045,.026,.016)),skin=(skin,(.20,.11,.07)),hat=(hat,(.30,.050,.028)),scarf=(scarf,(.38,.085,.040)),tail=(tail,(.38,.085,.040)))
def build(b,fr):
    import bpy; b.set_fog(D+'/haze.exr',[(1/30e3,2500.,0.)],(.8,1.,1.3)); b.world(D+'/world.exr'); b.load_grid('M',D+'/t',b.mat('M',b.rocksnow(1.4,.8)))
    rz=np.radians(90-VA-12); Rz=np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    for k,(parts,c) in figure().items():
        import trees; m=trees.M(); [m.add(v,f,c) for v,f in parts]; v,f,_=m.out(); o=b.mesh('Fig_'+k,v,f,None,b.mat('Fig_'+k,lambda n,c=c:b.bsdf(n,(*c,1),.85,None,.2,**{'Sheen Weight':.0 if k in('skin','boots') else .35,'Sheen Roughness':.5}))); o.location=FIG; o.rotation_euler=(0,0,rz)
        r=o.modifiers.new('r','REMESH'); r.mode='VOXEL'; r.voxel_size=.009; r.use_smooth_shade=True; q=o.modifiers.new('s','SMOOTH'); q.iterations=6 if k=='coat' else 3; q.factor=.5
        if k=='tail':
            o.location=FIG+Rz@np.array([-.100,.045,1.50])
            for ax,e in((0,'0.05*sin(frame/24*1.9)+0.03*sin(frame/24*3.1+1)+0.05'),(1,'0.07*sin(frame/24*1.5+.6)+0.03*sin(frame/24*2.7)+0.06')): o.driver_add('rotation_euler',ax).driver.expression=e
    a=np.radians(90-VA-12); lp=FIG+np.array([np.cos(a)*.30+np.sin(a)*.34,np.sin(a)*.30-np.cos(a)*.34,.80])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.050,location=lp,segments=32,ring_count=20); q=bpy.context.object; q.scale=(1,1,1.45); q.data.polygons.foreach_set('use_smooth',np.ones(len(q.data.polygons),bool)); q.data.materials.append(b.mat('Lamp',lambda n:n('ShaderNodeEmission',{0:(1.,.50,.17,1),1:30.}),False,True)); l=bpy.data.lights.new('L','POINT'); l.energy=9.; l.color=(1,.52,.2); l.shadow_soft_size=.07; lo=bpy.data.objects.new('L',l); lo.location=lp+np.array([0,0,.02]); bpy.context.scene.collection.objects.link(lo); q.visible_shadow=False; import trees; m=trees.M(); [m.add(v,f,[0,0,0]) for v,f in(ring([[0,0,.062],[0,0,.072],[0,0,.105]],np.array([.058,.058,.018]),np.array([.058,.058,.018])),ring([[0,0,-.088],[0,0,-.066]],np.array([.050,.050]),np.array([.050,.050])),ring([[0,0,.10],[0,0,.225]],np.array([.007,.007]),np.array([.007,.007])),*[ring([[.052*x,.052*y,-.07],[.052*x,.052*y,.065]],np.array([.004,.004]),np.array([.004,.004]),6) for x,y in((1,0),(-1,0),(0,1),(0,-1))])]; tv,tf,_=m.out(); hh=b.mesh('h',tv+lp,tf,None,b.mat('hh',lambda n:b.bsdf(n,(.02,.02,.02,1),.5))); hh.visible_shadow=False
    def g(n):
        P=n('ShaderNodeNewGeometry').outputs['Position']; w=n.vm('ADD',P,n.vm('SCALE',n.noise(P,.8,3,.6,out=1),scale=.35)); e=n('ShaderNodeTexVoronoi',{'Vector':w,'Scale':.62},feature='DISTANCE_TO_EDGE').outputs[0]; r=n('ShaderNodeMapRange',{0:e,1:.0,2:.055,3:1.,4:0.}).outputs[0]; c=n.mix(r,(.40,.42,.45),(.80,.80,.80)); c=n.mix(1.,c,n.ramp(n.noise(P,2.2,5,.65),[(.3,(.75,.76,.78)),(.7,(1.1,1.1,1.1))]),'MULTIPLY')
        tm=n('ShaderNodeValue'); tm.outputs[0].driver_add('default_value').driver.expression='frame/24'; cd=n('ShaderNodeCameraData').outputs['View Distance']; h=n.m('MULTIPLY_ADD',n.noise(P,1.3,2,.5,dim='4D',w=n.m('MULTIPLY',tm.outputs[0],.35)),.010,n.m('MULTIPLY',n.noise(P,.16,2,.5,dim='4D',w=n.m('MULTIPLY',tm.outputs[0],.2)),.05)); bp=n('ShaderNodeBump',{'Height':h,'Distance':1.,'Strength':n.m('DIVIDE',.42,n.m('MULTIPLY_ADD',cd,.06,1.))}); fr_=n('ShaderNodeFresnel',{'IOR':1.38,'Normal':bp.outputs[0]}); return n('ShaderNodeMixShader',{0:n.m('MULTIPLY_ADD',fr_.outputs[0],.80,.20),1:n('ShaderNodeBsdfDiffuse',{0:c}),2:n('ShaderNodeBsdfGlossy',{'Roughness':.012,'Normal':bp.outputs[0]})})
    e=60000; b.mesh('G',[(-e,-e,0),(e,-e,0),(e,e,0),(-e,e,0)],[[0,1,2,3]],None,b.mat('G',g))
def frame(b,f):
    import bpy
    for i in bpy.data.images:
        k='w' if 'world' in i.name or i.name.startswith('w0') else 'h'; p=D+f'/{k}{f:04d}.exr'
        if os.path.exists(p): i.filepath=p; i.reload()
def skyfx(c,bg,R,tx,ty,H,W,t):
    import nm, vol, night, cv2; q,el,s,g,n=base(nm,t,1024,1024); o=vol.sky_view(q,R,tx,ty,H,W,0.); o=vol.cirrus(o,R,tx,ty,s,cl(nm,el,g),t*2.2,.75*(1-.8*n),.62,(2.6,1.15),51.); o=o+night.star_view(R,tx,ty,H,W,3 if W<3000 else 2,A,C,.95*n,.115*n,0.)
    if el>-1.2:
        from shotdefs.dunes import sun_disc; sc=nm.sun_col(LUT,el,3700.,20.)*g; o=sun_disc(o,R,tx,ty,H,W,dict(dir=s,sun=np.maximum(sc,1e-3)),14.*S.ss((el+1.2)/1.4))
    return o.astype('f4')
