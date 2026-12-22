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
    os.makedirs(D,exist_ok=True); d=terr.Dem('uyuni',.8,2.); th=np.radians(-(VA-0)); y,x=np.meshgrid(np.linspace(-13000,13000,900),np.linspace(-13000,13000,900),indexing='ij'); z=np.clip(d.z(x,y)-3666,-40,None); k=np.clip(d.slope(x,y)*1.5-.1,0,1); z=z+k*(nm.ridged_a(x/500,y/500,z/900,5)-.35)*110; c,s=np.cos(np.pi-np.radians(VA)),np.sin(np.pi-np.radians(VA)); o=F_*27000-R_*2500; X=x*c-y*s+o[0]; Y=x*s+y*c+o[1]; terr.save(D+'/t',X,Y,z,np.zeros(z.shape+(3,))+np.array([.14,.10,.08]),np.clip((z-1250)/250,-1,1)); o,*_=base(nm,8.,512,256); skyio.wexr(D+'/world.exr',o[:,::-1]); skyio.wexr(D+'/haze.exr',o[:,::-1]); json.dump(dict(dir=[0,0,1.],sun=[0,0,0]),open(D+'/sky.json','w')); np.save(D+'/sky.npy',np.zeros((1024,1024,3),'f4'))
def prepframe(f):
    import nm, vol, night, skyio; t=f/24.; W,H=4096,2048; o,el,s,g,n=base(nm,t,W,H); o=vol.cirrus_eq(o,s,cl(nm,el,g),t*2.2,.75*(1-.8*n),.62,(2.6,1.15),51.); o=o+night.eq(H,W,t,A,C,.95*n,.115*n,0.,4,0.,0.); o[H//2:]=o[H//2-1:H//2]*.6; skyio.wexr(D+f'/w{f:04d}.exr',o[:,::-1]); h=o[:H//2:16,::16]; h=np.repeat(h[-3:].mean(0,keepdims=True),128,0); skyio.wexr(D+f'/h{f:04d}.exr',h[:,::-1])
def figure():
    import trees; m=trees.M(); T=trees._tube; coat=[.035,.045,.075]; m.add(*T([[0,0,.42],[0,0,.75],[0,0,1.05],[0,0,1.30],[0,0,1.46],[0,0,1.52]],[.235,.205,.185,.215,.15,.06],14),coat); m.add(*T([[0,0,1.50],[.01,0,1.58],[.015,0,1.68],[.01,0,1.77],[0,0,1.80]],[.065,.098,.108,.075,.01],12),[.05,.035,.03]); m.add(*T([[0,0,1.62],[0,0,1.70],[0,0,1.79],[0,0,1.83]],[.118,.120,.095,.01],12),[.20,.045,.03])
    for y in(-.09,.09): m.add(*T([[0,y,.55],[0,y,.25],[.0,y,0]],[.085,.07,.06],8),[.03,.03,.035])
    m.add(*T([[0,.20,1.40],[.02,.28,1.12],[.05,.27,.88]],[.065,.055,.04],8),coat); m.add(*T([[0,-.20,1.40],[.10,-.30,1.18],[.28,-.33,1.03]],[.065,.055,.04],8),coat); m.add(*T([[0,-.12,1.45],[0,.02,1.40],[0,.15,1.45]],[.07,.08,.07],8),[.25,.06,.035]); return m.out()
def build(b,fr):
    import bpy; b.set_fog(D+'/haze.exr',[(1/30e3,2500.,0.)],(.8,1.,1.3)); b.world(D+'/world.exr'); b.load_grid('M',D+'/t',b.mat('M',b.rocksnow(1.4,.8)))
    v,f,c=figure(); o=b.mesh('Fig',v,f,c,b.mat('Fig',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.85))); o.location=FIG; o.rotation_euler=(0,0,np.radians(90-VA-12)); a=np.radians(90-VA-12); lp=FIG+np.array([np.cos(a)*.30+np.sin(a)*.34,np.sin(a)*.30-np.cos(a)*.34,.80])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.062,location=lp,segments=16,ring_count=10); q=bpy.context.object; q.scale=(1,1,1.35); q.data.materials.append(b.mat('Lamp',lambda n:n('ShaderNodeEmission',{0:(1.,.50,.17,1),1:26.}),False,True)); l=bpy.data.lights.new('L','POINT'); l.energy=9.; l.color=(1,.52,.2); l.shadow_soft_size=.07; lo=bpy.data.objects.new('L',l); lo.location=lp+np.array([0,0,.02]); bpy.context.scene.collection.objects.link(lo); q.visible_shadow=False; import trees; tv,tf=trees._tube([[0,0,.10],[0,0,.20]],[.012,.012],5); b.mesh('h',tv+lp,tf,np.tile([.02,.02,.02,1],(len(tv),1)),q.data.materials[0] if 0 else b.mat('hh',lambda n:b.bsdf(n,(.02,.02,.02,1),.5)))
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
    import nm, vol, night, cv2; q,el,s,g,n=base(nm,t,1024,1024); o=vol.sky_view(q,R,tx,ty,H,W,0.); o=vol.cirrus(o,R,tx,ty,s,cl(nm,el,g),t*2.2,.75*(1-.8*n),.62,(2.6,1.15),51.); o=o+night.star_view(R,tx,ty,H,W,2,A,C,.95*n,.115*n,0.)
    if el>-1.2:
        from shotdefs.dunes import sun_disc; sc=nm.sun_col(LUT,el,3700.,20.)*g; o=sun_disc(o,R,tx,ty,H,W,dict(dir=s,sun=np.maximum(sc,1e-3)),14.*S.ss((el+1.2)/1.4))
    return o.astype('f4')
