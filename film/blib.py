"""Blender-side helpers."""
import bpy, numpy as np, os, math, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import shots as S
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); C=bpy.context
def init(scale=1.,spp=64,noise=.02,bounces=(4,2,2,2,8)):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=C.scene; r=s.render; r.engine='CYCLES'; c=s.cycles; c.device='CPU'
    r.resolution_x,r.resolution_y=S.W,S.H; r.resolution_percentage=int(round(scale*100)); r.fps=S.FPS
    c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=noise; c.adaptive_min_samples=max(8,spp//4); c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_input_passes='RGB_ALBEDO_NORMAL'
    try: c.denoising_prefilter='ACCURATE'; c.denoising_quality='HIGH'
    except Exception: pass
    c.max_bounces,c.diffuse_bounces,c.glossy_bounces,c.transmission_bounces,c.transparent_max_bounces=bounces
    c.caustics_reflective=c.caustics_refractive=False; c.sample_clamp_indirect=6; c.sample_clamp_direct=40; c.blur_glossy=.6; c.use_light_tree=False
    r.use_persistent_data=True; r.film_transparent=True; c.film_transparent_glass=False; r.use_motion_blur=True; r.motion_blur_shutter=.5; r.threads_mode='AUTO'
    s.view_settings.view_transform='Raw'; s.view_settings.look='None'
    s.view_layers[0].use_pass_z=True
    im=r.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception: pass
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='32'; im.exr_codec='ZIP'
    return s
def mesh(name,v,f,col=None,mat=None,smooth=True,attrs=None):
    v=np.asarray(v,'float32').reshape(-1,3); f=np.asarray(f,'int32'); k=f.shape[1]; m=bpy.data.meshes.new(name)
    m.vertices.add(len(v)); m.vertices.foreach_set('co',v.ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index',f.ravel()); m.polygons.add(len(f)); m.polygons.foreach_set('loop_start',np.arange(0,f.size,k,dtype='int32'))
    m.update(calc_edges=True)
    if col is not None: a=m.attributes.new('Col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.asarray(col,'float32').ravel())
    for n,d in (attrs or {}).items(): a=m.attributes.new(n,'FLOAT','POINT'); a.data.foreach_set('value',np.asarray(d,'float32').ravel())
    if smooth: m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    o=bpy.data.objects.new(name,m); C.scene.collection.objects.link(o)
    if mat: m.materials.append(mat)
    return o
def gridf(nr,nc,wrap=False):
    i=np.arange(nr*nc,dtype='int32').reshape(nr,nc)
    if wrap: i=np.concatenate([i,i[:,:1]],1)
    return np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
def load_grid(name,path,mat): v=np.load(path+'_v.npy'); return mesh(name,v,gridf(*v.shape[:2]),np.load(path+'_c.npy'),mat)
class N:
    """tiny node-graph builder: n('ShaderNodeX',{input:val_or_socket},prop=..) -> node"""
    def __init__(s,tree): s.t=tree; s.x=0
    def __call__(s,typ,inp=None,**kw):
        n=s.t.nodes.new(typ); s.x+=180; n.location=(s.x,0)
        for k,v in kw.items(): setattr(n,k,v)
        for k,v in (inp or {}).items():
            q=n.inputs[k]
            if isinstance(v,bpy.types.NodeSocket): s.t.links.new(v,q)
            elif isinstance(v,bpy.types.Node): s.t.links.new(v.outputs[0],q)
            else: q.default_value=v
        return n
    def m(s,op,a,b=0.,c=0.,clamp=False): return s('ShaderNodeMath',{0:a,1:b,2:c},operation=op,use_clamp=clamp).outputs[0]
    def vm(s,op,a,b=(0,0,0),out=0,scale=None):
        i={0:a,1:b}
        if scale is not None: i['Scale']=scale
        return s('ShaderNodeVectorMath',i,operation=op).outputs[out]
    def mix(s,f,a,b,blend='MIX'):
        n=s('ShaderNodeMix',data_type='RGBA',blend_type=blend); n.inputs[0].default_value=0
        for k,v in ((0,f),(6,a),(7,b)):
            if isinstance(v,(bpy.types.NodeSocket,)): s.t.links.new(v,n.inputs[k])
            else: n.inputs[k].default_value=v if k==0 or len(v)==4 else (*v,1)
        return n.outputs[2]
    def ramp(s,f,stops,interp='LINEAR'):
        n=s('ShaderNodeValToRGB',{0:f}); e=n.color_ramp; e.interpolation=interp
        while len(e.elements)<len(stops): e.elements.new(.5)
        for q,(p,c) in zip(e.elements,stops): q.position=p; q.color=(*c,1) if len(c)==3 else c
        return n.outputs[0]
    def noise(s,vec,scale,detail=4,rough=.5,out=0,dim='3D',w=0): 
        i={'Vector':vec,'Scale':scale,'Detail':detail,'Roughness':rough}
        if dim=='4D': i['W']=w
        return s('ShaderNodeTexNoise',i,noise_dimensions=dim).outputs[out]
FOG={}
def set_fog(hazefile,layers,beta=(.75,1.,1.5)):
    """layers: [(density per m at z0, scale height, z0)]"""
    FOG.clear(); FOG.update(img=bpy.data.images.load(hazefile),layers=layers,beta=beta); FOG['img'].colorspace_settings.name='Non-Color'
def fog(n,shader):
    """analytic exponential height fog, colour looked up from the actual sky at the horizon"""
    g=n('ShaderNodeNewGeometry'); P=g.outputs['Position']; cam=n('ShaderNodeVectorTransform',{0:(0,0,0)},vector_type='POINT',convert_from='CAMERA',convert_to='WORLD'); d=n.vm('SUBTRACT',P,cam.outputs[0]); L=n.vm('LENGTH',d,out=1)
    sp=n('ShaderNodeSeparateXYZ',{0:P}).outputs[2]; sc=n('ShaderNodeSeparateXYZ',{0:cam.outputs[0]}).outputs[2]; tau=0.
    for rho,H,z0 in FOG['layers']:
        a=n.m('ADD',n.m('DIVIDE',n.m('SUBTRACT',sp,sc),H),.0011); b=n.m('EXPONENT',n.m('DIVIDE',n.m('SUBTRACT',z0,sc),H)); f=n.m('DIVIDE',n.m('SUBTRACT',1.,n.m('EXPONENT',n.m('MULTIPLY',a,-1.))),a)
        tau=n.m('MULTIPLY_ADD',n.m('MULTIPLY',L,rho),n.m('MULTIPLY',b,f),tau)
    dn=n.vm('NORMALIZE',d); s=n('ShaderNodeSeparateXYZ',{0:dn}); v=n('ShaderNodeCombineXYZ',{0:s.outputs[0],1:s.outputs[1],2:n.m('MAXIMUM',s.outputs[2],FOG.get('zmin',.012))}); sky=n('ShaderNodeTexEnvironment',{0:v},image=FOG['img'],interpolation='Linear').outputs[0]
    t=[n.m('EXPONENT',n.m('MULTIPLY',tau,-b)) for b in FOG['beta']]; ta=t[1]; q=n.m('MAXIMUM',n.m('SUBTRACT',1.,ta),1e-4)
    k=n('ShaderNodeCombineColor',{i:n.m('DIVIDE',n.m('SUBTRACT',1.,t[i]),q) for i in range(3)}).outputs[0]
    em=n('ShaderNodeEmission',{0:n.mix(1.,sky,k,'MULTIPLY')}); lp=n('ShaderNodeLightPath'); vis=n.m('MAXIMUM',lp.outputs['Is Camera Ray'],n.m('MAXIMUM',lp.outputs['Is Glossy Ray'],lp.outputs['Is Transmission Ray']))
    return n('ShaderNodeMixShader',{0:n.m('MULTIPLY',n.m('SUBTRACT',1.,ta),vis),1:shader,2:em}).outputs[0]
def mat(name,fn,fogged=True,emit=False):
    m=bpy.data.materials.new(name); m.use_nodes=True; m.cycles.emission_sampling='AUTO' if emit else 'NONE'; t=m.node_tree; t.nodes.clear(); n=N(t); sh=fn(n); sh=sh.outputs[0] if isinstance(sh,bpy.types.Node) else sh
    if fogged and FOG: sh=fog(n,sh)
    n('ShaderNodeOutputMaterial',{0:sh}); return m
def bsdf(n,col,rough=.8,normal=None,spec=.3,**kw):
    i={'Base Color':col,'Roughness':rough,'Specular IOR Level':spec,**kw}
    if normal is not None: i['Normal']=normal
    return n('ShaderNodeBsdfPrincipled',i).outputs[0]
def world(img):
    w=bpy.data.worlds.new('W'); C.scene.world=w; w.use_nodes=True; t=w.node_tree; t.nodes.clear(); n=N(t); im=bpy.data.images.load(img); im.colorspace_settings.name='Non-Color'
    n('ShaderNodeOutputWorld',{0:n('ShaderNodeBackground',{0:n('ShaderNodeTexEnvironment',image=im).outputs[0]})}); w.cycles.sampling_method='MANUAL'; w.cycles.sample_map_resolution=512
def sun(d,col,ang=.53):
    from mathutils import Vector
    l=bpy.data.lights.new('Sun','SUN'); e=max(col); l.energy=e; l.color=[c/e for c in col]; l.angle=math.radians(ang); o=bpy.data.objects.new('Sun',l); o.rotation_euler=Vector(d).to_track_quat('Z','Y').to_euler(); C.scene.collection.objects.link(o); return o
def camera(shot,frames):
    """bake camera keys on every needed frame"""
    from mathutils import Matrix
    c=bpy.data.cameras.new('Cam'); o=bpy.data.objects.new('Cam',c); C.scene.collection.objects.link(o); C.scene.camera=o; c.sensor_width=S.SENS; c.clip_start=shot.get('near',1.); c.clip_end=2e5; o.rotation_mode='QUATERNION'; q0=None
    for f in range(min(frames)-1,max(frames)+2):
        p,R,lens=shot['cam'](f/S.FPS)[:3]; o.location=p; q=Matrix(R.tolist()).to_quaternion()
        if q0 and q.dot(q0)<0: q.negate()
        q0=q; o.rotation_quaternion=q; c.lens=lens; o.keyframe_insert('location',frame=f); o.keyframe_insert('rotation_quaternion',frame=f); c.keyframe_insert('lens',frame=f)
    return o
def inst(name,meshobjs,pts,rotz,scale,idx=None,tilt=None):
    """instance meshes on points via geometry nodes. pts (n,3)"""
    n=len(pts); m=bpy.data.meshes.new(name); m.vertices.add(n); m.vertices.foreach_set('co',np.asarray(pts,'float32').ravel())
    def at(k,t,d,f='value'): a=m.attributes.new(k,t,'POINT'); a.data.foreach_set(f,d)
    r=np.zeros((n,3),'float32'); r[:,2]=rotz
    if tilt is not None: r[:,:2]=tilt
    at('r','FLOAT_VECTOR',r.ravel(),'vector'); sc=np.asarray(scale,'float32'); sc=np.repeat(sc[:,None],3,1) if sc.ndim==1 else sc; at('s','FLOAT_VECTOR',sc.ravel(),'vector'); at('i','INT',np.asarray(idx if idx is not None else np.random.RandomState(1).randint(0,len(meshobjs),n),'int32'))
    o=bpy.data.objects.new(name,m); C.scene.collection.objects.link(o); col=bpy.data.collections.new(name+'_src')
    for q in meshobjs:
        for u in list(q.users_collection): u.objects.unlink(q)
        col.objects.link(q)
    t=bpy.data.node_groups.new(name,'GeometryNodeTree'); t.interface.new_socket('G',in_out='INPUT',socket_type='NodeSocketGeometry'); t.interface.new_socket('G',in_out='OUTPUT',socket_type='NodeSocketGeometry'); g=N(t)
    gi=g('NodeGroupInput'); ci=g('GeometryNodeCollectionInfo',{'Collection':col,'Separate Children':True,'Reset Children':True}); na=lambda k,dt: g('GeometryNodeInputNamedAttribute',{'Name':k},data_type=dt).outputs['Attribute']
    e=g('FunctionNodeEulerToRotation',{0:na('r','FLOAT_VECTOR')}); ip=g('GeometryNodeInstanceOnPoints',{'Points':gi.outputs[0],'Instance':ci.outputs[0],'Pick Instance':True,'Instance Index':na('i','INT'),'Rotation':e.outputs[0],'Scale':na('s','FLOAT_VECTOR')}); g('NodeGroupOutput',{0:ip.outputs[0]})
    md=o.modifiers.new('i','NODES'); md.node_group=t; return o
def leafmat(name,trans=.35,tint=(1,1,1),rough=.6):
    def f(n):
        c=n.mix(1.,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],n.mix(n('ShaderNodeObjectInfo').outputs['Random'],tuple(t*.72 for t in tint),tuple(t*1.3 for t in tint)),'MULTIPLY')
        return n('ShaderNodeMixShader',{0:trans,1:bsdf(n,c,rough,spec=.2),2:n('ShaderNodeBsdfTranslucent',{0:n.mix(1.,c,(1.5,1.6,.8),'MULTIPLY')})})
    return mat(name,f)
def plants(name,gens,pts,rz,sc,mt,idx=None,tilt=None):
    o=[mesh(f'{name}{i}',v,f,c,mt,smooth=False) for i,(v,f,c) in enumerate(gens)]
    return inst(name,o,pts,rz,sc,idx,tilt)
def water(name,colfn,rip,extent,z,cen=(0,0),rough=.04,strength=1.,body=1.):
    """body colour under a fresnel sky reflection, animated by 4D noise. rip: [(scale,height,speed)]"""
    def f(n):
        P=n('ShaderNodeNewGeometry').outputs['Position']; w=n('ShaderNodeValue'); d=w.outputs[0].driver_add('default_value').driver; d.expression='frame/24'; h=0.
        for sc,ht,sp in rip: h=n.m('MULTIPLY_ADD',n.noise(P,sc,3,.55,dim='4D',w=n.m('MULTIPLY',w.outputs[0],sp)),ht,h)
        cd=n('ShaderNodeCameraData').outputs['View Distance']; fade=n.m('DIVIDE',strength,n.m('MULTIPLY_ADD',cd,1/2500.,1.))
        b=n('ShaderNodeBump',{'Height':h,'Distance':1.,'Strength':fade}); fr=n('ShaderNodeFresnel',{'IOR':1.333,'Normal':b.outputs[0]})
        return n('ShaderNodeMixShader',{0:fr.outputs[0],1:n('ShaderNodeBsdfDiffuse',{0:colfn(n,P)}),2:n('ShaderNodeBsdfGlossy',{'Roughness':rough,'Normal':b.outputs[0]})})
    e=extent; o=mesh(name,[(cen[0]-e,cen[1]-e,z),(cen[0]+e,cen[1]-e,z),(cen[0]+e,cen[1]+e,z),(cen[0]-e,cen[1]+e,z)],[[0,1,2,3]],None,mat(name,f)); return o

def alpine(k=1.,bed=1.,tilt=.1,snowcol=(.86,.89,.94),bump=1.,ledge=.9,near=None):
    """high mountain rock: tilted beds and vertical chutes resolved per pixel; snow lies on ledges and in the chutes"""
    def m(n):
        a=n('ShaderNodeVertexColor',layer_name='Col'); g=n('ShaderNodeNewGeometry'); P=n.vm('SCALE',g.outputs['Position'],scale=k); T=n('ShaderNodeVectorRotate',{'Vector':P,'Axis':(.5,.86,0.),'Angle':tilt}).outputs[0]; nz=n('ShaderNodeSeparateXYZ',{0:g.outputs['Normal']}).outputs[2]; st=n('ShaderNodeMapRange',{0:nz,1:.84,2:.52}).outputs[0]
        L=n.noise(n.vm('MULTIPLY',T,(.0030,.0030,.115*bed)),1.,8,.70); f=n.noise(P,.085,9,.70); v=n.noise(n.vm('MULTIPLY',P,(.060,.060,.0070)),1.,7,.66); e=n.noise(P,.16,8,.72)
        lay=n.ramp(L,[(.30,(.52,.51,.52)),(.43,(1.13,1.09,1.04)),(.50,(.72,.70,.70)),(.58,(1.30,1.24,1.16)),(.70,(.60,.58,.58))]); c=n.mix(st,a.outputs[0],n.mix(1.,a.outputs[0],lay,'MULTIPLY')); c=n.mix(1.,c,n.ramp(f,[(.30,(.52,.52,.53)),(.5,(1,1,1)),(.70,(1.5,1.45,1.38))]),'MULTIPLY'); c=n.mix(n.m('MULTIPLY',st,.75),c,n.mix(1.,c,n.ramp(v,[(.36,(.42,.42,.45)),(.60,(1.18,1.16,1.13))]),'MULTIPLY'))
        pot=n.m('ADD',n.m('MULTIPLY_ADD',n.m('SUBTRACT',e,.5),.85,a.outputs[1]),n.m('MULTIPLY',st,n.m('ADD',n.m('MULTIPLY',n.m('SUBTRACT',L,.5),ledge),n.m('MULTIPLY',n.m('SUBTRACT',.5,v),1.15)))); w=None
        if near:                                 # close to the lens: wind-carved snow, stones and heather breaking through
            G=g.outputs['Position']; w=n('ShaderNodeMapRange',{0:n('ShaderNodeCameraData').outputs['View Distance'],1:near[1],2:near[0]},interpolation_type='SMOOTHSTEP').outputs[0]; W=n('ShaderNodeVectorRotate',{'Vector':G,'Axis':(0,0,1),'Angle':.6}).outputs[0]
            tu=n('ShaderNodeMapRange',{0:n.m('MULTIPLY_ADD',n.noise(G,.045,3,.5),.55,n.noise(G,.42,5,.62)),1:.845,2:.985},interpolation_type='SMOOTHSTEP').outputs[0]; pot=n.m('SUBTRACT',pot,n.m('MULTIPLY',n.m('MULTIPLY',tu,w),.75))
        s=n('ShaderNodeMapRange',{0:pot,1:.43,2:.57},interpolation_type='SMOOTHSTEP').outputs[0]; c=n.mix(s,c,snowcol); inv=n.m('MULTIPLY_ADD',s,-.86,1.)
        h=n.m('MULTIPLY',inv,n.m('ADD',n.m('MULTIPLY',L,n.m('MULTIPLY',st,19./bed)),n.m('ADD',n.m('MULTIPLY',f,7.5),n.m('MULTIPLY',v,n.m('MULTIPLY',st,14.))))); 
        if near: rp=n.m('MULTIPLY_ADD',n.noise(n.vm('MULTIPLY',W,(.10,.62,.3)),1.,6,.62),1.5,n.m('MULTIPLY',n.noise(G,1.9,4,.6),.16)); h=n.m('ADD',h,n.m('MULTIPLY',n.m('MULTIPLY',rp,w),s))
        bp=n('ShaderNodeBump',{'Height':h,'Distance':bump/k,'Strength':.92}); return bsdf(n,c,n.m('MULTIPLY_ADD',s,-.3,.92),bp.outputs[0],.2)
    return m
def basalt(k=1.,bump=1.):
    """old volcanic plug: vertical flutes and joints, faint lava benches, dark water stains and moss in the cracks"""
    def m(n):
        a=n('ShaderNodeVertexColor',layer_name='Col').outputs[0]; g=n('ShaderNodeNewGeometry'); P=n.vm('SCALE',g.outputs['Position'],scale=k); nz=n('ShaderNodeSeparateXYZ',{0:g.outputs['Normal']}).outputs[2]; st=n('ShaderNodeMapRange',{0:nz,1:.80,2:.55},interpolation_type='SMOOTHSTEP').outputs[0]
        W=n.vm('ADD',P,n.vm('SCALE',n.noise(P,.012,6,.6,out=1),scale=30.)); v=n.noise(n.vm('MULTIPLY',W,(.026,.026,.0042)),1.,11,.70); j=n.noise(n.vm('MULTIPLY',W,(.085,.085,.011)),1.,8,.72); L=n.noise(n.vm('MULTIPLY',W,(.0025,.0025,.034)),1.,9,.70); f=n.noise(P,.16,8,.70); q=n.noise(P,.0105,9,.68)
        r=n.mix(1.,a,n.ramp(v,[(.32,(.26,.26,.28)),(.46,(.80,.78,.77)),(.56,(1.22,1.15,1.06)),(.72,(1.75,1.60,1.42))]),'MULTIPLY'); r=n.mix(.8,r,n.mix(1.,r,n.ramp(L,[(.34,(.62,.61,.62)),(.5,(1.,1.,1.)),(.64,(1.38,1.32,1.24))]),'MULTIPLY')); r=n.mix(1.,r,n.ramp(j,[(.33,(.50,.50,.52)),(.47,(.96,.95,.95)),(.66,(1.34,1.29,1.22))]),'MULTIPLY'); r=n.mix(1.,r,n.ramp(f,[(.30,(.62,.62,.63)),(.5,(1,1,1)),(.70,(1.42,1.38,1.32))]),'MULTIPLY')
        ms=n('ShaderNodeMapRange',{0:n.m('ADD',q,n.m('MULTIPLY',n.m('SUBTRACT',.5,v),.9)),1:.53,2:.63},interpolation_type='SMOOTHSTEP').outputs[0]; r=n.mix(n.m('MULTIPLY',ms,.85),r,n.mix(f,(.020,.034,.012),(.060,.082,.026)))
        c=n.mix(st,n.mix(1.,a,n.ramp(n.noise(P,.52,6,.72),[(.30,(.45,.45,.47)),(.5,(1,1,1)),(.70,(1.7,1.6,1.45))]),'MULTIPLY'),r); h=n.m('MULTIPLY_ADD',v,1.,n.m('MULTIPLY_ADD',L,.45,n.m('MULTIPLY_ADD',j,.34,n.m('MULTIPLY',f,.16)))); bp=n('ShaderNodeBump',{'Height':h,'Distance':n.m('MULTIPLY',n.m('MULTIPLY_ADD',st,46.,4.),bump/k),'Strength':.9}); return bsdf(n,c,.88,bp.outputs[0],.25)
    return m
def rocksnow(P_scale=1.,bump=1.,snowcol=(.87,.895,.94),rock_var=((.45,.45,.47),(1.7,1.6,1.45)),tex=True):
    """Col.rgb = bare ground, Col.a = snow potential; the snow line itself is resolved per pixel in 3D noise"""
    def m(n):
        a=n('ShaderNodeVertexColor',layer_name='Col'); P=n('ShaderNodeNewGeometry').outputs['Position']; P=n.vm('SCALE',P,scale=P_scale); q=n.vm('MULTIPLY',P,(1,1,1.8)); h=n.noise(q,.022,10,.64); g=n.noise(q,.13,6,.72); e=n.noise(P,.055,8,.70)
        s=n('ShaderNodeMapRange',{0:n.m('MULTIPLY_ADD',n.m('SUBTRACT',e,.5),1.7,a.outputs[1]),1:.40,2:.60},interpolation_type='SMOOTHSTEP').outputs[0]; inv=n.m('SUBTRACT',1.,s)
        r=n.mix(1.,a.outputs[0],n.ramp(g,[(.30,rock_var[0]),(.5,(1,1,1)),(.70,rock_var[1])]),'MULTIPLY'); c=n.mix(s,r,snowcol)
        hh=n.m('MULTIPLY_ADD',g,.22,h); bp=n('ShaderNodeBump',{'Height':hh,'Distance':n.m('MULTIPLY',n.m('MULTIPLY_ADD',inv,34.,7.),bump/P_scale),'Strength':.9})
        return bsdf(n,c,n.m('MULTIPLY_ADD',s,-.3,.92),bp.outputs[0],.25)
    return m
