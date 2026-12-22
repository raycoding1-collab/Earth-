"""Reine, Lofoten: skimming a black fjord toward lamplit cabins as the aurora breaks open."""
import numpy as np, os
import shots as S
D=os.path.join(S.__file__.rsplit('/',1)[0],'..','cache','lofoten'); MOON=(24.,150.); AZ=np.radians(90-262.); SEA=40.4
def cam(t):
    u=t/16.; p=S.cr([(4600,1560,76),(4130,1380,57),(3640,1180,66),(3230,960,92)],u)+S.drift(t,9,.8); g=S.cr([(500,150,300),(400,150,350),(350,250,500),(500,520,1050)],u); return p,S.look(p,g,1.4*np.sin(t*.27)),22.
SHOT=dict(name='lofoten',dur=16.,cam=cam,spp=48,near=.5,ex=1.5)
AG=lambda t:.95*(.55+.45*S.ss(t/6.))
def dome(t,H,W,stars=0.):
    import night; A=np.array([.5,.62,.6]);A/=np.linalg.norm(A);C=np.cross(A,[0.3,-.9,.1]);C/=np.linalg.norm(C); o=night.eq(H,W,t,A,C,stars,.02,AG(t),70,0.,AZ); el=np.pi*(.5-(np.arange(H)+.5)/H); b=np.exp(-np.maximum(el,0)*2.6)[:,None,None]; o+=np.array([.0065,.0105,.021],'f4')*.55+b.astype('f4')*np.array([.010,.020,.024],'f4')*.8; o[H//2:]=o[H//2-1:H//2]*.5; return o
def houses(d,seed=5):
    """red rorbuer on the skerries: each gets warm windows and a snowy roof"""
    import trees, nm; m=trees.M(); r=np.random.RandomState(seed); w=trees.M()
    from scipy import ndimage as nd
    sea=d.h<SEA+.5; ds=nd.distance_transform_edt(~sea)*d.res; n=60000; px,py=r.uniform(1200,4300,n),r.uniform(-900,2400,n); u,v=d.uv(px,py); dd=nm.bicubic(ds.astype('f4')[:,:,None],u,v)[:,0]; zz=d.z(px,py); s=d.slope(px,py); ok=np.where((dd>3)&(dd<34)&(zz<SEA+9)&(s<.45))[0]; P=[]
    path=np.array([cam(t)[0] for t in np.linspace(0,16,40)])
    for i in ok:
        q=np.array([px[i],py[i]]); 
        if all(np.hypot(*(q-o[:2]))>15 for o in P) and np.hypot(path[:,0]-q[0],path[:,1]-q[1]).min()>24: P.append(np.array([q[0],q[1],max(zz[i],SEA+1.6)]))
        if len(P)>=170: break
    for q in P:
        gx=nm.bicubic(ds.astype('f4')[:,:,None],np.array([d.uv(q[0]+9,q[1])[0],d.uv(q[0],q[1]+9)[0],d.uv(q[0],q[1])[0]]),np.array([d.uv(q[0]+9,q[1])[1],d.uv(q[0],q[1]+9)[1],d.uv(q[0],q[1])[1]]))[:,0]; a=np.arctan2(gx[1]-gx[2],gx[0]-gx[2])+np.pi/2+r.randn()*.12; L,B,H_=r.uniform(7,11),r.uniform(5,6.5),r.uniform(3.,4.2); R_=B*.42; c,s_=np.cos(a),np.sin(a); T=lambda v:np.stack([v[:,0]*c-v[:,1]*s_+q[0],v[:,0]*s_+v[:,1]*c+q[1],v[:,2]+q[2]],1)
        l,b=L/2,B/2; V=np.array([[-l,-b,-3],[l,-b,-3],[l,b,-3],[-l,b,-3],[-l,-b,H_],[l,-b,H_],[l,b,H_],[-l,b,H_],[-l,0,H_+R_],[l,0,H_+R_]]); red=np.array([.23,.022,.016])*r.uniform(.8,1.2) if r.rand()<.8 else (np.array([.42,.27,.06]) if r.rand()<.5 else np.array([.5,.5,.48])); m.add(T(V),[[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[3,0,4],[3,4,7],[5,6,9],[7,4,8]],red); e=.45; k=e*R_/b; V=np.array([[-l-e,-b-e,H_-k],[l+e,-b-e,H_-k],[l+e,0,H_+R_],[-l-e,0,H_+R_],[l+e,b+e,H_-k],[-l-e,b+e,H_-k]]); V=np.concatenate([V+[0,0,.32],V]); m.add(T(V),[[0,1,2],[0,2,3],[3,2,4],[3,4,5],[6,8,7],[6,9,8],[9,10,8],[9,11,10],[0,7,1],[0,6,7],[5,4,10],[5,10,11],[1,7,8],[1,8,2],[2,8,10],[2,10,4],[0,3,9],[0,9,6],[3,5,11],[3,11,9]],[.62,.66,.74])
        lit=r.rand()<.86; br=r.uniform(.5,1.6)*lit; nw=int(L/2.6)
        for sd in (-1,1):
            for i in range(nw):
                x=-l+(i+.5)*L/nw; on=br*(r.rand()<.8)*r.uniform(.6,1.3); y=sd*(b+.03)
                for (h0,h1,hw,col,o_) in ((1.0,2.35,.62,[.6,.6,.58,0],0.),(1.1,2.25,.50,[1.,.56,.22,on],.03)): V=np.array([[x-hw,y+sd*o_,h0],[x+hw,y+sd*o_,h0],[x+hw,y+sd*o_,h1],[x-hw,y+sd*o_,h1]]); (w if o_ else m).add(T(V),[[0,1,2],[0,2,3]],col[:3] if not o_ else np.array(col[:3])*on+1e-4)
        for sx in(-1,1): x=sx*(l+.05); on=br*(r.rand()<.7); V=np.array([[x,-.5,1.1],[x,.5,1.1],[x,.5,2.3],[x,-.5,2.3]]); w.add(T(V),[[0,1,2],[0,2,3]],np.array([1.,.56,.22])*on+1e-4)
    print('cabins',len(P)); return m.out(),w.out()
def prep():
    import nm, terr
    from scipy import ndimage as nd
    os.makedirs(D,exist_ok=True); d=terr.Dem('lofoten',.6,2.); c=cam(8.)[0]
    x,y=terr.polar((4350,1430),196,330,14,13000,2600,3000,1.); z=d.z(x,y); sl=d.slope(x,y); X,Y=x*1.,y*1.; sea=nd.gaussian_filter((d.h>SEA+.6).astype('f4'),.7); u,v=d.uv(x,y); l=nm.bicubic(sea[:,:,None],u,v)[:,0].reshape(x.shape)
    k=np.clip(sl*1.2-.4,0,1.1); rg=nm.ridged_a(X/210,Y/210,z/420,6,.55); cg=nm.ridged_a(X/80,Y/80,z/520,5,.55); z=z+k*((rg-.35)*46+(cg-.42)*17)+nm.fbm_a(X/20,Y/20,X*0,6)*2.6*np.clip((l-.4)*2,0,1); z=np.where(l<.5,SEA-3+l*5.,np.maximum(z,SEA+(l-.5)*3.)); n=terr.normals(x,y,z); nz=n[...,2]; det=nm.fbm_a(X/70,Y/70,z/70,6)
    gl=np.clip((.40-cg)*3.5,0,1)*k; snow=np.clip((nz-.53+det*.12+gl*.22+nm.fbm_a(X/420,Y/420,X*0+6,3)*.20)*4.3,0,1); low=np.clip((150-(z-SEA))/70,0,1)*np.clip((.95-sl)*3.5,0,1); snow=np.maximum(snow,low*(.74+.30*nm.fbm_a(X/9,Y/9,X*0+2,5)))*np.clip((z-SEA-1.2)/3.,0,1); rock=np.array([.075,.075,.08])*(1+.5*det[...,None]); terr.save(D+'/t',x,y,z,rock,snow); (v,f,c2),(wv,wf,wc)=houses(d); np.savez(D+'/h.npz',v=v,f=f,c=c2,wv=wv,wf=wf,wc=wc)
    import json,skyio; json.dump(dict(dir=nm.sun_dir(*MOON).tolist(),sun=[.50,.66,1.0]),open(D+'/sky.json','w')); o=dome(8.,256,512); np.save(D+'/sky.npy',np.zeros((1024,1024,3),'f4')+np.array([.004,.007,.013],'f4')); h=np.zeros((256,512,3),'f4')+o[118:127].mean((0,1)); skyio.wexr(D+'/haze.exr',h); skyio.wexr(D+'/world.exr',o[:,::-1])
def prepframe(f):
    import skyio; skyio.wexr(D+f'/w{f:04d}.exr',dome(f/24.,1024,2048,.0)[:,::-1])
def build(b,fr):
    import json; J=json.load(open(D+'/sky.json')); b.set_fog(D+'/haze.exr',[(1/26e3,900.,SEA)],(.8,1.,1.3)); b.world(D+'/world.exr'); b.sun(J['dir'],J['sun'],.6); b.load_grid('T',D+'/t',b.mat('T',b.alpine(1.15,.7,.05,(.80,.85,.92),1.,.6,(45.,230.)))); h=np.load(D+'/h.npz')
    b.mesh('H',h['v'],h['f'],h['c'],b.mat('H',lambda n:b.bsdf(n,n('ShaderNodeVertexColor',layer_name='Col').outputs[0],.7)),False); b.mesh('W',h['wv'],h['wf'],h['wc'],b.mat('W',lambda n:n('ShaderNodeEmission',{0:n('ShaderNodeVertexColor',layer_name='Col').outputs[0],1:7.}),True,True),False)
    b.water('L',lambda n,P:n.ramp(n.noise(P,.01,2,.5),[(.3,(.002,.006,.010)),(.7,(.004,.010,.014))]),[(.22,.075,.35),(1.1,.02,.9),(.045,.16,.15)],16000,SEA,(0,0),.05,.75)
def frame(b,f):
    import bpy; im=[i for i in bpy.data.images if 'world' in i.name or i.name.startswith('w0')][0]; p=D+f'/w{f:04d}.exr'
    if os.path.exists(p): im.filepath=p; im.reload()
def skyfx(c,bg,R,tx,ty,H,W,t):
    import night, cv2; A=np.array([.5,.62,.6]);A/=np.linalg.norm(A);C=np.cross(A,[0.3,-.9,.1]);C/=np.linalg.norm(C); a=night.aur_view(R,tx,ty,H//2,W//2,t,120,AZ,int(t*24)%64); a=cv2.GaussianBlur(cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC),(0,0),1.6*W/1920+.3); s=night.star_view(R,tx,ty,H,W,2,A,C,.42,.02,0.)
    j=(np.arange(H)+.5)/H; el=np.arcsin(np.clip((R[2,1]*(1-j*2)*ty-R[2,2])/np.sqrt(1+((1-j*2)*ty)**2),-1,1)); b=np.exp(-np.maximum(el,0)*2.6)[:,None,None]; return np.maximum(a,0)*AG(t)+s+(np.array([.0065,.0105,.021])*.55+b*np.array([.010,.020,.024])*.8).astype('f4')
