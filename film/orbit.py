"""Earth from space: physically based atmosphere, clouds, city lights, ocean glint, aurora. Pure numba."""
import numpy as np, math, os, cv2
from numba import njit, prange
import nm, shots as S
from nm import T, RG, RT, fbm, pn, sst, scatter, _hit, hg
F=np.float32; ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
LIN=np.array([ (c/255/12.92 if c/255<.04045 else ((c/255+.055)/1.055)**2.4) for c in range(256)],F)
@njit(fastmath=True)
def tx(im,u,v,c,lin):
    H,W,_=im.shape;x=u*W-.5;y=min(max(v*H-.5,0.),H-1.001);i=int(math.floor(x));j=int(y);x-=i;y-=j;a=i%W;b=(i+1)%W
    p,q,r,s=im[j,a,c],im[j,b,c],im[j+1,a,c],im[j+1,b,c]
    return (lin[p]*(1-x)+lin[q]*x)*(1-y)+(lin[r]*(1-x)+lin[s]*x)*y
@njit(fastmath=True)
def cub(im,u,v):
    """B-spline lookup of the cloud map (no pixel blocks)"""
    H,W,_=im.shape;x=(u%1.)*W-.5;y=min(max(v*H-.5,1.),H-3.);i=int(math.floor(x));j=int(math.floor(y));a=x-i;b=y-j;o=0.
    for q in range(4):
        wy=(1-b)**3/6 if q==0 else ((3*b**3-6*b*b+4)/6 if q==1 else ((-3*b**3+3*b*b+3*b+1)/6 if q==2 else b**3/6))
        for p in range(4):
            wx=(1-a)**3/6 if p==0 else ((3*a**3-6*a*a+4)/6 if p==1 else ((-3*a**3+3*a*a+3*a+1)/6 if p==2 else a**3/6));o+=wx*wy*im[j-1+q,(i-1+p)%W,0]
    return o/255.
@njit(fastmath=True)
def cloud(cl,x,y,z,det):
    """satellite cloud map, warped into swirls and eroded into cells; returns cover and a height for relief"""
    wx=fbm(x*9,y*9,z*9,3)*.011;wy=fbm(x*9+5,y*9,z*9+3,3)*.011;vx=fbm(x*62+wx*90,y*62,z*62+9,min(det,5),.55)*.0034;vy=fbm(x*62+7,y*62+wy*90,z*62,min(det,5),.55)*.0034
    m=cub(cl,math.atan2(y+wy+vy,x+wx+vx)/6.2831853+.5,.5-math.asin(min(1.,max(-1.,z+wx*.7+vx*.8)))/3.14159265)
    f=fbm(x*38+(wx+vx)*60,y*38+(wy+vy)*60,z*38,det,.62);g=fbm(x*11,y*11,z*11+4,3);b=0.
    if det>4: b=min(1.,abs(fbm(x*150+vx*300,y*150+vy*300,z*150,det-2,.56))*2.6)-.42
    h=m*1.55+f*.80*min(1.,m*4.2+.14)+b*.30*min(1.,m*3.2+.06)+max(0.,g+.03)*.95*(.36+f+b*.5);return sst(.17,.96,h),h
@njit(fastmath=True)
def stars(dx,dy,dz):
    s=0.
    for sc,th,br in ((90.,.985,1.),(210.,.975,.38)):
        x=dx*sc;y=dy*sc;z=dz*sc;i=math.floor(x);j=math.floor(y);k=math.floor(z);h=nm._h(int(i),int(j),int(k))
        if (h&4095)/4096.>th:
            a=x-i-.5;b=y-j-.5;c=z-k-.5;q=((h>>12)&255)/255.;s+=br*(.15+q**5*3.5)*math.exp(-(a*a+b*b+c*c)*(95 if sc<100 else 60))
    return s
@njit(fastmath=True)
def aurora(x,y,z,h,t,ax):
    """emission at a point (unit sphere coords) at altitude h (m); oval around magnetic pole ax"""
    m=math.acos(min(1.,max(-1.,x*ax[0]+y*ax[1]+z*ax[2])))*57.29578
    if m<12. or m>31.: return 0.,0.,0.
    w=fbm(x*7+t*.02,y*7,z*7,4)*3.6+fbm(x*26,y*26-t*.05,z*26,3)*.75;r=g=b=0.
    for k in range(3):
        c=19.6+k*1.5+w*(1+.25*k);d=(m-c)/(.16+.10*k);e=math.exp(-d*d)*(1.,.6,.35)[k]
        if e<.004: continue
        ray=.45+.9*max(0.,fbm(x*150+k,y*150,z*150+t*.12,2)+.35);e*=ray
        lo=sst(92e3,108e3,h);gr=lo*math.exp(-(h-105e3)/38e3);rd=sst(120e3,210e3,h)*math.exp(-max(0.,h-200e3)/42e3)*(1-sst(260e3,338e3,h))*.15;bl=sst(88e3,96e3,h)*math.exp(-abs(h-98e3)/9e3)*.5
        r+=e*(gr*.09+rd*.8+bl*.7);g+=e*(gr*1.+rd*.12);b+=e*(gr*.36+rd*.75+bl*.6)
    return r,g,b
@njit(parallel=True,fastmath=True)
def render(H,W,ss,cam,R,tanx,tany,sun,L,E,day,box,wd,night,cl,lin,ngain,sgain,ag,ax,t,seed,air):
    o=np.zeros((H,W,3),F);r0=math.sqrt(cam[0]**2+cam[1]**2+cam[2]**2);pxa=2*tanx/W
    for j in prange(H):
        for i in range(W):
            for q in range(ss*ss):
                a=((i+(q%ss+.5)/ss)/W*2-1)*tanx;b=(1-(j+(q//ss+.5)/ss)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1)
                dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
                bq=cam[0]*dx+cam[1]*dy+cam[2]*dz;mu=bq/r0;d2=r0*r0-bq*bq;hit=bq<0 and d2<RG*RG;c0=c1=c2=0.;tn=0.;tf=0.
                if d2<RT*RT and (bq<0 or r0<RT):
                    s=math.sqrt(RT*RT-d2);tn=max(0.,-bq-s);tf=-bq+s
                if hit:
                    tf=-bq-math.sqrt(RG*RG-d2);x=(cam[0]+dx*tf)/RG;y=(cam[1]+dy*tf)/RG;z=(cam[2]+dz*tf)/RG;lon=math.atan2(y,x)*57.2957795;lat=math.asin(min(1.,max(-1.,z)))*57.2957795
                    ms=x*sun[0]+y*sun[1]+z*sun[2];u=(lon-box[0])/(box[1]-box[0]);v=(box[3]-lat)/(box[3]-box[2])
                    if 0<u<1 and 0<v<1: p0=tx(day,u,v,0,lin);p1=tx(day,u,v,1,lin);p2=tx(day,u,v,2,lin)
                    else: uu=lon/360+.5;vv=.5-lat/180;p0=tx(wd,uu,vv,0,lin);p1=tx(wd,uu,vv,1,lin);p2=tx(wd,uu,vv,2,lin)
                    oc=sst(.004,.022,p2-p0*1.02);lod0=min(10,max(3,int(1.+math.log(1./(38.*tf*pxa/max(.06,-(x*dx+y*dy+z*dz))/RG))*1.442695)))
                    lum=.3*p0+.6*p1+.1*p2;k0=max(0.,lum+(p0-lum)*1.35)*1.25;k1=max(0.,lum+(p1-lum)*1.25)*1.2;k2=max(0.,lum+(p2-lum)*1.2)*1.12
                    k0=k0*(1-oc)+oc*min(k0,.02)*.5;k1=k1*(1-oc)+oc*(.004+min(k1,.06)*.75);k2=k2*(1-oc)+oc*(.014+min(k2,.12)*.85)
                    if lod0>5: dn=1+(1-oc)*(.55*fbm(x*420,y*420,z*420,lod0-3,.62)+.30*fbm(x*90,y*90,z*90,4));k0*=dn;k1*=dn;k2*=dn
                    # tangent-plane sun direction for cloud relief + shadows
                    sx=sun[0]-x*ms;sy=sun[1]-y*ms;sz=sun[2]-z*ms;sl=math.sqrt(sx*sx+sy*sy+sz*sz)+1e-6;st=min(6.,1/max(ms,.03));fp=tf*pxa/max(.06,-(x*dx+y*dy+z*dz))/RG;lod=min(10,max(3,int(1.+math.log(1./(38.*fp))*1.442695)));cc,h0=cloud(cl,x,y,z,lod);e1=max(.0006,fp*1.5);_c,h1=cloud(cl,x+sx/sl*e1,y+sy/sl*e1,z+sz/sl*e1,lod);e2=.0010*st;cs,_h=cloud(cl,x+sx/sl*e2,y+sy/sl*e2,z+sz/sl*e2,max(3,lod-2))
                    day_=max(0.,ms);cr=min(1.7,max(.22,1+math.tanh((h0-h1)*(.0011/e1)**.5*2.1*min(2.5,st*.6))*.95))*(.80+.22*min(1.2,h0))
                    hx=sun[0]-dx;hy=sun[1]-dy;hz=sun[2]-dz;hl=math.sqrt(hx*hx+hy*hy+hz*hz);nh=max(0.,(x*hx+y*hy+z*hz)/hl);nv=max(.02,-(x*dx+y*dy+z*dz));fr=.02+.98*(1-nv)**5;gl=(nh**700*1.5+nh**110*.36)*(1+.35*fbm(x*60,y*60,z*60,3))*fr/(4*nv)*2.2*oc;gl=gl/(1+gl*.9)
                    nx=tx(night,lon/360+.5,.5-lat/180,0,lin);ny=tx(night,lon/360+.5,.5-lat/180,1,lin)
                    dk=sst(.02,-.10,ms);nl=max(0.,nx-.012)*dk*ngain*(1-cc*.75)
                    if nl>0: nl*=max(0.,.25+3.2*max(0.,fbm(x*900,y*900,z*900,3))+1.6*max(0.,pn(x*2600,y*2600,z*2600)))
                    tw=min(1.,max(0.,(ms+.12)/.25))*.010
                    for c in range(3):
                        ts=T(L,RG+1200,ms,c)*E;tc=T(L,RG+9000,ms+.012,c)*E;alb=k0 if c==0 else (k1 if c==1 else k2);amb=tw*E*(.6,.8,1.25)[c]
                        g=alb*(ts*day_*(1-.72*cs)*.3183+amb)+gl*ts*(1-cc);cv=.80*(tc*(max(0.,ms+.03)*.3183+.012*(ms>-.05))*cr+amb*1.2)
                        val=g*(1-cc)+cv*cc+nl*(1.,.62,.30)[c]
                        if c==0:c0=val
                        elif c==1:c1=val
                        else:c2=val
                elif sgain>0: st_=stars(dx,dy,dz)*sgain;c0=st_*1.;c1=st_*.97;c2=st_*1.05
                if tf>tn:
                    ox=cam[0]+dx*tn;oy=cam[1]+dy*tn;oz=cam[2]+dz*tn;ns=20 if hit else 28
                    # uniform steps matter at the limb: reuse scatter piecewise from both ends of the tangent point
                    if hit: G=scatter(L,ox+dx*(tf-tn),oy+dy*(tf-tn),oz+dz*(tf-tn),-dx,-dy,-dz,sun[0],sun[1],sun[2],tf-tn,1.,ns,-.78)
                    if hit: # light travels surface->camera; looking down, less haze veils the ground
                        hz_=1-air*sst(.10,.50,nv);G=(G[0]*hz_,G[1]*hz_,G[2]*hz_,G[3],G[4],G[5])
                    if hit: # light travels surface->camera: transmittance symmetric, inscatter re-weighted
                        c0=c0*G[3]+G[0]*E*(.35+.65*G[3]);c1=c1*G[4]+G[1]*E*(.35+.65*G[4]);c2=c2*G[5]+G[2]*E*(.35+.65*G[5])
                    else:
                        tm=max(tn,-bq);mx=cam[0]+dx*tm;my=cam[1]+dy*tm;mz=cam[2]+dz*tm
                        A=scatter(L,mx,my,mz,-dx,-dy,-dz,sun[0],sun[1],sun[2],max(1.,tm-tn),1.,ns//2,-.78);B=scatter(L,mx,my,mz,dx,dy,dz,sun[0],sun[1],sun[2],max(1.,tf-tm),1.,ns//2)
                        c0=c0*A[3]*B[3]+(A[0]*(.4+.6*A[3])+B[0]*A[3])*E;c1=c1*A[4]*B[4]+(A[1]*(.4+.6*A[4])+B[1]*A[4])*E;c2=c2*A[5]*B[5]+(A[2]*(.4+.6*A[5])+B[2]*A[5])*E
                if ag>0:
                    ra=RG+340e3
                    if d2<ra*ra and (bq<0 or r0<ra):
                        s=math.sqrt(ra*ra-d2);a0=max(0.,-bq-s);a1=(-bq-math.sqrt(RG*RG-d2)) if hit else -bq+s;N=110;jt=((52.98*((.06711*i+.00584*(j+q*37)+seed*.618)%1.))%1.);dl=(a1-a0)/N
                        for k in range(N):
                            tt=a0+(k+jt)*dl;x=cam[0]+dx*tt;y=cam[1]+dy*tt;z=cam[2]+dz*tt;r=math.sqrt(x*x+y*y+z*z);h=r-RG
                            if h<86e3: continue
                            au=aurora(x/r,y/r,z/r,h,t,ax);wa=ag*dl*1e-6;c0+=au[0]*wa;c1+=au[1]*wa;c2+=au[2]*wa
                # sun disc seen through the air
                m=dx*sun[0]+dy*sun[1]+dz*sun[2]
                if not hit and m>.99985:
                    for c in range(3):
                        tr=1.
                        if d2<RT*RT and bq<0: h=max(0.,math.sqrt(d2)-RG);l=math.exp(-h/8000);tr=math.exp(-(nm.BR[c]*l*7.2e5+nm.BM*math.exp(-h/1200)*2.8e5+nm.BO[c]*max(0.,1-abs(h-25000)/15000)*4e5))
                        v=900*tr*sst(.99985,.99991,m)
                        if c==0:c0+=v
                        elif c==1:c1+=v
                        else:c2+=v
                w=1./(ss*ss);o[j,i,0]+=c0*w;o[j,i,1]+=c1*w;o[j,i,2]+=c2*w
    return o
def ll(lat,lon): a,b=np.radians(lat),np.radians(lon); return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
def enu(lat,lon): u=ll(lat,lon); e=np.cross([0,0,1.],u); e/=np.linalg.norm(e); return e,np.cross(u,e),u
def aim(lat,lon,az,el): e,n,u=enu(lat,lon); a,b=np.radians(az),np.radians(el); return (e*np.sin(a)+n*np.cos(a))*np.cos(b)+u*np.sin(b)
def basis(f,up,roll=0.):
    r=np.cross(f,up); r/=np.linalg.norm(r); u=np.cross(r,f); c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll)); return np.stack([r*c+u*s,u*c-r*s,-f],1)
class Orbit:
    def __init__(s):
        r=lambda n: cv2.imread(f'{ROOT}/data/{n}',1)[:,:,::-1].copy(); s.day=r('earth_asia.jpg'); s.wd=r('earth_world.jpg'); s.night=r('night.jpg'); s.cl=r('clouds.jpg')[:,:,:1].copy(); s.L=nm.trans_lut(1.)
    def frame(s,P,H,W,ss,seed=0):
        th=S.SENS/2/P['lens']; return render(H,W,ss,P['pos'],P['R'],th,th*H/W,P['sun'],s.L,20.,s.day,np.array([60.,130.,-5.,55.]),s.wd,s.night,s.cl,LIN,P.get('night',2.),P.get('stars',.5),P.get('aur',0.),ll(80.7,-72.7),P.get('t',0.),seed,P.get('air',.42))
