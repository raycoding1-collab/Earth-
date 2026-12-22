"""Per-frame volumetrics composited against the Cycles depth buffer."""
import numpy as np, math
from numba import njit, prange
from nm import s3, s2, hg, sst, pn, fbm
F=np.float32
@njit(fastmath=True)
def dens(kind,t,x,y,z,P,time,hi):
    """P: z0,z1,L,cov,wx,wy,extra0,extra1"""
    z0,z1,L,cov=P[0],P[1],P[2],P[3];ho=0.
    if P.shape[0]>8:   # flight corridor: cloud is eroded, not cut, around the camera's path
        ax,ay,az=P[11]-P[8],P[12]-P[9],P[13]-P[10];q=((x-P[8])*ax+(y-P[9])*ay+(z-P[10])*az)/(ax*ax+ay*ay+az*az);q=min(1.,max(-.3,q));r=math.sqrt((x-P[8]-q*ax)**2+(y-P[9]-q*ay)**2+((z-P[10]-q*az)*1.25)**2)+(s3(t,x/900.,y/900.,z/900.,0)-.49)*900.;ho=1-sst(P[14]*.55,P[14]*1.7,r)
    x+=P[4]*time;y+=P[5]*time
    if kind==0:      # sea of cloud: billowing top surface
        lo=s3(t,x/(L*3.1),y/(L*3.1),.31,0)-.49;zt=z1+P[6]*lo*4.;h=(z-z0)/(zt-z0)
        if h>1.35 or h<0: return 0.
        b=s3(t,x/L,y/L,z/L*1.35+.1,0)-.49;d=(1-h)*2.2+b*7.-1.+cov*2
        if d<=0: return 0.
        if hi: d-=(s3(t,x/(L*.27),y/(L*.27),z/(L*.22)+time*.004,1))*1.15*min(1.,1.6-d*.5) if d<3 else 0.
        return min(1.,max(0.,d*.9))
    if kind==1:      # patchy ground mist, soft top
        h=(z-z0)/(z1-z0)
        if h>1 or h<0: return 0.
        b=(s3(t,x/L,y/L,z/L*2.+.1,0)-.49)*5.5+(s3(t,x/(L*.31),y/(L*.31),z/(L*.2)-time*.006,1)-.48)*-1.2;d=b+cov*2-1+(1-h)*.9
        return min(1.,max(0.,d))*(1-h)**1.2*sst(0.,.06,h)
    if kind==2:      # cumulus field
        h=(z-z0)/(z1-z0)
        if h>1 or h<0: return 0.
        lo=s3(t,x/(L*2.7),y/(L*2.7),.77,0)-.49;b=s3(t,x/L,y/L,z/L+.1,0)-.49;d=(b*5+lo*6.+cov*2-1)-h*h*1.1-max(0.,.08-h)*9-ho*3.2
        if d<=0: return 0.
        if hi: d-=s3(t,x/(L*.23),y/(L*.23),z/(L*.23),1)*.75*(1-.5*h)
        return min(1.,max(0.,d*2.2))
    return 0.
@njit(parallel=True,fastmath=True)
def march(kind,t,cam,R,tanx,tany,Z,sun,sc,am,ab,sh,shp,P,sig,steps,Ld,far,haze,sky,time,seed,g):
    """returns (H,W,4): inscatter rgb + transmittance. sh: terrain shadow-height map, shp=(ext,res)"""
    H,W=Z.shape;out=np.empty((H,W,4),F);z0=P[0];ztop=P[1]+(P[6]*2.6 if kind==0 else 0.);SW=sky.shape[1];SH=sky.shape[0]
    for j in prange(H):
        for i in range(W):
            a=((i+.5)/W*2-1)*tanx;b=(1-(j+.5)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1)
            dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
            tmax=min(Z[j,i]/n,far);t0=0.;t1=tmax
            if abs(dz)>1e-6:
                q0=(z0-cam[2])/dz;q1=(ztop-cam[2])/dz
                if q0>q1: q0,q1=q1,q0
                t0=max(t0,q0);t1=min(t1,q1)
            elif cam[2]<z0 or cam[2]>ztop: t1=-1.
            c0=c1=c2=0.;tr=1.
            if t1>t0:
                mu=dx*sun[0]+dy*sun[1]+dz*sun[2];p0=.75*hg(mu,g)+.25*hg(mu,-.25);p1=.7*hg(mu,g*.55)+.3*hg(mu,-.1);p2=.0796
                ig=52.9829189*((.06711056*(i+5.588238*seed)+.00583715*(j+5.588238*seed))%1.);ig=ig%1.
                span=t1-t0;tp=t0;ss=0.;az=(math.atan2(dy,dx)/math.pi+1)*.5*SW;hz=SH*.5-SH*.006
                tt=t0;k=0;rel=.62/steps;mn=span/(steps*5.)*0+P[2]*.003;empty=0
                while tt<t1 and k<24000:
                    ds=max(mn,(tt*rel))*(1. if empty<3 else 2.2);tj=tt+ds*ig
                    x=cam[0]+dx*tj;y=cam[1]+dy*tj;z=cam[2]+dz*tj;d=dens(kind,t,x,y,z,P,time,True);tt+=ds;k+=1
                    if tj>t1: break
                    if d<=.002: empty+=1;continue
                    empty=0
                    lit=1.
                    if shp[0]>0:
                        s=s2(sh,(x+shp[0]*.5)/shp[1],(shp[0]*.5-y)/shp[1]);lit=sst(-60.,90.,z-s)
                    tau=0.
                    if lit>.01:
                        lp=0.
                        for q in range(6):
                            l1=Ld*((q+1)/6.)**2;lm=(lp+l1)*.5;tau+=dens(kind,t,x+sun[0]*lm,y+sun[1]*lm,z+sun[2]*lm,P,time,q<2)*(l1-lp);lp=l1
                    tau*=sig;L=(p0*math.exp(-tau)+.55*p1*math.exp(-tau*.35)+.32*p2*math.exp(-tau*.1))*lit*6.2832
                    hh=min(1.,max(0.,(z-z0)/(P[1]-z0)));e=d*sig*ds;w=tr*(1-math.exp(-e));hf=math.exp(-tj*haze)
                    for c in range(3):
                        sk=s2(sky[:,:,c],az,hz);ao=.25+.75*hh*hh;v=(sc[c]*L*.5+am[c]*ao*(1-.45*d)+ab[c]*(1-hh)*.5)*hf+sk*(1-hf)
                        if c==0:c0+=w*v
                        elif c==1:c1+=w*v
                        else:c2+=w*v
                    tr*=math.exp(-e)
                    if tr<.01: tr=0.;break
            out[j,i,0]=c0;out[j,i,1]=c1;out[j,i,2]=c2;out[j,i,3]=tr
    return out
@njit(parallel=True,fastmath=True)
def upsample(lo,Zl,Z):
    """joint-bilateral 2x upsample guided by depth"""
    H,W=Z.shape;h,w,_=lo.shape;o=np.empty((H,W,4),F)
    for j in prange(H):
        y=(j+.5)*h/H-.5;iy=int(math.floor(y));fy=y-iy
        for i in range(W):
            x=(i+.5)*w/W-.5;ix=int(math.floor(x));fx=x-ix;s=0.;a=b=c=d=0.;zc=1/max(Z[j,i],1.)
            for v in range(-1,3):
                for u in range(-1,3):
                    q=min(max(iy+v,0),h-1);p=min(max(ix+u,0),w-1);k=math.exp(-((v-fy)**2+(u-fx)**2)*.33)*(1e-5+math.exp(-abs(1/max(Zl[q,p],1.)-zc)/zc*14));s+=k;a+=k*lo[q,p,0];b+=k*lo[q,p,1];c+=k*lo[q,p,2];d+=k*lo[q,p,3]
            o[j,i,0]=a/s;o[j,i,1]=b/s;o[j,i,2]=c/s;o[j,i,3]=d/s
    return o
@njit(parallel=True,fastmath=True)
def sky_view(sky,R,tanx,tany,H,W,rot):
    o=np.empty((H,W,sky.shape[2]),F);SH,SW,C=sky.shape
    for j in prange(H):
        for i in range(W):
            a=((i+.5)/W*2-1)*tanx;b=(1-(j+.5)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1)
            dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
            u=((math.atan2(dy,dx)+rot)/math.pi+1)*.5%1.*SW-.5;v=(.5-math.asin(min(1.,max(-1.,dz)))/math.pi)*SH-.5;v=min(max(v,0.),SH-1.001);iu=int(math.floor(u));iv=int(v);u-=iu;v-=iv;i1=(iu+1)%SW;iu%=SW
            for c in range(C): o[j,i,c]=(sky[iv,iu,c]*(1-u)+sky[iv,i1,c]*u)*(1-v)+(sky[iv+1,iu,c]*(1-u)+sky[iv+1,i1,c]*u)*v
    return o

@njit(parallel=True,fastmath=True)
def cirrus(bg,R,tanx,tany,sun,sc,t,amt,cov,stretch,seed):
    """thin high cloud painted on a plane overhead, lit by the sun's own colour"""
    H,W,_=bg.shape;o=bg.copy()
    for j in prange(H):
        for i in range(W):
            a=((i+.5)/W*2-1)*tanx;b=(1-(j+.5)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1)
            dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
            if dz<=.004: continue
            q=1/(dz+.035);x=dx*q*stretch[0]+t*.006;y=dy*q*stretch[1];wx=fbm(x*.6,y*.6,seed,3);wy=fbm(x*.6+7,y*.6+3,seed,3)
            f=fbm(x*.55+wx*1.1,y*.55+wy*1.1,seed+2.,7,.56);m=fbm(x*.17+3.,y*.17,seed+9.,3);k=sst(-.05,.75,f*.8+m*.9+cov-.5)*amt*sst(.004,.05,dz)
            mu=dx*sun[0]+dy*sun[1]+dz*sun[2];p=.09+.5*hg(mu,.75)+.10*hg(mu,.3)
            for c in range(3): o[j,i,c]=bg[j,i,c]*(1-k*.55)+k*sc[c]*p
    return o
@njit(parallel=True,fastmath=True)
def cirrus_eq(bg,sun,sc,t,amt,cov,stretch,seed):
    """thin high cloud painted on a plane overhead, lit by the sun's own colour"""
    H,W,_=bg.shape;o=bg.copy()
    for j in prange(H//2):
        for i in range(W):
            a=((i+.5)/W*2-1)*math.pi;b=math.pi*(.5-(j+.5)/H)
            dx=math.cos(b)*math.cos(a);dy=math.cos(b)*math.sin(a);dz=math.sin(b)
            if dz<=.004: continue
            q=1/(dz+.035);x=dx*q*stretch[0]+t*.006;y=dy*q*stretch[1];wx=fbm(x*.6,y*.6,seed,3);wy=fbm(x*.6+7,y*.6+3,seed,3)
            f=fbm(x*.55+wx*1.1,y*.55+wy*1.1,seed+2.,7,.56);m=fbm(x*.17+3.,y*.17,seed+9.,3);k=sst(-.05,.75,f*.8+m*.9+cov-.5)*amt*sst(.004,.05,dz)
            mu=dx*sun[0]+dy*sun[1]+dz*sun[2];p=.09+.5*hg(mu,.75)+.10*hg(mu,.3)
            for c in range(3): o[j,i,c]=bg[j,i,c]*(1-k*.55)+k*sc[c]*p
    return o
