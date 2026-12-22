"""Stars, Milky Way and ground-view aurora for the night shots (numba)."""
import numpy as np, math
from numba import njit, prange
import nm
from nm import fbm, sst, pn
F=np.float32
@njit(fastmath=True)
def star(dx,dy,dz,mw):
    r=g=b=0.
    for sc,th,br,wd in ((70.,.982,1.,120.),(170.,.965,.34,75.),(330.,.93,.13,60.)):
        th2=th-mw*(.05 if sc<100 else .22);x=dx*sc;y=dy*sc;z=dz*sc;i=math.floor(x);j=math.floor(y);k=math.floor(z);h=nm._h(int(i),int(j),int(k))
        if (h&4095)/4096.>th2:
            a=x-i-.3-.4*((h>>20)&15)/15.;c=y-j-.3-.4*((h>>24)&15)/15.;d=z-k-.5;q=((h>>12)&255)/255.;v=br*(.12+q**6*4.2)*math.exp(-(a*a+c*c+d*d)*wd);t=((h>>16)&255)/255.;r+=v*(.8+.4*t);g+=v*.95;b+=v*(1.25-.45*t)
    return r,g,b
@njit(fastmath=True)
def milky(dx,dy,dz,A,C):
    """A: galactic pole, C: galactic centre direction"""
    s=dx*A[0]+dy*A[1]+dz*A[2];c=dx*C[0]+dy*C[1]+dz*C[2];w=fbm(dx*2.2,dy*2.2,dz*2.2,3)*.05;l=s+w;wd=.105+.10*max(0.,c)**3;e=math.exp(-(l/wd)**2);bul=math.exp(-((l*1.5)**2+(1-c)*1.3)*7)
    n=fbm(dx*5,dy*5,dz*5,7,.58);du=fbm(dx*4.2+3,dy*4.2,dz*4.2+8,7,.6);lane=sst(-.05,.42,du+.55*math.exp(-(l/.030)**2)-.18)*math.exp(-(l/.09)**2)
    v=max(0.,e*(.32+.55*max(0.,c))*(1+1.1*n+.35*fbm(dx*38,dy*38,dz*38,4))+bul*1.7*(1+.5*n))*(1-.88*lane);hn=sst(.42,.85,fbm(dx*13,dy*13,dz*13+5,5,.6)+.10)*e*(1-lane)*.16
    return v,min(1.,bul*1.3+.2*max(0.,c)),hn
@njit(fastmath=True)
def aur(dx,dy,dz,t,N,jit):
    """curtains hang along folded lines overhead; km units"""
    if dz<.02: return 0.,0.,0.
    r=g=b=0.;R=6371.;prev=0.
    for i in range(N):
        h=92+(300-92)*((i+jit)/N)**1.45;h2=92+(300-92)*((i+1)/N)**1.45;h1=92+(300-92)*(i/N)**1.45;s=-R*dz+math.sqrt(R*R*dz*dz+2*R*h+h*h);ds=min((h2-h1)/max(dz,.06),140.);x=dx*s;y=dy*s
        wx=fbm(x*.0035+t*.010,y*.0035,1.7,3)*85+fbm(x*.017-t*.035,y*.017,4.1+t*.02,3)*17
        for k in range(4):
            c=(-150.,-28.,62.,190.)[k];d=(x*.42+y*.91*(1. if k%2 else .96)+wx*(1+.22*k)-c);wdt=(5.5,3.2,2.6,8.)[k];u=d/wdt
            if u>3.2 or u<-9: continue
            e=math.exp(-u*u) if u>0 else math.exp(u*.55);along=x*.91-y*.42;ray=.30+1.15*max(0.,fbm(along*.085+k*9,t*.16,d*.02,3)+.30)**1.3;am=sst(-.35,.45,fbm(along*.004+k*3.3,t*.03,k*1.,2))*(.8,1.25,1.,.55)[k];e*=ray*am
            gr=sst(92,106,h)*math.exp(-max(0.,h-106)/29.);rd=sst(135,215,h)*math.exp(-max(0.,h-225)/42.)*.21;pk=sst(91,95,h)*math.exp(-abs(h-97)/4.5)*.55;w=ds*.0105
            r+=e*w*(gr*.10+rd*.85+pk*.75);g+=e*w*(gr+rd*.12+pk*.12);b+=e*w*(gr*.34+rd*.75+pk*.55)
    return r,g,b
@njit(parallel=True,fastmath=True)
def aur_view(R,tanx,tany,H,W,t,N,az,seed):
    o=np.zeros((H,W,3),F);ca=math.cos(az);sa=math.sin(az)
    for j in prange(H):
        for i in range(W):
            a=((i+.5)/W*2-1)*tanx;b=(1-(j+.5)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1);dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
            m=aur(dx*ca+dy*sa,-dx*sa+dy*ca,dz,t,N,((52.98*((.0671*i+.00584*j+seed*.618)%1.))%1.))
            for k in range(3): o[j,i,k]=m[k]
    return o
@njit(parallel=True,fastmath=True)
def star_view(R,tanx,tany,H,W,ss,A,C,sg,mg,rot):
    o=np.zeros((H,W,3),F);cr=math.cos(rot);sr=math.sin(rot)
    for j in prange(H):
        for i in range(W):
            for q in range(ss*ss):
                a=((i+(q%ss+.5)/ss)/W*2-1)*tanx;b=(1-(j+(q//ss+.5)/ss)/H*2)*tany;n=1/math.sqrt(a*a+b*b+1);dx=(R[0,0]*a+R[0,1]*b-R[0,2])*n;dy=(R[1,0]*a+R[1,1]*b-R[1,2])*n;dz=(R[2,0]*a+R[2,1]*b-R[2,2])*n
                c=px(dx,dy,dz,0.,A,C,sg,mg,0.,4,cr,sr,.5)
                for k in range(3): o[j,i,k]+=c[k]/(ss*ss)
    return o
@njit(fastmath=True)
def px(dx,dy,dz,t,A,C,sg,mg,ag,N,cr,sr,jit):
    ex=sst(-.01,.16,dz);x=dx*cr-dz*sr;z=dx*sr+dz*cr;r=g=b=0.
    if mg>0: v,wm,hn=milky(x,dy,z,A,C);r=mg*(v*(.9+.45*wm)+hn*.8)*ex;g=mg*(v*(.92+.08*wm)+hn*.18)*ex;b=mg*(v*(1.15-.35*wm)+hn*.4)*ex
    else: v=0.
    if sg>0: s=star(x,dy,z,min(1.,v*1.2));r+=s[0]*sg*ex;g+=s[1]*sg*ex;b+=s[2]*sg*ex
    if ag>0: s=aur(dx,dy,dz,t,N,jit);r+=s[0]*ag;g+=s[1]*ag;b+=s[2]*ag
    return r,g,b
@njit(fastmath=True)
def px2(dx,dy,dz,t,A,C,sg,mg,ag,N,cr,sr,az):
    q=px(dx,dy,dz,t,A,C,sg,mg,0.,4,cr,sr,.5)
    if ag<=0: return q
    ca=math.cos(az);sa=math.sin(az);m=aur(dx*ca+dy*sa,-dx*sa+dy*ca,dz,t,N,.5);return q[0]+m[0]*ag,q[1]+m[1]*ag,q[2]+m[2]*ag
@njit(parallel=True,fastmath=True)
def eq(H,W,t,A,C,sg,mg,ag,N,rot,az):
    """equirect dome (row 0 = zenith), same azimuth convention as nm.sky_eq"""
    o=np.zeros((H,W,3),F);cr=math.cos(rot);sr=math.sin(rot)
    for j in prange(H//2+2):
        e=math.pi*(.5-(j+.5)/H);s=math.sin(e);c=math.cos(e)
        for i in range(W):
            a=((i+.5)/W*2-1)*math.pi;q=px2(c*math.cos(a),c*math.sin(a),s,t,A,C,sg,mg,ag,N,cr,sr,az)
            for k in range(3): o[j,i,k]=q[k]
    return o
