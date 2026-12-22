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
        th2=th-mw*(.05 if sc<100 else (.20 if sc<200 else .42));x=dx*sc;y=dy*sc;z=dz*sc;i=math.floor(x);j=math.floor(y);k=math.floor(z);h=nm._h(int(i),int(j),int(k))
        if (h&4095)/4096.>th2:
            a=x-i-.3-.4*((h>>20)&15)/15.;c=y-j-.3-.4*((h>>24)&15)/15.;d=z-k-.5;q=((h>>12)&255)/255.;v=br*(.12+q**6*4.2)*math.exp(-(a*a+c*c+d*d)*wd);t=((h>>16)&255)/255.;r+=v*(.8+.4*t);g+=v*.95;b+=v*(1.25-.45*t)
    return r,g,b
@njit(fastmath=True)
def dust(l,b,wd):
    """the Great Rift: one long, forking, feathered lane that follows the band"""
    c1=.012+.040*fbm(l*2.1+4.,.3,2.,3);w1=.017+.016*fbm(l*3.7+9.,1.3,5.,3)+.010*math.exp(-l*l*5);c2=c1-.052-.035*fbm(l*3.+1.,7.3,2.,3);f=.55*fbm(l*13.,b*22.,1.7,6,.62)+.35*fbm(l*38.,b*60.,3.1,5,.6);t=(1-abs(fbm(l*9.+b*8.,b*20.-l*3.,6.2,5,.55))*3.2)
    a=math.exp(-((b-c1)/w1)**2);k=.62*math.exp(-((b-c2)/(w1*.62))**2)*sst(-.45,.5,fbm(l*4.,2.,8.,3)+.15);h=math.exp(-(b/(wd*.95))**2);return min(1.,(.62*sst(.12,1.02,(a+k)*(.86+f*1.25)+h*(.36*max(0.,t)*max(0.,t)+.55*f+.04))+.38*sst(.02,1.0,(a+k)*(.95+f*.9)+h*(.45*f+.05))))
@njit(fastmath=True)
def milky(dx,dy,dz,A,C):
    """A: galactic pole, C: galactic centre direction -> brightness, warmth, nebula, star density"""
    b=dx*A[0]+dy*A[1]+dz*A[2];c=dx*C[0]+dy*C[1]+dz*C[2];ex=A[1]*C[2]-A[2]*C[1];ey=A[2]*C[0]-A[0]*C[2];ez=A[0]*C[1]-A[1]*C[0];l=math.atan2(dx*ex+dy*ey+dz*ez,c);b+=.010*fbm(l*3.,b*4.,.7,3)
    cp=math.exp(-(l/.95)**2);wd=.070+.045*cp;g=.60*math.exp(-(b/wd)**2)+.40*math.exp(-abs(b)/(wd*1.35));cl=fbm(l*5.,b*9.,4.4,5,.55);fi=fbm(l*30.,b*42.,9.1,5,.62);bul=math.exp(-((l/.30)**2+(b/.125)**2))
    d=dust(l,b,wd);v=(g*(.22+.62*cp)*(1+.85*cl+.55*fi)+bul*1.15*(1+.40*cl+.42*fi));v=max(0.,v);hn=sst(.52,.90,fbm(l*21.+3.,b*21.,5.,5,.6)+.16)*math.exp(-(b/(wd*.8))**2)*.10
    return v*(1-.88*d),min(1.,bul*1.35+.18*cp+.35*d),hn*(1-d),v*(1-.80*d)
@njit(fastmath=True)
def grit(dx,dy,dz,m):
    """unresolved star clouds: thousands of faint suns where the band is bright, scattered with no trace of a lattice"""
    o=0.
    for sc,am,wd in ((420.,1.123,17.),(790.,0.218,7.)):
        if sc<500: x=(dx*.36+dy*.48-dz*.80)*sc;y=(-dx*.80+dy*.60)*sc;z=(dx*.48+dy*.64+dz*.60)*sc
        else: x=(dx*.60-dy*.64+dz*.48)*sc;y=(dy*.60+dz*.80)*sc;z=(-dx*.80-dy*.48+dz*.36)*sc
        i0=math.floor(x-.5);j0=math.floor(y-.5);k0=math.floor(z-.5)
        for n in range(8):
            i=i0+(n&1);j=j0+((n>>1)&1);k=k0+(n>>2);h=nm._h(int(i)+77,int(j)-31,int(k)+5)
            if (h&1023)/1024.<.75*m: g=nm._h(int(j)+913,int(k)-57,int(i)+211);a=x-i-(g&255)/255.;c=y-j-((g>>8)&255)/255.;d=z-k-((g>>16)&255)/255.;q=((h>>12)&255)/255.;o+=am*(.15+q**4*2.2)*math.exp(-(a*a+c*c+d*d)*wd)
    return o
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
    if mg>0: v,wm,hn,sd=milky(x,dy,z,A,C);u=v*(.70+2.9*grit(x,dy,z,min(1.,sd*1.1)));r=mg*(u*(.80+.46*wm)+hn*.9)*ex;g=mg*(u*(.90+.02*wm)+hn*.2)*ex;b=mg*(u*(1.26-.56*wm)+hn*.45)*ex;v=sd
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
