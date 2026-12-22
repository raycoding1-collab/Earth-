"""Underwater light: one wave field drives the caustics on the reef, the shafts in the water and the surface overhead."""
import math, numpy as np
from numba import njit, prange
from nm import fbm, hg, sst, pn
TILE=14.; F='float32'
def waves(seed=5,n=46):
    """tileable sum of sines: wavevector, amplitude, angular speed, phase"""
    r=np.random.RandomState(seed); W=[]
    while len(W)<n:
        i,j=r.randint(-15,16,2); m=math.hypot(i,j)
        if m<2.2 or m>15: continue
        k=2*math.pi/TILE*np.array([i,j]); K=np.linalg.norm(k); al=.35+.65*max(0,(i*.35+j*.94)/m); W.append([*k,.030*al*(2.6/m)**1.35*(2*math.pi/TILE*2.6)/1.17,math.sqrt(9.81*K),r.rand()*6.283])
    return np.array(W)
@njit(fastmath=True)
def grad(W,x,y,t,lim):
    gx=gy=0.
    for q in range(W.shape[0]):
        kx,ky,a,w,p=W[q]; k=kx*kx+ky*ky; f=1/(1+k*lim*lim); c=a*math.cos(kx*x+ky*y-w*t+p)*f; gx+=c*kx; gy+=c*ky
    return gx,gy
@njit(parallel=True,fastmath=True)
def _g(W,t,n):
    G=np.empty((n,n,2),F); d=TILE/n
    for j in prange(n):
        for i in range(n): G[j,i,0],G[j,i,1]=grad(W,(i+.5)*d,(j+.5)*d,t,0.)
    return G
@njit(fastmath=True)
def _splat(G,n,N,dep,eta):
    o=np.zeros((N,N,3),F); up=N*2//n
    for j in range(N*2):
        for i in range(N*2):
            x=(i+.5)/(N*2)*n-.5; y=(j+.5)/(N*2)*n-.5; ix=int(math.floor(x)); iy=int(math.floor(y)); fx=x-ix; fy=y-iy; i1=(ix+1)%n; j1=(iy+1)%n; ix%=n; iy%=n
            gx=(G[iy,ix,0]*(1-fx)+G[iy,i1,0]*fx)*(1-fy)+(G[j1,ix,0]*(1-fx)+G[j1,i1,0]*fx)*fy; gy=(G[iy,ix,1]*(1-fx)+G[iy,i1,1]*fx)*(1-fy)+(G[j1,ix,1]*(1-fx)+G[j1,i1,1]*fx)*fy
            for c in range(3):
                u=(i+.5)*.5-gx*dep*eta[c]*N/TILE-.5; v=(j+.5)*.5-gy*dep*eta[c]*N/TILE-.5; a=int(math.floor(u)); b=int(math.floor(v)); p=u-a; q=v-b; a1=(a+1)%N; b1=(b+1)%N; a%=N; b%=N
                o[b,a,c]+=.25*(1-p)*(1-q); o[b,a1,c]+=.25*p*(1-q); o[b1,a,c]+=.25*(1-p)*q; o[b1,a1,c]+=.25*p*q
    return o
def caustic(W,t,N=768,dep=6.5):
    import cv2
    a=_splat(_g(W,t,512),512,N,dep,np.array([.246,.250,.255])); p=12; b=np.pad(a,((p,p),(p,p),(0,0)),'wrap'); return cv2.GaussianBlur(b,(0,0),1.3)[p:-p,p:-p]
@njit(fastmath=True)
def wcol(dx,dy,dz,L):
    """scattered daylight arriving from a direction: bright aqua overhead, deep ultramarine below"""
    u=sst(-1.,1.,dz); e=math.exp(-max(0.,-dz)*1.5); m=dx*L[0]+dy*L[1]+dz*L[2]; f=.50+.62*u*u*u+.34*hg(m,.66)*2.
    return (.012+.030*u**3)*f*e, (.098+.30*u**2.6)*f*e*.86, (.245+.40*u**2.2)*f*(.35+.65*e)*.92
def env(L,H=256):
    v,u=np.mgrid[0:H,0:2*H]; z=np.sin((.5-(v+.5)/H)*np.pi); a=((u+.5)/(2*H)*2-1)*np.pi; c=np.sqrt(1-z*z); return _env(c*np.cos(a),c*np.sin(a),z,L)
@njit
def _env(x,y,z,L):
    o=np.empty(x.shape+(3,),F)
    for j in range(x.shape[0]):
        for i in range(x.shape[1]): o[j,i,0],o[j,i,1],o[j,i,2]=wcol(x[j,i],y[j,i],z[j,i],L)
    return o
@njit(parallel=True,fastmath=True)
def surface(W,cam,R,tx,ty,Hh,Ww,t,L,SA,B):
    """the underside of the sea: refracted sky inside Snell's window, mirror of the deep outside it"""
    o=np.empty((Hh,Ww,3),F);
    for j in prange(Hh):
        for i in range(Ww):
            r=g=b=0.
            for q in range(4):
                a=((i+.25+.5*(q%2))/Ww*2-1)*tx; e=(1-(j+.125+.25*q)/Hh*2)*ty; n=1/math.sqrt(a*a+e*e+1); dx=(R[0,0]*a+R[0,1]*e-R[0,2])*n; dy=(R[1,0]*a+R[1,1]*e-R[1,2])*n; dz=(R[2,0]*a+R[2,1]*e-R[2,2])*n; wr,wg,wb=wcol(dx,dy,dz,L)
                if dz<.015: r+=wr; g+=wg; b+=wb; continue
                s=-cam[2]/dz; x=cam[0]+dx*s; y=cam[1]+dy*s; foot=s*2*tx/Ww/dz; gx,gy=grad(W,x,y,t,foot*.5); e1=math.exp(-foot*2.5); e2=math.exp(-foot*7); mz=.45+1.1*sst(-.3,.4,fbm(x*.13,y*.13,t*.05,2)); gx=(gx*1.2+.13*pn(x*2.3,y*1.7,t*.9)*e1+.07*pn(x*5.7,y*4.3,t*1.7)*e2)*mz; gy=(gy*1.2+.13*pn(x*2.3+9,y*1.7,t*.9+5)*e1+.07*pn(x*5.7+4,y*4.3,t*1.7+5)*e2)*mz
                l=1/math.sqrt(gx*gx+gy*gy+1); nx=gx*l; ny=gy*l; nz=-l; c=-(dx*nx+dy*ny+dz*nz); et=1.333; k=1-et*et*(1-c*c)
                m=2*c; rx=dx+m*nx; ry=dy+m*ny; rz=dz+m*nz; qr,qg,qb=wcol(rx,ry,min(rz,0.),L); fr=1.; kr=kg=kb=0.
                if k>-.16:
                    sf=sst(-.16,.20,k); ct=math.sqrt(max(k,.0)); fr=1-(1-.5*(((et*c-ct)/(et*c+ct))**2+((c-et*ct)/(c+et*ct))**2))*sf if k>.012 else 1-sf*.55; h=et*c-ct; vx=et*dx+h*nx; vy=et*dy+h*ny; vz=max(0.,et*dz+h*nz); vl=1/math.sqrt(vx*vx+vy*vy+vz*vz+1e-9); vx*=vl; vy*=vl; vz*=vl; mu=min(1.,vx*SA[0]+vy*SA[1]+vz*SA[2]); sk=(.30+.34*(1-vz)**2.5)*(.62+1.5*sst(-.12,.40,fbm(vx*2.6+3,vy*2.6,vz*1.2,5,.55))); gl=60.*math.exp(-(1-mu)*1100.)+5.*math.exp(-(1-mu)*110.)+.75*math.exp(-(1-mu)*13.)
                    kr=.50*sk+gl; kg=.92*sk+gl*.97; kb=1.22*sk+gl*.86
                T0=math.exp(-s*B[0]); T1=math.exp(-s*B[1]); T2=math.exp(-s*B[2])
                r+=(qr*fr+kr*(1-fr)*.8)*T0+wr*(1-T0); g+=(qg*fr+kg*(1-fr)*.95)*T1+wg*(1-T1); b+=(qb*fr+kb*(1-fr))*T2+wb*(1-T2)
            o[j,i,0]=r*.25; o[j,i,1]=g*.25; o[j,i,2]=b*.25
    return o
@njit(fastmath=True)
def shade(x,y,z,L,MP):
    k=1.
    for m in range(MP.shape[0]):
        q=MP[m]; den=L[0]*q[9]+L[1]*q[10]+L[2]*q[11]
        if abs(den)<.05: continue
        s=((q[0]-x)*q[9]+(q[1]-y)*q[10]+(q[2]-z)*q[11])/den
        if s<0: continue
        hx=x+L[0]*s-q[0]; hy=y+L[1]*s-q[1]; hz=z+L[2]*s-q[2]; u=(hx*q[3]+hy*q[4]+hz*q[5])/q[12]; v=abs(hx*q[6]+hy*q[7]+hz*q[8])/q[12]
        if v>1.1 or u>.6 or u<-.6: continue
        a=min(v,1.); w=.03+.012*s; d=min(min(.43-.655*a**2.15-u,u-(-.47+.245*a+.17*math.sin(math.pi*a**.85))),1-v); k*=1-sst(-w,w,d)
    return k
@njit(parallel=True,fastmath=True)
def shafts(C,cam,R,tx,ty,Z,t,L,B,far,steps,gain,MP):
    """march sunlight that the waves have already focused; MP: mantas (pos, fwd, left, up, half-span) that shade it"""
    H,W=Z.shape; o=np.empty((H,W,4),F); N=C.shape[0]
    for j in prange(H):
        for i in range(W):
            a=((i+.5)/W*2-1)*tx; e=(1-(j+.5)/H*2)*ty; n=1/math.sqrt(a*a+e*e+1); dx=(R[0,0]*a+R[0,1]*e-R[0,2])*n; dy=(R[1,0]*a+R[1,1]*e-R[1,2])*n; dz=(R[2,0]*a+R[2,1]*e-R[2,2])*n; m=min(far,Z[j,i]/n)
            if dz>.001: m=min(m,-cam[2]/dz)
            ds=m/steps; jt=(52.9829189*((.06711056*i+.00583715*j)%1.))%1.; r=g=b=0.; ph=hg(dx*L[0]+dy*L[1]+dz*L[2],.60)*4+.22
            for q in range(steps):
                s=(q+jt)*ds; x=cam[0]+dx*s; y=cam[1]+dy*s; z=-(cam[2]+dz*s); u=x+z*L[0]/L[2]; v=y+z*L[1]/L[2]; big=sst(-.22,.42,fbm(u*.21+t*.03,v*.21,t*.10,2)); u=(u/TILE*N-.5); v=(v/TILE*N-.5); iu=int(math.floor(u)); iv=int(math.floor(v)); fu=u-iu; fv=v-iv; i1=(iu+1)%N; j1=(iv+1)%N; iu%=N; iv%=N
                w=((C[iv,iu]*(1-fu)+C[iv,i1]*fu)*(1-fv)+(C[j1,iu]*(1-fu)+C[j1,i1]*fu)*fv)*(.15+1.5*big)*shade(x,y,-z,L,MP); p=s+z/L[2]; k=w*ds*ph; r+=k*math.exp(-p*B[0]); g+=k*math.exp(-p*B[1]); b+=k*math.exp(-p*B[2])
            o[j,i,0]=r*gain*.55; o[j,i,1]=g*gain; o[j,i,2]=b*gain*1.05; o[j,i,3]=1.
    return o
