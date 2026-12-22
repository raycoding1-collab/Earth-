"""Numba core: noise, atmosphere, volumetric clouds. Runs in system python (not Blender)."""
import numpy as np, math
from numba import njit, prange
F=np.float32
@njit(inline='always',fastmath=True)
def _h(i,j,k):
    n=(i*374761393+j*668265263+k*2147483647*0+k*1274126177)&0xffffffff
    n=((n^(n>>13))*1274126177)&0xffffffff
    return (n^(n>>16))&0xffffffff
@njit(inline='always',fastmath=True)
def _g(h,x,y,z):
    h&=15; u=x if h<8 else y; v=y if h<4 else (x if (h==12 or h==14) else z)
    return (u if h&1==0 else -u)+(v if h&2==0 else -v)
@njit(fastmath=True)
def pn(x,y,z):
    i=math.floor(x);j=math.floor(y);k=math.floor(z);x-=i;y-=j;z-=k;i=int(i);j=int(j);k=int(k)
    u=x*x*x*(x*(x*6-15)+10);v=y*y*y*(y*(y*6-15)+10);w=z*z*z*(z*(z*6-15)+10)
    a=_g(_h(i,j,k),x,y,z);b=_g(_h(i+1,j,k),x-1,y,z);c=_g(_h(i,j+1,k),x,y-1,z);d=_g(_h(i+1,j+1,k),x-1,y-1,z)
    e=_g(_h(i,j,k+1),x,y,z-1);f=_g(_h(i+1,j,k+1),x-1,y,z-1);g=_g(_h(i,j+1,k+1),x,y-1,z-1);h=_g(_h(i+1,j+1,k+1),x-1,y-1,z-1)
    p=a+u*(b-a);q=c+u*(d-c);r=e+u*(f-e);s=g+u*(h-g);p=p+v*(q-p);r=r+v*(s-r);return p+w*(r-p)
@njit(fastmath=True)
def fbm(x,y,z,o,g=.5,l=2.03):
    a=1.;s=0.;n=0.
    for i in range(o): s+=a*pn(x,y,z);n+=a;a*=g;x=x*l+17.3;y=y*l+5.1;z=z*l+9.7
    return s/n*1.6
@njit(fastmath=True)
def ridged(x,y,z,o,g=.5,l=2.05):
    a=1.;s=0.;n=0.;w=1.
    for i in range(o):
        r=1-abs(pn(x,y,z))*1.5;r=max(r,0.);r*=r;s+=a*r*w;w=min(1.,max(0.,r*1.6));n+=a;a*=g;x=x*l+3.7;y=y*l+11.9;z=z*l+7.1
    return s/n
@njit(parallel=True,fastmath=True)
def fbm_a(x,y,z,o,g=.5):
    r=np.empty(x.shape,F);a=x.ravel();b=y.ravel();c=z.ravel();q=r.ravel()
    for i in prange(a.size): q[i]=fbm(a[i],b[i],c[i],o,g)
    return q.reshape(x.shape)
@njit(parallel=True,fastmath=True)
def ridged_a(x,y,z,o,g=.5):
    r=np.empty(x.shape,F);a=x.ravel();b=y.ravel();c=z.ravel();q=r.ravel()
    for i in prange(a.size): q[i]=ridged(a[i],b[i],c[i],o,g)
    return q.reshape(x.shape)
@njit(parallel=True,fastmath=True)
def bicubic(img,u,v):
    """img (H,W,C) sampled at pixel coords u(x),v(y); Catmull-Rom."""
    H,W,C=img.shape;uu=u.ravel();vv=v.ravel();o=np.empty((uu.size,C),F)
    for i in prange(uu.size):
        x=min(max(uu[i],0.),W-1.001);y=min(max(vv[i],0.),H-1.001);ix=int(x);iy=int(y);fx=x-ix;fy=y-iy
        wx=(-.5*fx+fx*fx-.5*fx**3,1-2.5*fx*fx+1.5*fx**3,.5*fx+2*fx*fx-1.5*fx**3,-.5*fx*fx+.5*fx**3)
        wy=(-.5*fy+fy*fy-.5*fy**3,1-2.5*fy*fy+1.5*fy**3,.5*fy+2*fy*fy-1.5*fy**3,-.5*fy*fy+.5*fy**3)
        for c in range(C):
            s=0.
            for b in range(4):
                yy=min(max(iy+b-1,0),H-1);t=0.
                for a in range(4): t+=wx[a]*img[yy,min(max(ix+a-1,0),W-1),c]
                s+=wy[b]*t
            o[i,c]=s
    return o
# ---------- atmosphere (metres) ----------
RG=6360e3;RT=6460e3
BR=np.array([5.802e-6,13.558e-6,33.1e-6]);BO=np.array([.65e-6,1.881e-6,.085e-6]);BM=3.996e-6
@njit(fastmath=True)
def _top(r,mu): return -r*mu+math.sqrt(max(0.,r*r*(mu*mu-1)+RT*RT))
@njit(fastmath=True)
def _hit(r,mu): d=r*r*(mu*mu-1)+RG*RG; return mu<0 and d>=0
@njit(parallel=True,fastmath=True)
def trans_lut(turb,nr=128,nm=512):
    L=np.zeros((nr,nm,3),F)
    for i in prange(nr):
        r=RG+1+(RT-RG-2)*(i/(nr-1))**2
        for j in range(nm):
            s=j/(nm-1)*2-1;mu=s*abs(s)
            if _hit(r,mu): continue
            d=_top(r,mu)/80;a=b=o=0.
            for k in range(80):
                t=(k+.5)*d;h=math.sqrt(r*r+t*t+2*r*mu*t)-RG
                a+=math.exp(-h/8000)*d;b+=math.exp(-h/1200)*d;o+=max(0.,1-abs(h-25000)/15000)*d
            for c in range(3): L[i,j,c]=math.exp(-(BR[c]*a+BM*turb*1.11*b+BO[c]*o))
    return L
@njit(fastmath=True)
def T(L,r,mu,c):
    nr,nm,_=L.shape;x=math.sqrt(min(max((r-RG)/(RT-RG),0.),1.))*(nr-1);m=min(max(mu,-1.),1.);y=(math.copysign(math.sqrt(abs(m)),m)+1)*.5*(nm-1)
    i=min(int(x),nr-2);j=min(int(y),nm-2);x-=i;y-=j
    return (L[i,j,c]*(1-y)+L[i,j+1,c]*y)*(1-x)+(L[i+1,j,c]*(1-y)+L[i+1,j+1,c]*y)*x
@njit(fastmath=True)
def scatter(L,ox,oy,oz,dx,dy,dz,sx,sy,sz,tmax,turb,n,g=.78):
    """single scattering + cheap multiple-scatter lift along a ray; planet centred at origin. returns inscatter rgb, transmittance rgb"""
    mu=dx*sx+dy*sy+dz*sz;pr=.0596831*(1+mu*mu);g2=g*g;pm=.119366*(1-g2)*(1+mu*mu)/((2+g2)*(1+g2-2*g*mu)**1.5)
    I0=I1=I2=0.;a=b=o=0.;tp=0.
    for k in range(n):
        q=(k+1)/n;t1=tmax*q*q if n>1 else tmax;d=t1-tp;t=tp+.5*d;tp=t1
        x=ox+dx*t;y=oy+dy*t;z=oz+dz*t;r=math.sqrt(x*x+y*y+z*z);h=max(r-RG,0.)
        er=math.exp(-h/8000);em=math.exp(-h/1200);eo=max(0.,1-abs(h-25000)/15000)
        a+=er*d*.5;b+=em*d*.5;o+=eo*d*.5;ms=(x*sx+y*sy+z*sz)/r
        amb=.5+.5*math.tanh((ms+.10)*9)
        for c in range(3):
            tv=math.exp(-(BR[c]*a+BM*turb*1.11*b+BO[c]*o));ts=T(L,r,ms,c)
            v=(BR[c]*er*(ts*pr+amb*.022*(.35+.65*T(L,r,max(ms,.02),c)))+BM*turb*em*(ts*pm+amb*.018*(.35+.65*T(L,r,max(ms,.02),c))))*tv*d
            if c==0:I0+=v
            elif c==1:I1+=v
            else:I2+=v
        a+=er*d*.5;b+=em*d*.5;o+=eo*d*.5
    return I0,I1,I2,math.exp(-(BR[0]*a+BM*turb*b+BO[0]*o)),math.exp(-(BR[1]*a+BM*turb*b+BO[1]*o)),math.exp(-(BR[2]*a+BM*turb*b+BO[2]*o))
@njit(parallel=True,fastmath=True)
def sky_eq(L,sun,alt,turb,W,H,E):
    """equirect sky; row 0 = zenith; column = azimuth from +x toward +y, starting at -pi"""
    o=np.zeros((H,W,3),F);r=RG+max(alt,2.)
    for j in prange(H):
        el=math.pi*(.5-(j+.5)/H);e2=max(el,-.0005);s=math.sin(e2);c=math.cos(e2)
        for i in range(W):
            az=((i+.5)/W*2-1)*math.pi;x=c*math.cos(az);y=c*math.sin(az)
            tm=_top(r,s)
            if _hit(r,s): tm=-r*s-math.sqrt(max(r*r*(s*s-1)+RG*RG,0.))
            q=scatter(L,0.,0.,r,x,y,s,sun[0],sun[1],sun[2],tm,turb,40)
            for k in range(3): o[j,i,k]=q[k]*E
    return o
def sun_dir(el,az):
    """az: compass-like, degrees from +y (north) clockwise"""
    e,a=np.radians(el),np.radians(az);return np.array([np.cos(e)*np.sin(a),np.cos(e)*np.cos(a),np.sin(e)])
def sun_col(L,el,alt,E): return np.array([T(L,RG+max(alt,2.),math.sin(math.radians(el)),c) for c in range(3)])*E
# ---------- tileable 3D cloud noise ----------
@njit(fastmath=True)
def _pt(x,y,z,p):
    i=int(math.floor(x));j=int(math.floor(y));k=int(math.floor(z));x-=i;y-=j;z-=k
    u=x*x*x*(x*(x*6-15)+10);v=y*y*y*(y*(y*6-15)+10);w=z*z*z*(z*(z*6-15)+10);s=0.
    for a in range(2):
        for b in range(2):
            for c in range(2):
                s+=(u if a else 1-u)*(v if b else 1-v)*(w if c else 1-w)*_g(_h((i+a)%p,(j+b)%p,(k+c)%p+p*7),x-a,y-b,z-c)
    return s
@njit(fastmath=True)
def _wt(x,y,z,p):
    i=int(math.floor(x));j=int(math.floor(y));k=int(math.floor(z));m=9.
    for a in range(-1,2):
        for b in range(-1,2):
            for c in range(-1,2):
                h=_h((i+a)%p,(j+b)%p,(k+c)%p+p*13);h2=_h(h&65535,h>>16,p)
                dx=i+a+(h&1023)/1023.-x;dy=j+b+((h>>10)&1023)/1023.-y;dz=k+c+(h2&1023)/1023.-z;m=min(m,dx*dx+dy*dy+dz*dz)
    return 1-min(1.,math.sqrt(m))
@njit(parallel=True,fastmath=True)
def cloud_tex(n=128):
    o=np.empty((n,n,n,2),F)
    for k in prange(n):
        for j in range(n):
            for i in range(n):
                x=i/n;y=j/n;z=k/n
                p=0.;a=1.;f=4
                for q in range(5): p+=a*_pt(x*f,y*f,z*f,f);a*=.55;f*=2
                w=_wt(x*4,y*4,z*4,4)*.6+_wt(x*8,y*8,z*8,8)*.28+_wt(x*16,y*16,z*16,16)*.12
                w2=_wt(x*8,y*8,z*8,8)*.55+_wt(x*16,y*16,z*16,16)*.3+_wt(x*32,y*32,z*32,32)*.15
                o[k,j,i,0]=min(1.,max(0.,(p*.5+.5)*.55+w*.45));o[k,j,i,1]=w2
    return o
@njit(fastmath=True)
def s3(t,x,y,z,c):
    n=t.shape[0];x=(x%1.)*n;y=(y%1.)*n;z=(z%1.)*n;i=int(x);j=int(y);k=int(z);x-=i;y-=j;z-=k;i%=n;j%=n;k%=n;a=(i+1)%n;b=(j+1)%n;d=(k+1)%n
    p=(t[k,j,i,c]*(1-x)+t[k,j,a,c]*x)*(1-y)+(t[k,b,i,c]*(1-x)+t[k,b,a,c]*x)*y
    q=(t[d,j,i,c]*(1-x)+t[d,j,a,c]*x)*(1-y)+(t[d,b,i,c]*(1-x)+t[d,b,a,c]*x)*y
    return p+(q-p)*z
@njit(fastmath=True)
def s2(t,x,y):
    """bilinear in a 2D (H,W) map, clamped"""
    H,W=t.shape;x=min(max(x,0.),W-1.001);y=min(max(y,0.),H-1.001);i=int(x);j=int(y);x-=i;y-=j
    return (t[j,i]*(1-x)+t[j,i+1]*x)*(1-y)+(t[j+1,i]*(1-x)+t[j+1,i+1]*x)*y
@njit(inline='always',fastmath=True)
def hg(m,g): return .0795775*(1-g*g)/(1+g*g-2*g*m)**1.5
@njit(inline='always',fastmath=True)
def sst(a,b,x):
    x=min(1.,max(0.,(x-a)/(b-a)));return x*x*(3-2*x)
