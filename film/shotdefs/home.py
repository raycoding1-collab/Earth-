"""Closing: over the aurora, into the next sunrise, and away until the whole Earth is in frame."""
import numpy as np
import shots as S
from shots import ss, cr
SHOT=dict(name='home',dur=25.,engine='nb')
def params(t):
    import orbit as O
    u=t/25.; k=ss((t-7.5)/17.5); k2=k**1.7; lat=60+3*u-41*k; lon=-14+12*u+30*k; alt=np.exp(np.log(620.)*(1-k2)+np.log(27500.)*k2); pos=O.ll(lat,lon)*(O.RG+alt*1e3)
    dip=-np.degrees(np.arccos(O.RG/(O.RG+alt*1e3))); az=17+45*ss((t-3)/12)+16*k; el=(dip+2.8-1.2*u)*(1-k)+(-90+.01)*k; e,n,U=O.enu(lat,lon)
    f0=O.aim(lat,lon,az,dip+3.); f1=-U; f=f0*(1-k)+f1*k+U*0; f/=np.linalg.norm(f); up=U*(1-k)+(n*.9+e*-.25)*k; sh=.0; r=np.cross(f,up); r/=np.linalg.norm(r); f=f+r*.16*k-np.cross(r,f)*.0; f/=np.linalg.norm(f)
    se=cr([[-42.],[-36.],[-28.],[-23.8],[-14.],[10.],[26.],[34.]],u)[0]; sun=O.aim(lat,lon,78-2*u,se)
    return dict(pos=pos,R=O.basis(f,up,-5*(1-k)),lens=27.+13*k,sun=sun,t=t,stars=.55*(1-.45*ss((t-8)/8)),night=2.,aur=1.7*(1-ss((t-10)/9)))
def expo(t): return np.interp(t,[0,5,9,12,16,25],[2.6,2.5,1.6,.85,.5,.42])
