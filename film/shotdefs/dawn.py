"""Opening: orbital sunrise over India and the Himalaya; then the dive."""
import numpy as np
import shots as S
from shots import ss, cr
SHOT=dict(name='dawn',dur=21.,engine='nb')
def params(t):
    import orbit as O
    u=t/21.; d=ss((t-12.5)/9.5); k=d*.9
    lat=13.5+4.5*u+6.8*k; lon=71+3.5*u+7.*k; alt=(720-60*u)*(1-k)+330*k; pos=O.ll(lat,lon)*(O.RG+alt*1e3)
    el=-19.6-.9*u-15.*k**1.2; az=62-3*u-10*k; f=O.aim(lat,lon,az,el); up=O.enu(lat,lon)[2]
    se=cr([[-33.],[-28.4],[-25.4],[-24.2],[-20.5],[-4.],[9.]],t/21.)[0]; sun=O.aim(lat,lon,69+3*u,se)
    return dict(pos=pos,R=O.basis(f,up,-7*(1-k)+2*k),lens=29.+2*k,sun=sun,t=t,stars=.55*(1-ss((t-6.5)/4)),night=2.2*(1-.4*u))
def expo(t): return np.interp(t,[0,5,8,10.5,14,17,21],[3.6,3.0,1.6,1.0,.85,.62,.5])
