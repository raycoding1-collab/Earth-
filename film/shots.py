"""Timeline + camera paths. Pure numpy so Blender, the volumetric pass and the edit all agree."""
import numpy as np
FPS=24; W,H=1920,804; SENS=36.0
def cr(P,t):
    """Catmull-Rom through points at t in [0,1]"""
    P=np.asarray(P,float); n=len(P)-1; x=np.clip(t,0,1)*n; i=min(int(x),n-1); f=x-i
    a=P[i-1] if i>0 else 2*P[0]-P[1]; b,c=P[i],P[i+1]; d=P[i+2] if i+2<=n else 2*P[n]-P[n-1]
    return .5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3)
def ss(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def drift(t,seed,amp):
    """gentle handheld/gimbal drift, sum of incommensurate sines (t seconds)"""
    r=np.random.RandomState(seed); return sum(amp/(k+1)*np.sin(2*np.pi*(.07*(k+1.3)*t)+r.rand(3)*6.28) for k in range(3))
def look(pos,tgt,roll=0.):
    f=np.asarray(tgt,float)-pos; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f)
    c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll)); r,u=r*c+u*s,u*c-r*s
    return np.stack([r,u,-f],1)          # columns = camera x,y,z (blender convention)
def size(scale): return int(round(W*scale/2))*2,int(round(H*scale/2))*2   # 1.3333333 -> 2560x1072, 2 -> 3840x1608
