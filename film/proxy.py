"""python proxy.py indir outdir : half-size linear EXR proxies for the edit"""
import sys,os,glob,cv2,numpy as np,OpenEXR
from multiprocessing import Pool
def go(a):
    p,q=a
    with OpenEXR.File(p) as f: x=f.channels()['RGB'].pixels.astype('float32')
    y=cv2.resize(x,(x.shape[1]//2,x.shape[0]//2),interpolation=cv2.INTER_AREA).astype('float16'); OpenEXR.File({'compression':OpenEXR.DWAA_COMPRESSION,'type':OpenEXR.scanlineimage},{'RGB':np.ascontiguousarray(y)}).write(q)
if __name__=='__main__':
    i,o=sys.argv[1:3]; J=[]
    for p in sorted(glob.glob(i+'/**/[0-9][0-9][0-9][0-9].exr',recursive=True)): s=os.path.basename(os.path.dirname(p)); os.makedirs(f'{o}/{s}',exist_ok=True); J.append((p,f'{o}/{s}/{os.path.basename(p)}'))
    with Pool(4) as P: P.map(go,J)
    print('proxies',len(J))
