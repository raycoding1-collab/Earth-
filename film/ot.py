import sys,importlib,numpy as np,cv2,time; import orbit as O, post, shots as S
sh,sc,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]; M=importlib.import_module('shotdefs.'+sh); o=O.Orbit(); I=[]
for t in map(float,sys.argv[4:]):
    a=time.time(); r=o.frame(M.params(t),int(S.H*sc),int(S.W*sc),2); 
    b=sum(cv2.GaussianBlur(np.minimum(r,60),(0,0),s*sc)*w for s,w in((6,.05),(24,.03),(90,.018))); print(t,'%.1fs'%(time.time()-a),r.mean()); I.append(post.tone(r+b,M.expo(t)))
cv2.imwrite(out,np.vstack([np.hstack(I[k:k+2]) for k in range(0,len(I)//2*2,2)])[:,:,::-1]*255)
