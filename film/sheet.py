import sys,cv2,numpy as np
w=int(sys.argv[2]);n=int(sys.argv[3]);I=[cv2.imread(p) for p in sys.argv[4:]];I=[cv2.resize(i,(w,int(i.shape[0]*w/i.shape[1])),interpolation=cv2.INTER_AREA) for i in I if i is not None];h=max(i.shape[0] for i in I);I=[np.vstack([i,np.zeros((h-i.shape[0],w,3),'uint8')]) for i in I]
while len(I)%n: I.append(np.zeros_like(I[0]))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(I[k:k+n]) for k in range(0,len(I),n)]),[1,88])
