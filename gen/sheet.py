import cv2, numpy as np, sys
d,out,a,b,st,cols=sys.argv[1],sys.argv[2],*[int(x) for x in sys.argv[3:7]]
ims=[]
for i in range(a,b,st):
    im=cv2.resize(cv2.imread(f'{d}/p{i:04d}.png'),(480,270),interpolation=cv2.INTER_AREA); cv2.putText(im,str(i),(6,20),0,0.6,(255,255,255),1,cv2.LINE_AA); ims.append(im)
while len(ims)%cols: ims.append(np.zeros_like(ims[0]))
cv2.imwrite(out,np.vstack([np.hstack(ims[i:i+cols]) for i in range(0,len(ims),cols)]))
