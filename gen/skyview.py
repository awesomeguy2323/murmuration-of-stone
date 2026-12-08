import numpy as np, cv2, sys
f=open(sys.argv[1],'rb'); W,H=np.frombuffer(f.read(8),np.uint32); hs=np.frombuffer(f.read(32),np.float32); im=np.frombuffer(f.read(),np.float16).reshape(H,W,4)[...,:3].astype(np.float32)
print(W,H,hs,'mean',im.mean((0,1)),'max',im.max())
def agx(c):
    M=np.array([[0.842479062253094,0.0784335999999992,0.0792237451477643],[0.0423282422610123,0.878468636469772,0.0791661274605434],[0.0423756549057051,0.0784336,0.879142973793104]])
    Mi=np.array([[1.19687900512017,-0.0980208811401368,-0.0990297440797205],[-0.0528968517574562,1.15190312990417,-0.0989611768448433],[-0.0529716355144438,-0.0980434501171241,1.15107367264116]])
    v=np.maximum(c@M.T,1e-10); v=(np.clip(np.log2(v),-12.47393,4.026069)+12.47393)/16.5
    x2=v*v;x4=x2*x2; v=15.5*x4*x2-40.14*x4*v+31.96*x4-6.868*x2*v+0.4298*x2+0.1191*v-0.00232
    v=v@Mi.T; return np.clip(v,0,1)
ex=float(sys.argv[3]) if len(sys.argv)>3 else 1
o=agx(im*ex); o=o**1.0
im2=(o[...,::-1]*255).astype(np.uint8); s=2048/W
cv2.imwrite(sys.argv[2],cv2.resize(im2,None,fx=s,fy=s,interpolation=cv2.INTER_AREA))
