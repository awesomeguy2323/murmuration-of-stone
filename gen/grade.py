import numpy as np, cv2
from view import load
M=np.array([[0.842479062253094,0.0784335999999992,0.0792237451477643],[0.0423282422610123,0.878468636469772,0.0791661274605434],[0.0423756549057051,0.0784336,0.879142973793104]],np.float32)
Mi=np.array([[1.19687900512017,-0.0980208811401368,-0.0990297440797205],[-0.0528968517574562,1.15190312990417,-0.0989611768448433],[-0.0529716355144438,-0.0980434501171241,1.15107367264116]],np.float32)
LW=np.array([0.2126,0.7152,0.0722],np.float32)
def blur(im,s):
    h,w=im.shape[:2]; k=max(1,int(s/3)); 
    if k>1:
        sm=cv2.resize(im,(max(8,w//k),max(8,h//k)),interpolation=cv2.INTER_AREA); sm=cv2.GaussianBlur(sm,(0,0),s/k,borderType=cv2.BORDER_REPLICATE); return cv2.resize(sm,(w,h),interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(im,(0,0),s,borderType=cv2.BORDER_REPLICATE)
def bloom(im,sc):
    """lens glare: energy-conserving multi-scale halo + faint warm veil"""
    src=np.minimum(im,900.0); out=0
    for s,w in ((1.6,0.40),(5,0.26),(16,0.16),(48,0.10),(130,0.08)): out=out+w*blur(src,s*sc)
    k=0.085; hot=np.maximum(src-6,0); hot=np.minimum(hot,220)
    glow=0.0035*blur(hot,20*sc)*np.array([1,.82,.6],np.float32)+0.0065*blur(hot,90*sc)*np.array([1,.72,.45],np.float32)
    return im*(1-k)+out*k+glow
def star(im,sc,n=8,rot=0.21):
    """tiny aperture star from the solar disc"""
    h,w=im.shape[:2]; l=im.max(-1); 
    if l.max()<400: return im
    m=l>400; ys,xs=np.nonzero(m); cy,cx=ys.mean(),xs.mean(); area=m.sum(); Y,X=np.mgrid[0:h,0:w].astype(np.float32); dx,dy=X-cx,Y-cy; r=np.hypot(dx,dy)+1e-3; a=np.arctan2(dy,dx)+rot
    st=np.abs(np.cos(a*n/2))**220*np.exp(-r/(34*sc))*1.0+np.exp(-r/(7*sc))*0.8; amp=min(1.0,area/(90*sc*sc)); return im+ (st*amp*5.0)[...,None]*np.array([1,.86,.66],np.float32)
def tone(c,contrast=1.30,sat=1.22):
    v=np.maximum(c@M.T,1e-10); v=(np.clip(np.log2(v),-12.47393,4.026069)+12.47393)/16.5
    x2=v*v;x4=x2*x2; v=15.5*x4*x2-40.14*x4*v+31.96*x4-6.868*x2*v+0.4298*x2+0.1191*v-0.00232
    v=np.maximum(v,0)**contrast; L=(v@LW)[...,None]; v=L+(v-L)*sat
    return np.clip(v@Mi.T,0,1)
def grade(im,ex,sc,seed=0,grain=0.016,vig=0.20,ca=0.0007):
    h,w=im.shape[:2]; im=star(im,sc); im=bloom(im,sc)*ex
    if ca>0: # lateral chromatic aberration
        Y,X=np.mgrid[0:h,0:w].astype(np.float32); cx,cy=(w-1)/2,(h-1)/2
        for ch,k in ((0,1-ca),(2,1+ca)): im[...,ch]=cv2.remap(im[...,ch],cx+(X-cx)*k,cy+(Y-cy)*k,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    Y,X=np.mgrid[0:h,0:w].astype(np.float32); r2=((X/w-.5)**2*1.15+(Y/h-.5)**2*1.0)/0.5; im=im*((1-vig*r2**1.2)[...,None])
    # split tone in scene-linear: cool the shadows, warm the lights
    L=np.maximum((im@LW)[...,None],1e-5); t=np.clip((np.log2(L)+3.2)/5.5,0,1); im=im*(np.array([0.955,0.99,1.075],np.float32)*(1-t)+np.array([1.065,1.0,0.885],np.float32)*t)
    o=tone(np.maximum(im,0).astype(np.float32))
    if grain>0:
        rg=np.random.default_rng(seed); g=rg.normal(size=(h,w,1)).astype(np.float32)*0.8+rg.normal(size=(h,w,3)).astype(np.float32)*0.35; g=cv2.GaussianBlur(g,(0,0),0.62*max(1,sc*0.8))*1.75; l=(o@LW)[...,None]; o=o+g*grain*(0.35+1.1*np.sqrt(np.clip(l*(1-l),0,1)))
    return np.clip(o,0,1)
if __name__=='__main__':
    import sys
    ims=[]
    for a in sys.argv[2:]:
        p,e=a.split('@'); im=load(p); ims.append(grade(im,float(e),im.shape[1]/1920))
    cv2.imwrite(sys.argv[1],(np.vstack(ims)[...,::-1]*255+0.5).astype(np.uint8))
