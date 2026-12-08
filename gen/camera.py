"""Turns linear-light renders into something a real camera would have recorded."""
import numpy as np, cv2, os, sys
sys.path.insert(0,os.path.dirname(__file__))
from view import load
from lib import SUN, DATA
M=np.array([[0.842479062253094,0.0784335999999992,0.0792237451477643],[0.0423282422610123,0.878468636469772,0.0791661274605434],[0.0423756549057051,0.0784336,0.879142973793104]],np.float32)
Mi=np.array([[1.19687900512017,-0.0980208811401368,-0.0990297440797205],[-0.0528968517574562,1.15190312990417,-0.0989611768448433],[-0.0529716355144438,-0.0980434501171241,1.15107367264116]],np.float32)
LW=np.array([0.2126,0.7152,0.0722],np.float32); SUNC=np.array([12.457,7.386,3.072],np.float32); THX=np.tan(np.radians(42.0))
def blur(im,s):
    h,w=im.shape[:2]; k=max(1,int(s/3))
    if k>1: sm=cv2.resize(im,(max(8,w//k),max(8,h//k)),interpolation=cv2.INTER_AREA); sm=cv2.GaussianBlur(sm,(0,0),s/k,borderType=cv2.BORDER_REPLICATE); return cv2.resize(sm,(w,h),interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(im,(0,0),s,borderType=cv2.BORDER_REPLICATE)
_c={}
def grids(h,w):
    if (h,w) not in _c: Y,X=np.mgrid[0:h,0:w].astype(np.float32); _c[(h,w)]=(Y,X)
    return _c[(h,w)]
_l={}
def lensmap(h,w):
    """fingerprint smear, fine dust"""
    if (h,w) in _l: return _l[(h,w)]
    rg=np.random.default_rng(9); sm=cv2.GaussianBlur(rg.normal(size=(h//8,w//8)).astype(np.float32),(0,0),9,sigmaY=3.5); sm=cv2.resize(sm/sm.std(),(w,h),interpolation=cv2.INTER_CUBIC); R=cv2.warpAffine(sm,cv2.getRotationMatrix2D((w/2,h/2),27,1.25),(w,h),borderMode=cv2.BORDER_REFLECT)
    d=np.zeros((h,w),np.float32); s=w/1920
    for _ in range(46): cv2.circle(d,(int(rg.integers(0,w)),int(rg.integers(0,h))),int(rg.uniform(3,15)*s),float(rg.uniform(0.15,0.8)),-1,cv2.LINE_AA)
    d=cv2.GaussianBlur(d,(0,0),1.8*s); _l[(h,w)]=(np.clip(1+0.17*R,0.55,1.6),d); return _l[(h,w)]
def sunpos(cam,h,w):
    """cam: 12 floats (pos,right,up,fwd) -> pixel position, angle off axis"""
    r,u,f=cam[3:6],cam[6:9],cam[9:12]; z=SUN@f
    if z<=0.05: return None
    q=np.array([SUN@r/z,SUN@u/z]); s=q.copy()
    for _ in range(6): s=q/(1+0.018*(s@s))
    return np.array([(s[0]/THX*0.5+0.5)*w-0.5,(0.5-s[1]/(THX*h/w)*0.5)*h-0.5])
def sunvis(im,p):
    h,w=im.shape[:2]
    if p is None: return 0.0
    if not(8<p[0]<w-8 and 8<p[1]<h-8): return 0.7
    R=int(w*0.0115)+2; x,y=int(p[0]),int(p[1]); c=im[max(0,y-R):y+R,max(0,x-R):x+R].max(-1); full=np.pi*(0.0052/(2*THX)*w)**2*1.02; return float(np.clip(np.clip(c/3200,0,1).sum()/full,0,1))
def meter(im):
    h,w=im.shape[:2]; s=cv2.resize(np.minimum(im,14.0),(64,36),interpolation=cv2.INTER_AREA); L=np.maximum(s@LW,1e-3); Y,X=np.mgrid[0:36,0:64]; W=0.35+np.exp(-(((X-31.5)/21)**2+((Y-19)/12)**2)); return float((np.log2(L)*W).sum()/W.sum())
def autoexposure(m,fps=60.0):
    """m: per-frame metered log2 luminance. Slightly lazy, slightly laggy, like a real AE loop"""
    m=np.asarray(m,float); want=-0.85*(m+1.45)+0.05; e=np.empty_like(want); e[0]=want[:20].mean(); v=0.0
    for i in range(1,len(m)):
        j=max(0,i-5); d=want[j]-e[i-1]; tau=0.30 if d<0 else 0.46; e[i]=e[i-1]+np.clip(d/(tau*fps),-0.050,0.036)
    return e
def glare(im,cam,vis,p):
    h,w=im.shape[:2]; s=w/1920; Y,X=grids(h,w); src=np.minimum(im,1500.0)
    out=im*0.925
    for sg,wt in ((1.3,0.030),(4,0.018),(14,0.012),(45,0.009),(140,0.006)): out=out+wt*blur(src,sg*s)
    if p is None or vis<=0: return out
    sx=((X+0.5)/w*2-1)*THX; sy=(1-(Y+0.5)/h*2)*THX*h/w; rr=1+0.018*(sx*sx+sy*sy); sx=sx*rr; sy=sy*rr; n=1/np.sqrt(1+sx*sx+sy*sy); r,u,f=cam[3:6],cam[6:9],cam[9:12]
    c=np.clip((SUN@f+sx*(SUN@r)+sy*(SUN@u))*n,-1,1).astype(np.float32); th=np.degrees(np.arccos(c)); smear,dust=lensmap(h,w)
    halo=0.052*10/(th*th+1.1)+0.0075*np.exp(-th/16.0)+0.0035*np.exp(-th/45.0)
    tint=np.array([1.0,1.08,1.25],np.float32)*SUNC
    out=out+(vis*halo*smear+vis*dust*0.011*10/(th+6.0))[...,None]*tint
    # faint ragged diffraction rays from the aperture blades
    dx,dy=X-p[0],Y-p[1]; d=np.hypot(dx,dy)/s+1e-3; a=np.arctan2(dy,dx); ray=(np.abs(np.cos(a*7+0.5))**90*0.8+np.abs(np.cos(a*7+1.1+0.2*np.sin(a*3)))**260)*np.exp(-d/(46+18*np.sin(a*5+1)))
    out=out+(vis*ray*3.0)[...,None]*np.array([1,.80,.56],np.float32)
    # ghosts mirrored through the optical centre
    cx,cy=w/2,h/2; v=np.array([p[0]-cx,p[1]-cy]); off=np.hypot(*v)/w
    for k,R,col,amp,ring in ((-1.0,7,(0.25,1.0,0.80),0.34,0),(-0.62,24,(0.55,0.85,0.45),0.050,0.6),(-1.45,62,(0.75,0.55,0.95),0.022,0.8),(0.42,40,(1.0,0.72,0.40),0.030,0.7),(-0.28,13,(1.0,0.85,0.55),0.075,0.2)):
        gx,gy=cx+v[0]*k,cy+v[1]*k; q=np.hypot(X-gx,(Y-gy)*(1+0.10*off))/(R*s); disc=1/(1+np.exp(np.clip((q-1)*(9 if R<10 else 26),-40,40))); disc=disc*((1-ring)+ring*np.clip(q,0,1)**3); fade=np.clip(off*9,0,1); out=out+(vis*amp*fade*disc)[...,None]*np.array(col,np.float32)
    return out
def develop(im,cam,ev,seed=0,noise=1.0,vis=None):
    h,w=im.shape[:2]; s=w/1920; p=sunpos(cam,h,w); vis=sunvis(im,p) if vis is None else vis
    o=glare(im.astype(np.float32),cam,vis,p)*np.float32(2.0**ev); Y,X=grids(h,w); cx,cy=(w-1)/2,(h-1)/2
    for ch,k in ((0,1-0.00055),(2,1+0.00055)): o[...,ch]=cv2.remap(o[...,ch],cx+(X-cx)*k,cy+(Y-cy)*k,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    r2=((X-cx)**2+(Y-cy)**2)/(cx*cx+cy*cy); o=o*((1-0.30*r2+0.06*r2*r2)[...,None])
    o=o*np.array([0.985,1.0,1.035],np.float32); o=np.maximum(o,0)
    # photon + read noise, then the in-camera noise reduction that turns it soft and blotchy
    if noise>0:
        rg=np.random.default_rng(seed*7+3); sg=np.sqrt(0.00030*np.minimum(o,6)+0.0000055)*noise
        g=rg.standard_normal((h,w,3),dtype=np.float32); gl=cv2.GaussianBlur(g.mean(-1),(0,0),0.60*max(1,s))*1.73*1.75; gc=cv2.GaussianBlur(g,(0,0),1.7*s)*2.6*s; o=np.maximum(o+sg*(gl[...,None]*0.85+(gc-gc.mean(-1,keepdims=True))*0.55),0)
    v=np.maximum(o@M.T,1e-10); v=(np.clip(np.log2(v),-12.47393,4.026069)+12.47393)/16.5; x2=v*v;x4=x2*x2
    v=15.5*x4*x2-40.14*x4*v+31.96*x4-6.868*x2*v+0.4298*x2+0.1191*v-0.00232; v=np.maximum(v,0)**1.22; L=(v@LW)[...,None]; v=np.clip((L+(v-L)*1.07)@Mi.T,0,1)
    # in-camera sharpening (with its tell-tale tiny halos)
    Yl=(v@LW); hp=Yl-cv2.GaussianBlur(Yl,(0,0),0.95*max(1,s*0.8)); hp=np.sign(hp)*np.maximum(np.abs(hp)-0.004,0); v=v+np.clip(hp*0.62,-0.055,0.055)[...,None]
    return np.clip(v,0,1)
def cams(): c=np.fromfile(f'{DATA}/camera.bin',np.float32).reshape(-1,2,12); return c.mean(1)
def static_ev(im): return float(-0.85*(meter(im)+1.45)+0.05)
if __name__=='__main__': # camera.py out.png hdr@frame[@ev] ...
    C=cams(); ims=[]
    for a in sys.argv[2:]:
        q=a.split('@'); im=load(q[0]); f=int(q[1]); ev=float(q[2]) if len(q)>2 else static_ev(im); print(q[0],'ev',round(ev,2),'meter',round(meter(im),2)); ims.append(develop(im,C[f],ev,seed=f))
    cv2.imwrite(sys.argv[1],(np.vstack(ims)[...,::-1]*255+0.5).astype(np.uint8))
