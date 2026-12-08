"""sculpt the mannequin, hood, robe and the undraped cloak used for the cloth sim"""
from lib import *
from skimage.measure import marching_cubes
def cap(P,a,b,r0,r1):
    a=np.array(a);b=np.array(b); d=b-a; t=np.clip(((P-a)@d)/(d@d),0,1); return np.linalg.norm(P-(a+t[...,None]*d),axis=-1)-(r0+(r1-r0)*t)
def ell(P,c,r): q=(P-np.array(c))/np.array(r); k=np.linalg.norm(q,axis=-1); return (k-1)*min(r)
def smin(a,b,k): h=np.clip(0.5+0.5*(b-a)/k,0,1); return b+(a-b)*h-k*h*(1-h)
def mc(f,lo,hi,h):
    ax=[np.arange(lo[i],hi[i]+h,h) for i in range(3)]; G=np.stack(np.meshgrid(*ax,indexing='ij'),-1); D=f(G); V,F,_,_=marching_cubes(D,0.0,spacing=(h,h,h)); return V+np.array(lo),F[:,::-1] if False else F
HAND=(0.40,0.36,1.20)
def body(P):
    d=ell(P,(0,0.015,1.63),(0.082,0.100,0.118)); d=smin(d,cap(P,(0,0,1.40),(0,0.01,1.55),0.055,0.052),0.03)
    d=smin(d,ell(P,(0,0,1.22),(0.185,0.115,0.25)),0.06); d=smin(d,ell(P,(0,0,0.95),(0.17,0.125,0.17)),0.10)
    for s in (-1,1): d=smin(d,cap(P,(0.10*s,0,0.92),(0.11*s,0.02 if s>0 else -0.10,0.05),0.085,0.055),0.04); d=smin(d,cap(P,(0.04*s,0,1.41),(0.175*s,0,1.385),0.055,0.058),0.05)
    d=smin(d,cap(P,(0.18,0,1.385),(0.335,0.085,1.16),0.052,0.042),0.03); d=smin(d,cap(P,(0.335,0.085,1.16),HAND,0.042,0.030),0.03)
    d=smin(d,cap(P,(-0.18,0,1.385),(-0.245,-0.02,1.10),0.052,0.042),0.03); d=smin(d,cap(P,(-0.245,-0.02,1.10),(-0.22,0.13,0.90),0.042,0.030),0.03); return d
def robe(nth=220,nv=150):
    """under-robe: lathe with sharp hanging folds"""
    z=np.linspace(1.43,0.03,nv); th=np.arange(nth)/nth*2*np.pi; Z,T=np.meshgrid(z,th,indexing='ij')
    kz=[0.03,0.25,0.6,0.88,1.0,1.18,1.33,1.40,1.43]; rx=np.interp(Z,kz,[0.295,0.268,0.235,0.205,0.172,0.198,0.205,0.155,0.075]); ry=np.interp(Z,kz,[0.275,0.235,0.195,0.165,0.135,0.135,0.118,0.092,0.072])
    down=sstep(1.02,0.35,Z); f=0
    for k,ph,w in ((9,0.4,1.0),(14,2.0,0.6),(23,4.1,0.35)): f=f+w*(np.abs(np.sin(T*k/2+ph+0.35*np.sin(Z*2.3+k)))**1.6-0.5)
    r=1+down*0.16*f*(0.55+0.45*np.sin(T*2+1)); belt=np.exp(-((Z-1.005)/0.022)**2)*0.035
    cinch=1+0.035*np.sin(T*31)*np.exp(-((Z-1.06)/0.07)**2)+0.05*np.sin(T*26+1)*np.exp(-((Z-0.93)/0.08)**2)
    V=np.stack([rx*(r+belt)*cinch*np.cos(T),ry*(r+belt)*cinch*np.sin(T)+0.05*down*down*np.maximum(np.sin(T),0),Z],-1).reshape(-1,3); C=np.zeros((len(V),4)); C[:,2]=(np.exp(-((Z-1.005)/0.02)**2)>0.45).ravel()*1.0+((Z<0.11)&(Z>0.075)).ravel()*1.0
    return V,grid_faces(nth,nv,wrap_u=True,flip=True),C
def sleeve(a,b,e,r0,r1,r2,droop,nth=60,nv=46):
    """wide sleeve a(shoulder)->b(elbow)->e(wrist)"""
    a,b,e=map(np.array,(a,b,e)); t=np.linspace(0,1,nv); c=((1-t)**2)[:,None]*a+(2*t*(1-t))[:,None]*(2*b-0.5*a-0.5*e)+(t**2)[:,None]*e; tan=np.gradient(c,axis=0);tan/=np.linalg.norm(tan,axis=1,keepdims=True); s=np.cross(tan,[0,0,1.0]);s/=np.linalg.norm(s,axis=1,keepdims=True);u=np.cross(s,tan)
    th=np.arange(nth)/nth*2*np.pi; r=np.interp(t,[0,0.5,1],[r0,r1,r2]); V=[]
    for i in range(nv):
        sg=-np.sin(th); dn=np.clip(sg,0,1)**1.5*droop*t[i]**2.2; fold=1+0.10*np.sin(th*5+t[i]*9)*(0.3+t[i])+0.05*np.sin(th*11-t[i]*14); rr=r[i]*fold
        p=c[i]+s[i]*(np.cos(th)*rr)[:,None]+u[i]*(np.sin(th)*rr)[:,None]; p[:,2]-=dn; V.append(p)
    V=np.concatenate(V); C=np.zeros((len(V),4)); C[-nth*3:-nth,2]=1; F=grid_faces(nth,nv,wrap_u=True)
    # inner lip for thickness
    Vi=V[-nth*14:].copy(); ce=np.repeat(c[-14:],nth,0); Vi=ce+(Vi-ce)*0.95; Ci=np.zeros((len(Vi),4));Ci[:,1]=0.8; return merge([(V,F,C),(Vi,grid_faces(nth,14,wrap_u=True,flip=True),Ci)])
def hood(nu=170,nv=150):
    """one continuous drape: pointed hood -> nape -> dagged shoulder mantle"""
    u=np.linspace(-1,1,nu); v=np.linspace(0,1,nv)
    kv=[0,0.03,0.08,0.16,0.26,0.38,0.50,0.58,0.65,0.72,0.79,0.86,0.93,1.0]
    kz=[1.835,1.829,1.812,1.775,1.715,1.640,1.555,1.495,1.452,1.415,1.375,1.325,1.265,1.205]
    kx=[0.002,0.028,0.058,0.093,0.124,0.139,0.139,0.139,0.151,0.185,0.228,0.262,0.284,0.302]
    ky=[0.002,0.034,0.072,0.116,0.150,0.166,0.162,0.152,0.152,0.162,0.178,0.195,0.212,0.228]
    kc=[-0.045,-0.040,-0.028,-0.006,0.012,0.022,0.020,0.012,0.004,0.0,0.0,0.004,0.008,0.012]
    kt=[70,100,118,126,128,130,133,137,142,148,154,158,161,163]
    from scipy.interpolate import PchipInterpolator as PI
    z,rx,ry,yc,tm=[PI(kv,k)(v)[:,None] for k in (kz,kx,ky,kc,kt)]; vv=v[:,None]; th=u[None]*np.radians(tm); hd=sstep(0.62,0.5,vv); mn=sstep(0.66,0.95,vv)
    back=np.cos(th)
    g=hd*sstep(0.05,0.22,vv)*(1-0.75*np.abs(u[None])**3)*(0.0070*np.sin(th*3.1+vv*16)+0.0055*np.sin(th*7.0-vv*23+1)+0.003*np.sin(th*15+vv*31))
    # soft U-shaped sags gathered at the nape
    nape=np.exp(-((vv-0.60)/0.075)**2); g=g+0.0105*nape*np.sin((z-0.055*back)*118.0)*(0.45+0.55*np.clip(back,0,1))
    fo=mn*(0.055*np.sin(th*7.0+0.8+0.6*np.sin(th*2))+0.030*np.sin(th*13.0+2.0)+0.014*np.sin(th*25))
    r=1+fo; X=rx*np.sin(th)*r; Y=-ry*np.cos(th)*r+yc; Z=z*np.ones_like(th)
    Z=Z+0.030*mn*(np.abs(np.sin(th))**2)*sstep(1.0,0.75,vv); Z=Z-0.026*sstep(0.90,1.0,vv)*(1-2*np.abs((th*12/np.pi)%1-0.5))-0.010*mn*np.cos(th*4+1)
    Z=Z-0.016*hd*(np.abs(u[None])**6); Y=Y+0.016*hd*np.abs(u[None])**5*sstep(0.03,0.2,vv)
    seam=-0.0035*np.exp(-(u[None]/0.016)**2)*hd
    n=np.stack([np.sin(th),-np.cos(th),0.35*np.ones_like(th)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True); V=(np.stack([X,Y,Z],-1)+n*(g+seam)[...,None]).reshape(-1,3); C=np.zeros((len(V),4)); C[:,2]=((np.abs(u)[None]>0.978)*np.ones((nv,1))*(vv<0.6)).ravel()*0.85
    F=grid_faces(nu,nv); Nt=vnormals(V,F); sg=np.sign((Nt*n.reshape(-1,3)).sum(1).mean()); Vi=V-sg*Nt*0.0045; Ci=np.zeros((len(V),4));Ci[:,1]=0.85; return merge([(V,F,C),(Vi,F[:,::-1],Ci)])
def cloak(nu=190,nv=130,L=1.30):
    u=np.linspace(-1,1,nu);v=np.linspace(0,1,nv); U,Vv=np.meshgrid(u,v); th=U*np.radians(132); r=0.145+Vv*L*0.60; z=1.435-Vv*L*0.80; x=r*np.sin(th)*1.15; y=-r*np.cos(th)*1.0; x+=np.sign(x)*0.0; return np.stack([x,y,z],-1).reshape(-1,3),grid_faces(nu,nv),nu,nv
if __name__=='__main__':
    V,F=mc(body,(-0.6,-0.45,-0.02),(0.6,0.6,1.82),0.012); r=robe(); s1=sleeve((0.17,0,1.37),(0.335,0.085,1.16),(0.372,0.30,1.195),0.062,0.088,0.125,0.17); s2=sleeve((-0.17,0,1.37),(-0.245,-0.02,1.10),(-0.225,0.10,0.94),0.058,0.080,0.105,0.10); h=hood(); cV,cF,nu,nv=cloak()
    np.savez(f'{DATA}/sim/parts.npz',bV=V,bF=F,rV=r[0],rF=r[1],rC=r[2],s1V=s1[0],s1F=s1[1],s1C=s1[2],s2V=s2[0],s2F=s2[1],s2C=s2[2],hV=h[0],hF=h[1],hC=h[2],cV=cV,cF=cF,nu=nu,nv=nv)
    print(len(V),len(r[0]),len(h[0]),len(cV))
