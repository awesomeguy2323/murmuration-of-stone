"""small-substep XPBD cloth on regular grids with aerodynamic wind and voxel-SDF collision"""
from lib import *
from body import *
from lib import _gn
@njit(cache=True,fastmath=True)
def _sd(G,o,h,x,y,z):
    fx=(x-o[0])/h;fy=(y-o[1])/h;fz=(z-o[2])/h; i=int(fx);j=int(fy);k=int(fz)
    if fx<0 or fy<0 or fz<0 or i>=G.shape[0]-1 or j>=G.shape[1]-1 or k>=G.shape[2]-1: return 1.0
    u=fx-i;v=fy-j;w=fz-k
    a=G[i,j,k]*(1-u)+G[i+1,j,k]*u;b=G[i,j+1,k]*(1-u)+G[i+1,j+1,k]*u;c=G[i,j,k+1]*(1-u)+G[i+1,j,k+1]*u;d=G[i,j+1,k+1]*(1-u)+G[i+1,j+1,k+1]*u
    return (a*(1-v)+b*v)*(1-w)+(c*(1-v)+d*v)*w
@njit(cache=True,fastmath=True)
def _con(X,IM,a,b,L,al,dt2):
    wa=IM[a];wb=IM[b];w=wa+wb
    if w==0: return
    dx=X[a,0]-X[b,0];dy=X[a,1]-X[b,1];dz=X[a,2]-X[b,2]; l=math.sqrt(dx*dx+dy*dy+dz*dz)+1e-9
    s=-(l-L)/(w+al/dt2)/l
    X[a,0]+=wa*s*dx;X[a,1]+=wa*s*dy;X[a,2]+=wa*s*dz; X[b,0]-=wb*s*dx;X[b,1]-=wb*s*dy;X[b,2]-=wb*s*dz
@njit(cache=True,fastmath=True)
def step(X,V,IM,nu,nv,A,B,L,AL,G,o,h,thick,wind,gust,turb,t,dt,sub,drag,grav,damp,rho,lift):
    n=X.shape[0]; sdt=dt/sub; P=np.empty_like(X); F=np.zeros_like(X)
    for s in range(sub):
        if s%3==0: # aerodynamics per quad
            F[:]=0
            for j in range(nv-1):
                for i in range(nu-1):
                    a=j*nu+i;b=a+1;c=a+nu+1;d=a+nu
                    e1x=X[c,0]-X[a,0];e1y=X[c,1]-X[a,1];e1z=X[c,2]-X[a,2];e2x=X[d,0]-X[b,0];e2y=X[d,1]-X[b,1];e2z=X[d,2]-X[b,2]
                    nx=0.5*(e1y*e2z-e1z*e2y);ny=0.5*(e1z*e2x-e1x*e2z);nz=0.5*(e1x*e2y-e1y*e2x); ar=math.sqrt(nx*nx+ny*ny+nz*nz)+1e-12; nx/=ar;ny/=ar;nz/=ar
                    cx=(X[a,0]+X[c,0])*0.5;cy=(X[a,1]+X[c,1])*0.5;cz=(X[a,2]+X[c,2])*0.5
                    px=cx-wind[0]*t*0.8;py=cy-wind[1]*t*0.8;pz=cz+0.3*t
                    g=1+gust*_gn(px*0.5,py*0.5,t*0.9,3)*2
                    wx=wind[0]*g+turb*2*_gn(px*1.6,py*1.6,pz*1.6,11);wy=wind[1]*g+turb*2*_gn(px*1.6+9,py*1.6,pz*1.6,12);wz=wind[2]*g+turb*1.4*_gn(px*1.6,py*1.6+9,pz*1.6,13)
                    wx-=0.5*(V[a,0]+V[c,0]);wy-=0.5*(V[a,1]+V[c,1]);wz-=0.5*(V[a,2]+V[c,2])
                    vn=wx*nx+wy*ny+wz*nz; sp=math.sqrt(wx*wx+wy*wy+wz*wz); f=0.5*rho*ar*vn*(0.25+abs(vn)*0.75+lift*sp*0.3)*0.25; td=drag*ar*0.25
                    for q in (a,b,c,d): F[q,0]+=f*nx+td*wx;F[q,1]+=f*ny+td*wy;F[q,2]+=f*nz+td*wz
        for k in range(n):
            P[k,0]=X[k,0];P[k,1]=X[k,1];P[k,2]=X[k,2]
            if IM[k]>0:
                for c in range(3): V[k,c]+=sdt*F[k,c]*IM[k]
                V[k,2]-=grav*sdt
                for c in range(3): V[k,c]*=(1-damp*sdt); X[k,c]+=V[k,c]*sdt
        for m in range(A.shape[0]): _con(X,IM,A[m],B[m],L[m],AL[m],sdt*sdt)
        if thick>0:
            for k in range(n):
                if IM[k]==0: continue
                d=_sd(G,o,h,X[k,0],X[k,1],X[k,2])-thick
                if d<0:
                    e=h; gx=_sd(G,o,h,X[k,0]+e,X[k,1],X[k,2])-_sd(G,o,h,X[k,0]-e,X[k,1],X[k,2]);gy=_sd(G,o,h,X[k,0],X[k,1]+e,X[k,2])-_sd(G,o,h,X[k,0],X[k,1]-e,X[k,2]);gz=_sd(G,o,h,X[k,0],X[k,1],X[k,2]+e)-_sd(G,o,h,X[k,0],X[k,1],X[k,2]-e); gl=math.sqrt(gx*gx+gy*gy+gz*gz)+1e-9
                    X[k,0]-=d*gx/gl;X[k,1]-=d*gy/gl;X[k,2]-=d*gz/gl
                    # friction
                    for c in range(3): X[k,c]=X[k,c]*0.75+ (P[k,c])*0.25 if d>-0.02 else X[k,c]
                if X[k,2]<0.012: X[k,2]=0.012
        for k in range(n):
            for c in range(3): V[k,c]=(X[k,c]-P[k,c])/sdt
def cons(X,nu,nv,ast=1e-9,ash=2e-6,abe=4e-5):
    I=np.arange(nu*nv).reshape(nv,nu); out=[]
    def add(a,b,al): a=a.ravel();b=b.ravel(); out.append((a,b,np.linalg.norm(X[a]-X[b],axis=1),np.full(len(a),al)))
    for k in (0,1): add(I[:,k:-1:2],I[:,k+1::2],ast); add(I[k:-1:2],I[k+1::2],ast)
    add(I[:-1,:-1],I[1:,1:],ash);add(I[:-1,1:],I[1:,:-1],ash)
    for k in (0,1): add(I[:,k:-2:2],I[:,k+2::2],abe);add(I[k:-2:2],I[k+2::2],abe)
    return [np.concatenate([o[i] for o in out]) for i in range(4)]
def simulate(X,nu,nv,pin,frames,pre,wind,gust=0.5,turb=1.0,sdf=None,thick=0.013,sub=16,mass=0.30,drag=0.02,damp=0.5,rho=1.2,grav=9.81,lift=0.0,bend=4e-5,shear=2e-6,rest=None,windf=None,seed=0):
    """mass: kg/m2"""
    X=X.astype(np.float64).copy(); A,B,L,AL=cons(X if rest is None else rest,nu,nv,abe=bend,ash=shear); area=np.linalg.norm(X[nu]-X[0])*np.linalg.norm(X[1]-X[0]); Rr=(X if rest is None else rest).reshape(nv,nu,3); ar=np.zeros((nv,nu)); q=np.linalg.norm(np.cross(Rr[1:,1:]-Rr[:-1,:-1],Rr[:-1,1:]-Rr[1:,:-1]),axis=2)*0.5
    for a_,b_ in ((0,0),(1,0),(0,1),(1,1)): ar[a_:nv-1+a_,b_:nu-1+b_]+=q/4
    IM=1/np.maximum(ar.ravel()*mass,1e-9); IM[pin]=0; V=np.zeros_like(X); G,o,h=sdf if sdf is not None else (np.ones((2,2,2),np.float32),np.zeros(3),1.0)
    out=[]; wind=np.array(wind,float)
    for f in range(-pre,frames):
        t=seed+f/FPS; w=wind*min(1,(f+pre+1)/max(1,pre*0.6)); 
        if windf is not None: w=w*windf(f/FPS)
        step(X,V,IM,nu,nv,A,B,L,AL,G,o,h,thick if sdf is not None else 0.0,w,gust,turb,t,1/FPS,sub,drag,grav,damp,rho,lift)
        if f>=0: out.append(X.astype(np.float32).copy())
    return np.array(out)
def figure_sdf(h=0.012):
    lo=np.array([-0.62,-0.5,-0.03]);hi=np.array([0.62,0.7,1.86]); ax=[np.arange(lo[i],hi[i],h) for i in range(3)]; P=np.stack(np.meshgrid(*ax,indexing='ij'),-1)
    Z=P[...,2]; kz=[0.0,0.25,0.6,0.88,1.0,1.18,1.33,1.40,1.46]; rx=np.interp(Z,kz,[0.31,0.275,0.245,0.215,0.185,0.205,0.215,0.165,0.085]);ry=np.interp(Z,kz,[0.29,0.245,0.205,0.175,0.15,0.145,0.128,0.10,0.08])
    k=np.sqrt((P[...,0]/rx)**2+(P[...,1]/ry)**2); d=(k-1)*np.minimum(rx,ry); d=np.where(Z>1.46,0.5,d); d=smin(d,body(P),0.02)
    d=smin(d,cap(P,(0.17,0,1.36),(0.335,0.085,1.16),0.095,0.115),0.03); d=smin(d,cap(P,(0.335,0.085,1.14),(0.372,0.30,1.12),0.11,0.14),0.03); d=smin(d,cap(P,(-0.17,0,1.36),(-0.25,-0.02,1.06),0.095,0.115),0.03); d=smin(d,cap(P,(-0.245,-0.02,1.08),(-0.235,0.10,0.90),0.115,0.135),0.03)
    d=np.minimum(d,ell(P,(0,0.0,1.63),(0.165,0.19,0.19)))
    return d.astype(np.float32),lo,h
if __name__=='__main__':
    import time,sys; t=time.time(); sdf=figure_sdf(); p=np.load(f'{DATA}/sim/parts.npz'); nu,nv=int(p['nu']),int(p['nv']); cV=p['cV']; pin=np.zeros(nu*nv,bool); pin[:nu*3]=True
    for nm,wind,gu,tu,sd in (('caller',(3.4,1.2,0.15),0.55,1.3,0),('rider',(0.8,-9.0,0.5),0.35,2.2,40),('helm',(1.2,3.8,0.2),0.5,1.4,80)):
        r=simulate(cV,nu,nv,pin,302,90,wind,gu,tu,sdf,sub=18,mass=0.34,seed=sd,bend=3e-4); np.save(f'{DATA}/sim/{nm}.npy',r); print(nm,r.shape,r[-1].min(0),r[-1].max(0),'%.1fs'%(time.time()-t),flush=True)
    # staff pennant: pinned along one short edge
    L,W=2.6,0.46; nu,nv=110,22; u=np.linspace(0,L,nu);v=np.linspace(0,W,nv); U,Vv=np.meshgrid(u,v); X=np.stack([U,0.02*np.sin(U*3),-Vv],-1).reshape(-1,3); pin=np.tile(np.arange(nu)<1,nv)
    r=simulate(X,nu,nv,pin,302,120,(4.6,0.9,0.1),0.55,4.2,None,sub=14,mass=0.060,drag=0.009,damp=0.15,bend=2e-5,seed=7); np.save(f'{DATA}/sim/pennant.npy',r); print('pennant %.1fs'%(time.time()-t),r[-1].min(0),r[-1].max(0))
