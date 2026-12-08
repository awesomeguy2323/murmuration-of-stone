"""Stone layouts (targets) and closed-form flight paths."""
from lib import *
from terrain import q_xy, q_uv, WALL, QROT
import itertools
from scipy.interpolate import CubicSpline
GD,GH=262.0,43.0; GC=np.array([0.0,GD,GH])       # gate centre
TC=np.array([6.0,-430.0,0.0]); TH=420.0           # tower
def f_(tau,k=1.1): tau=np.maximum(tau,0); return tau*tau/(tau+k)
def skim(z,m,w=5.0): return 0.5*(z+m+np.sqrt((z-m)**2+w*w))

class Batch:
    def __init__(s): s.rows=[]
    def add(s,kind,dims,R,T,arr,gold=False,old=0.3,lod='mid',gap=0.985):
        n=len(T); d=np.broadcast_to(np.asarray(dims,float),(n,3)); s.rows.append(dict(kind=kind,dims=d*gap,R=R,T=T,a=np.broadcast_to(arr,n).astype(float),gold=gold,old=old,lod=lod))
def fit(stones,dims,kinds=('cube','brick','slab','post')):
    best=None
    for k in kinds:
        fd=stones[k]['dims']
        for p in itertools.permutations(range(3)):
            r=dims[list(p)]/fd; c=np.log(r).std()
            if best is None or c<best[0]: best=(c,k,p)
    return best[1],best[2]
def emit(S,stones,batch,group,rng):
    """registers dynamic instances; returns dict of arrays (target q,T,arrival)"""
    Q=[];T=[];A=[];D=[]
    for r in batch.rows:
        n=len(r['T'])
        if n==0: continue
        dm=r['dims'].mean(0)
        if r['kind']=='auto': k,p=fit(stones,dm)
        else: k=r['kind'];p=(0,1,2)
        fd=stones[k]['dims']; P=np.zeros((3,3))
        for i,a in enumerate(p): P[a,i]=1
        if np.linalg.det(P)<0: P[:,0]*=-1
        sc=r['dims'][:,list(p)]/fd; R=r['R']@P
        # random 180deg flips for variety
        fl=rng.integers(0,4,n); Fm=np.stack([np.diag(x) for x in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))])
        if k!='wedge': R=R@Fm[fl]
        ids=np.array(stones[k]['s'+r['lod']]); mesh=ids[rng.integers(0,len(ids),n)]
        S.dyn(group,mesh,MAT['GOLD'] if r['gold'] else MAT['STONE'],sc,rng.random(n),(r['old'],0,1.0 if group=='wall' else 0.0,0))
        Q.append(q_from_R(R));T.append(r['T']);A.append(r['a']);D.append(r['dims'].max(1))
    return dict(q=np.concatenate(Q),T=np.concatenate(T),a=np.concatenate(A),size=np.concatenate(D))

# =============================================================== GATE
def gate_layout(rng):
    b=Batch()
    prog=lambda g:np.interp(g,[0,0.40,0.47,0.60,0.90,0.965,1.0],[-6,-0.8,1.2,3.5,7.9,8.55,9.12])
    def ring(R0,R1,y0,y1,n,ny,off=0,gold=False,jit=0.22,delay=0,kind='auto'):
        ph=(np.arange(n)+0.5+off)/n*2*np.pi-np.pi
        for j in range(ny):
            yc=y0+(j+0.5)*(y1-y0)/ny; p=ph+(0.5*(j%2))/n*2*np.pi*0.0; Rm=(R0+R1)/2
            rad=np.stack([np.sin(p),0*p,-np.cos(p)],1); tan=np.stack([np.cos(p),0*p,np.sin(p)],1)
            T=GC+rad*Rm+np.array([0,yc,0]); keep=T[:,2]>-5
            g=np.abs(p)/np.pi; arr=prog(g)+rng.normal(0,jit,n)*np.clip((1-g)*12,0,1)+delay*np.clip((1-g)*12,0,1)
            w=2*np.pi*(Rm+0.25*(R1-R0))/n
            b.add(kind,(w,(y1-y0)/ny,R1-R0),basis(tan,rad)[keep],T[keep],arr[keep],gold=gold,lod='lo')
    ring(57.6,59.4,-4.6,4.6,132,2,gold=True,delay=0.5)
    ring(59.4,65.0,-6,6,96,3)
    ring(65.0,66.8,-7.2,7.2,108,3,0.5)
    ring(66.8,73.0,-5,5,104,2,0.25)
    ring(73.0,74.6,-6.2,6.2,118,2,0.0,delay=0.2)
    # radiating crown
    n=72; p=(np.arange(n)+0.5)/n*2*np.pi-np.pi; rad=np.stack([np.sin(p),0*p,-np.cos(p)],1);tan=np.stack([np.cos(p),0*p,np.sin(p)],1); g=np.abs(p)/np.pi
    L=np.where(np.arange(n)%3==1,15.0,7.0)
    for k in range(n):
        T=GC+rad[k]*(74.8+L[k]/2); 
        if T[2]<-2: continue
        b.add('post',(2.3 if L[k]>10 else 1.7,2.6,L[k]),basis(tan[k:k+1],rad[k:k+1]),T[None],prog(g[k:k+1])+0.35*np.clip((1-g[k])*12,0,1),lod='lo')
        if L[k]>10: b.add('post',(1.15,1.15,5.0),basis(tan[k:k+1],rad[k:k+1]),(GC+rad[k]*(74.8+L[k]+2.6))[None],prog(g[k:k+1])+0.6*np.clip((1-g[k])*12,0,1),gold=True,lod='lo')
    # twelve-lobed tracery
    Rf,rho=41.5,17.2; nl=12; half=Rf*np.sin(np.pi/nl); mid=Rf*np.cos(np.pi/nl); inner=mid-np.sqrt(rho**2-half**2)
    for i in range(nl):
        pc=(i+0.5)/nl*2*np.pi-np.pi; rc=np.array([np.sin(pc),0,-np.cos(pc)]);tc=np.array([np.cos(pc),0,np.sin(pc)]); cc=GC+rc*Rf
        a0=abs(np.arctan2(inner*np.sin(np.pi/nl),inner*np.cos(np.pi/nl)-Rf))
        m=52; an=np.linspace(-a0,a0,m+1); an=(an[1:]+an[:-1])/2; d=rc[None]*np.cos(an)[:,None]+tc[None]*np.sin(an)[:,None]; t=-rc[None]*np.sin(an)[:,None]+tc[None]*np.cos(an)[:,None]
        T=cc+d*rho; w=2*a0*rho/m*1.03; gg=np.abs(np.arctan2(T[:,0]-GC[0],-(T[:,2]-GC[2])))/np.pi
        for yy in (-1.5,1.5):
            keep=T[:,2]>-4; arr=prog(np.minimum(gg+0.012,1))+rng.normal(0,0.2,m)*np.clip((1-gg)*10,0,1)
            b.add('auto',(w,3.0,2.3),basis(t,d)[keep],(T+[0,yy+(1.6 if i%2 else -1.6),0])[keep],np.minimum(arr,8.95)[keep],lod='lo')
        pcu=(i)/nl*2*np.pi-np.pi; rcu=np.array([np.sin(pcu),0,-np.cos(pcu)]);tcu=np.array([np.cos(pcu),0,np.sin(pcu)])
        T=GC+rcu*(inner-3.0); g_=abs(pcu)/np.pi
        if T[2]>-1: b.add('post',(2.0,2.0,7.2),basis(tcu[None],-rcu[None]),T[None],np.array([min(prog(g_)+0.4,8.9)]),gold=True,lod='lo')
    nk=sum(len(r['T']) for r in b.rows)
    # keystone: oversized gilded block locking the crown
    X_=np.array([[1.0,0,0]]);Z_=np.array([[0,0,1.0]])
    for (kind,dm,of,gd) in (('wedge',(8.6,15.5,17.0),(0,0,67.2),False),('wedge',(6.0,17.2,12.5),(0,0,67.6),True),('auto',(11.2,17.6,1.6),(0,0,75.6),True),('auto',(9.4,15.0,1.5),(0,0,77.1),False),('auto',(6.4,10.5,1.4),(0,0,78.5),False),('post',(3.0,3.0,9.5),(0,0,83.5),True),('post',(1.5,1.5,6.0),(3.2,0,81.5),False),('post',(1.5,1.5,6.0),(-3.2,0,81.5),False),('cube',(3.2,18.6,3.2),(0,0,68.5),True),('post',(2.2,2.2,7.0),(0,0,56.0),True)):
        b.add(kind,dm,basis(X_,Z_),(GC+np.array(of))[None],np.array([9.15]),gold=gd,lod='mid')
    # threshold stair the bridge lands on
    for lv in range(7):
        w=34-lv*3.2;dp=24-lv*2.2;z=-1.0+lv*0.95; nx=max(2,int(w/3.4));ny=max(2,int(dp/3.0)); gx,gy=np.meshgrid((np.arange(nx)+0.5)/nx*w-w/2,(np.arange(ny)+0.5)/ny*dp-dp/2); T=np.stack([gx.ravel(),GD+gy.ravel(),np.full(gx.size,z)],1)
        edge=(np.abs(gx.ravel())>w/2-3.6)|(np.abs(gy.ravel())>dp/2-3.2)|(lv==6); T=T[edge]
        b.add('auto',(w/nx,dp/ny,0.95),np.tile(np.eye(3),(len(T),1,1)),T,-5.0,lod='lo')
    return b,nk
def gate_path(L,t,rnd):
    tau=L['a']-t; f=f_(tau,1.3); d=L['T']-GC; r=np.hypot(d[:,0],d[:,2]); ph=np.arctan2(d[:,0],-d[:,2]); y=d[:,1]
    rr=r+f*(1.5+9.5*rnd[:,0])+3*f*np.sin(ph*3+t*0.4+rnd[:,3]*6)*0.4; pp=ph-0.20*f*(1+0.5*rnd[:,1]); yy=y+f*(rnd[:,2]-0.5)*9+0.16*f*f*np.sin(pp*2+rnd[:,3])
    P=np.stack([GC[0]+rr*np.sin(pp),GC[1]+yy,GC[2]-rr*np.cos(pp)],1); fl=tau>0
    zf=skim(P[:,2],5+4*rnd[:,1],6.0); k=sm5(np.minimum(f/2.0,1)); P[:,2]=np.where(fl,P[:,2]*(1-k)+np.maximum(zf,P[:,2])*k,P[:,2])
    ang=f*(0.35+1.1*rnd[:,3]); q=qmul(qaxis(L['ax'],ang),L['q']); q=qmul(qaxis(np.tile([0,1.0,0],(len(ph),1)),(pp-ph)*-1),q)
    return P,q
def key_path(t):
    """keystone glides down into the crown"""
    tau=np.maximum(9.15-t,0); f=f_(tau,0.9); T=GC+np.array([0,0,67.5]); P=T+np.array([1.2*f*np.sin(0.5*f),-5.0*f*0.35,4.6*f]); return P,f

# =============================================================== BRIDGE (a skipped stone)
BPTS=np.array([[41.5,2.0],[41.5,22],[40,47],[35,78],[28,110],[20.5,146],[12.5,182],[5.5,215],[0.8,240],[0,250]])
_s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(BPTS,axis=0),axis=1))]); BCS=CubicSpline(_s,BPTS); BLEN=_s[-1]
SP=np.array([44,39,35,31,28,25,22.5,20,18,15.5,13.5]); SP=SP*BLEN/SP.sum(); SB=np.concatenate([[0],np.cumsum(SP)])
ZP=4.4
def deck_z(s):
    s=np.asarray(s,float); i=np.clip(np.searchsorted(SB,s,side='right')-1,0,len(SP)-1); u=np.clip((s-SB[i])/SP[i],0,1); return ZP+0.5*np.maximum(0,(s-BLEN+30)/30)+SP[i]*0.115*4*u*(1-u)
def bxyz(s): 
    p=BCS(s); return np.stack([p[...,0],p[...,1],deck_z(s)],-1)
def bframe(s):
    e=0.05; a=bxyz(np.maximum(s-e,0));c=bxyz(np.minimum(s+e,BLEN)); t=c-a; t/=np.linalg.norm(t,axis=-1,keepdims=True); return t
def barr(s): return np.interp(s,[0,60,64,84,112,160,BLEN],[-9,-0.6,0.3,3.3,5.0,6.6,9.0])
def bridge_layout(rng):
    b=Batch(); up=np.array([0,0,1.0]); W=4.6
    for i in range(len(SP)):
        L=SP[i]; n=int(round(L/1.18)); u=(np.arange(n)+0.5)/n; s=SB[i]+u*L
        # arch ring
        rise=L*0.115+ZP-0.75-1.15; sp=L-1.6; uz=lambda uu:0.35+rise*(1-np.abs(2*uu-1)**2.35)
        nv=int(round(L*1.22/1.15)); uu=np.linspace(0.02,0.98,600); zz=uz(uu); xx=uu*sp; ds=np.concatenate([[0],np.cumsum(np.hypot(np.diff(xx),np.diff(zz)))]); at=np.interp((np.arange(nv)+0.5)/nv*ds[-1],ds,uu); e=1e-3
        ss=SB[i]+0.8+at*sp; pz=uz(at); dz=(uz(at+e)-uz(at-e))/(2*e*sp); tt=BCS(ss,1); tt/=np.linalg.norm(tt,axis=1,keepdims=True); tan=np.stack([tt[:,0],tt[:,1],dz],1); tan/=np.linalg.norm(tan,axis=1,keepdims=True); side=np.stack([-tt[:,1],tt[:,0],0*dz],1); nr=np.cross(tan,side)*1.0; nr=np.where(nr[:,2:3]<0,-nr,nr)
        for j in range(3):
            T=np.concatenate([BCS(ss),pz[:,None]],1)+side*((j-1)*W/3)+nr*0.5
            b.add('auto',(ds[-1]/nv*1.03,W/3,1.1),basis(tan,nr),T,barr(ss)-0.75+rng.normal(0,0.16,nv)+0.12*j,lod='mid')
        # deck slabs
        t3=bframe(s); z=np.cross(t3,np.cross(up,t3)); P=bxyz(s); sd=np.cross(up,t3); sd/=np.linalg.norm(sd,axis=1,keepdims=True)
        for j in range(2): b.add('auto',(L/n*1.04,W/2+0.15,0.42),basis(t3,z),P+sd*((j-0.5)*(W/2+0.1))-z*0.21,barr(s)+rng.normal(0,0.12,n)+0.1*j,lod='mid')
        # string course under deck edge
        for sg in (-1,1): b.add('auto',(L/n*1.04,0.42,0.36),basis(t3,z),P+sd*sg*(W/2+0.12)-z*0.58,barr(s)-0.25+rng.normal(0,0.1,n),lod='lo')
        # spandrel colonnettes
        m=int(L/2.1); us=(np.arange(m)+0.5)/m; ss2=SB[i]+us*L; ua=np.clip((us*L-0.8)/sp,0,1); top=deck_z(ss2)-0.85; bot=uz(ua)+1.0; hh=top-bot; kp=hh>0.55
        tt=BCS(ss2,1);tt/=np.linalg.norm(tt,axis=1,keepdims=True); sd2=np.stack([-tt[:,1],tt[:,0],0*us],1); x3=np.stack([tt[:,0],tt[:,1],0*us],1)
        for sg in (-1,1):
            for k in np.nonzero(kp)[0]: b.add('post',(0.50,0.50,hh[k]+0.1),basis(x3[k:k+1],up[None]),(np.r_[BCS(ss2[k]),(top[k]+bot[k])/2]+sd2[k]*sg*(W/2-0.45))[None],barr(ss2[k:k+1])-0.4,lod='lo')
        # slender bollards along the edge
        m=max(3,int(L/3.2)); sp_=SB[i]+(np.arange(m)+0.5)/m*L; P=bxyz(sp_); t3=bframe(sp_); sd=np.cross(up,t3); sd/=np.linalg.norm(sd,axis=1,keepdims=True); x3=t3.copy();x3[:,2]=0
        for sg in (-1,1): b.add('post',(0.26,0.26,0.92),basis(x3,np.tile(up,(m,1))),P+sd*sg*(W/2-0.18)+up*0.42,barr(sp_)+0.5,lod='lo')
    # piers with cutwaters
    for i in range(len(SB)):
        s=SB[i]; p=BCS(s); tt=BCS(s,1);tt=tt/np.linalg.norm(tt); sd=np.array([-tt[1],tt[0],0]); x=np.r_[tt,0]; big=1.0 if i<6 else 0.8
        for lv in range(6):
            z=-1.8+lv*0.95; w=(W+1.7-lv*0.22)*big; n=4
            for j in range(n): b.add('auto',(2.3*big-lv*0.1,w/n,0.95),basis(x[None],up[None]),(np.r_[p,z]+sd*((j+0.5)/n-0.5)*w)[None],np.array([barr(s)-1.5+0.12*lv+0.1*rng.random()]),old=0.9,lod='mid')
        for sg in (-1,1): 
            R=basis((x+sd*sg)[None]/1.4142,up[None])
            for lv in range(4): b.add('cube',(1.55*big,1.55*big,0.95),R,(np.r_[p,-1.4+lv*0.95]+sd*sg*(W/2+0.75-lv*0.08)*big)[None],np.array([barr(s)-1.2+0.12*lv]),old=0.9,lod='mid')
            b.add('post',(0.55,0.55,2.4),basis(x[None],up[None]),(np.r_[p,ZP+1.0]+sd*sg*(W/2+0.25))[None],np.array([barr(s)+0.3]),lod='mid')
            b.add('drum',(0.62,0.62,0.5),basis(x[None],up[None]),(np.r_[p,ZP+2.45]+sd*sg*(W/2+0.25))[None],np.array([barr(s)+0.6]),gold=True,lod='mid')
    return b
def bridge_hop(L,rnd): return 19.0+10.0*rnd[:,1], 4.0+6.5*rnd[:,2]
def bridge_path(L,t,rnd):
    """every stone skips over the lake toward its place, then leaps home"""
    tau=L['a']-t; f=f_(tau,0.75); T=L['T']; s=L['s']; tt=BCS(s,1); tt/=np.linalg.norm(tt,axis=1,keepdims=True); sd=np.stack([-tt[:,1],tt[:,0]],1); lam,hh=bridge_hop(L,rnd)
    D=25.0*f; s2=np.minimum(s+D,BLEN+200); over=np.maximum(s2-BLEN,0); C=BCS(np.minimum(s2,BLEN)); tq=BCS(np.minimum(s2,BLEN),1); tq/=np.linalg.norm(tq,axis=1,keepdims=True); sq=np.stack([-tq[:,1],tq[:,0]],1); base=BCS(s); off=((T[:,:2]-base)*sd).sum(1); along=((T[:,:2]-base)*tt).sum(1)
    k=sm5(D/(0.75*lam)); sgn=np.where(rnd[:,0]<0.5,-1,1.0); lat=off*(1-k)+k*sgn*(1.0+10.0*rnd[:,3]**1.3+0.12*D)
    P=np.zeros_like(T); P[:,:2]=C+tq*(over+along*(1-k))[:,None]+sq*lat[:,None]
    P[:,2]=T[:,2]*(1-k)+k*0.15+hh*np.abs(np.sin(np.pi*D/lam))**0.85*(1-0.35*np.minimum(D/160,1))-30*np.maximum(D-110-40*rnd[:,2],0)/50; P[:,2]=np.maximum(P[:,2],-12)
    q=qmul(qaxis(L['ax'],f*(0.9+1.6*rnd[:,3])),L['q']); return P,q
# =============================================================== TOWER
TURNS=4.5
def tr(u): return 66*(1-0.58*u**0.80)
def tz(u): return -2+TH*u**1.04
def tower_layout(rng):
    b=Batch(); up=np.array([0,0,1.0]); uu=np.linspace(0,1,8000); arr=lambda u:np.interp(u,[0,0.36,0.50,0.64,0.75,1.0],[-9,-1.0,2.6,4.6,6.4,14.0])
    th=2*np.pi*TURNS*uu; P=np.stack([tr(uu)*np.cos(th),tr(uu)*np.sin(th),tz(uu)],1); ds=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))])
    def fr(u,off):
        a=2*np.pi*TURNS*u+off; e=1e-5; a2=2*np.pi*TURNS*(u+e)+off; p=np.stack([tr(u)*np.cos(a),tr(u)*np.sin(a),tz(u)],1); p2=np.stack([tr(u+e)*np.cos(a2),tr(u+e)*np.sin(a2),tz(u+e)],1); t=p2-p; t/=np.linalg.norm(t,axis=1,keepdims=True); rad=np.stack([np.cos(a),np.sin(a),0*a],1); nz=np.cross(rad,t)*1.0; nz=np.where(nz[:,2:3]<0,-nz,nz); return p,t,rad,nz
    for off in (0,np.pi):
        n=int(ds[-1]/3.3); u=np.interp((np.arange(n)+0.5)/n*ds[-1],ds,uu); p,t,rad,nz=fr(u,off); a=arr(u)
        for j,(ro,w) in enumerate(((-2.6,5.0),(2.6,5.4))): b.add('auto',(3.35,w,1.5),basis(t,nz),TC+p+rad*ro,a+rng.normal(0,0.2,n)+0.1*j,lod='lo')
        b.add('auto',(3.3,2.2,1.9),basis(t,nz),TC+p+rad*6.2-nz*1.5,a+0.3+rng.normal(0,0.1,n),lod='lo')
        b.add('post',(0.95,1.1,2.9),basis(t,np.tile(up,(n,1))),TC+p+rad*5.5+up*2.3,a+0.6+rng.normal(0,0.1,n),lod='lo')
        # columns + arches to the next winding of the other strand
        m=int(ds[-1]/13.0); uc=np.interp((np.arange(m)+0.5)/m*ds[-1],ds,uu); p,t,rad,nz=fr(uc,off); up2=uc+0.5/TURNS; ok=up2<1; hgt=np.where(ok,tz(np.minimum(up2,1))-tz(uc)-2.6,0); rtop=tr(np.minimum(up2,1))
        for k in np.nonzero(ok)[0]:
            spring=max(4.0,hgt[k]-7.4); nd=max(2,int(round(spring/5.2))); z=(np.arange(nd)+0.5)/nd*spring; rr=tr(uc[k])+3.2+(rtop[k]-tr(uc[k]))*z/hgt[k]; T=TC+rad[k]*rr[:,None]; T[:,2]=p[k,2]+0.8+z
            b.add('drum',(2.7,2.7,spring/nd),np.tile(basis(t[k:k+1]*[1,1,0],up[None]),(nd,1,1)),T,arr(uc[k:k+1])+0.5+0.28*np.arange(nd),lod='lo')
            b.add('auto',(4.0,4.0,1.2),basis(t[k:k+1]*[1,1,0],up[None]),(TC+rad[k]*(tr(uc[k])+3.2+(rtop[k]-tr(uc[k]))*spring/hgt[k])+np.array([0,0,p[k,2]+0.8+spring+0.3]))[None],arr(uc[k:k+1])+0.5+0.28*nd,gold=(k%2==0),lod='lo')
            if k+1<m and ok[k+1]: # arch between this and next column
                z0=p[k,2]+1.6+spring; z1=p[k+1,2]+1.6+max(4.0,hgt[k+1]-7.4); r0=tr(uc[k])+3.2+(rtop[k]-tr(uc[k]))*spring/hgt[k]; A=TC+rad[k]*r0+np.array([0,0,z0]); B=TC+rad[k+1]*(tr(uc[k+1])+3.2+(rtop[k+1]-tr(uc[k+1]))*0.85)+np.array([0,0,z1]); c=(A+B)/2; hx=(B-A)/2; R_=np.linalg.norm(hx); nn=13; an=np.pi*(np.arange(nn)+0.5)/nn; T=c-hx*np.cos(an)[:,None]+up*(R_*0.92*np.sin(an))[:,None]; tg=hx*np.sin(an)[:,None]+up*(R_*0.92*np.cos(an))[:,None]; tg/=np.linalg.norm(tg,axis=1,keepdims=True); on=np.cross(tg,np.tile(rad[k],(nn,1))); on=np.where((on*(T-c)).sum(1,keepdims=True)<0,-on,on)
                b.add('auto',(np.pi*R_/nn*1.02,3.0,2.0),basis(tg,on),T,arr(uc[k:k+1])+1.2+0.28*nd+0.06*np.arange(nn),lod='lo')
    # stepped plinth
    for lv in range(5):
        R0=80-lv*3.2; n=int(2*np.pi*R0/5.2); a=(np.arange(n)+0.5*(lv%2))/n*2*np.pi; rad=np.stack([np.cos(a),np.sin(a),0*a],1); tan=np.stack([-np.sin(a),np.cos(a),0*a],1)
        b.add('auto',(5.2,5.6,1.7),basis(tan,np.tile(up,(n,1))),TC+rad*R0+up*(-0.4+lv*1.6),-9.0,old=0.9,lod='lo')
    return b
def tower_path(L,t,rnd):
    tau=L['a']-t; f=f_(tau,1.2); d=L['T']-TC; r=np.hypot(d[:,0],d[:,1]);th=np.arctan2(d[:,1],d[:,0])
    rr=r+f*(2.5+8.5*rnd[:,0])+2.0*f*np.sin(3*th+0.5*t+6*rnd[:,3])*0.5; tt=th-f*(0.16+0.07*rnd[:,1]); z=d[:,2]-f*(3.0+9.0*rnd[:,2])+3.0*f*np.sin(2*tt+rnd[:,3]*4)*0.6
    k=sm5(np.minimum(f/2,1)); z2=skim(z,14+22*rnd[:,1],12); z=np.where(tau>0,z*(1-k)+np.maximum(z,z2)*k,z)
    P=TC+np.stack([rr*np.cos(tt),rr*np.sin(tt),z],1); q=qmul(qaxis(L['ax'],f*(0.3+0.8*rnd[:,3])),L['q']); return P,q

# =============================================================== free flight
RP=np.array([[-620,-330,330],[-400,-190,205],[-250,-105,128],[-150,-62,84],[-70,-26,60],[0,-4,50],[62,-16,46],[112,-70,52],[118,-160,74],[84,-260,104],[30,-340,150],[-60,-400,215],[-70,-500,290],[30,-540,370],[110,-460,460],[60,-370,560],[-40,-380,690],[-60,-470,860]],float)
_r=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(RP,axis=0),axis=1))]); RCS=CubicSpline(_r,RP); RLEN=_r[-1]
def river_init(rng,n):
    s=rng.random(n)*RLEN; s=s+18*np.sin(s/31.0)+9*np.sin(s/13.0+1); r=np.abs(rng.normal(0,1,n))**0.8; return dict(s=s,r=r,a=rng.random(n)*2*np.pi,v=rng.normal(0,0.7,n),ph=rng.random((n,3))*6.28)
def river_path(I,t):
    v=15.0; s=np.mod(I['s']+(v+I['v'])*t,RLEN); C=RCS(s); T=RCS(s,1); T/=np.linalg.norm(T,axis=1,keepdims=True); sd=np.cross(T,[0,0,1.0]); sd/=np.linalg.norm(sd,axis=1,keepdims=True); up=np.cross(sd,T)
    w=10.5*(1+0.45*np.sin(s/47.0+0.6*t)+0.25*np.sin(s/19.0-0.9*t))*(1+0.8*sstep(500,1200,s))*(1+0.6*sstep(380,60,s)); a=I['a']+0.22*t+s/120.0
    ox=I['r']*np.cos(a)*w*1.25+5*np.sin(s/60.0+0.5*t); oz=I['r']*np.sin(a)*w*0.50+3.5*np.sin(s/43.0+0.7*t+1)
    return C+sd*ox[:,None]+up*oz[:,None]+0.6*np.stack([np.sin(t*0.9+I['ph'][:,k]) for k in range(3)],1)
def murmur_init(rng,n):
    q=rng.normal(size=(n,3)); q/=np.linalg.norm(q,axis=1,keepdims=True); q*=rng.random((n,1))**(1/2.4); return q
def murmur_path(q,t,C,scale,seed,vel,axis):
    """domain-warped ball: folds into caustic sheets, like starlings"""
    rg=np.random.default_rng(seed); p=q.copy()
    for k,(fr,am) in enumerate(((1.1,0.75),(1.9,0.42),(3.3,0.24),(5.6,0.13))):
        M=rg.normal(size=(3,3))*fr; ph=rg.random(3)*6.28; w=rg.uniform(0.25,0.6,3)*(0.13,0.10,0.07,0.05)[k]; p=p+am*np.sin(p@M.T+ph+w*t)
    a=0.10*t+seed; c,s=np.cos(a),np.sin(a)
    p=p*np.array([1.30,0.55,0.40]); p[:,2]+=0.22*np.sin(p[:,0]*1.7+seed+0.5*t); x=p[:,0]*c-p[:,2]*s*0.6; z=p[:,0]*s*0.6+p[:,2]*c
    ax=axis/np.linalg.norm(axis); sd=np.array([-ax[1],ax[0],0]); 
    return C+vel*t+scale*(ax[None]*x[:,None]+sd[None]*p[:,1:2]+np.array([[0,0,1.0]])*z[:,None])

# =============================================================== shedding wall
def wall_layout(rng):
    b=Batch(); W=WALL; UU=W['u1']-W['u0']; HH=W['h']; cells=[]
    ux=np.r_[np.subtract(q_xy(1.0,0.0),q_xy(0.0,0.0)),0.0]; vx=np.r_[np.subtract(q_xy(0.0,1.0),q_xy(0.0,0.0)),0.0]
    def split(u0,u1,z0,z1,l):
        w,h=u1-u0,z1-z0; big=rng.uniform(3.4,7.6)
        if w<=big and h<=rng.uniform(2.6,5.2): cells.append((u0,u1,z0,z1,l)); return
        if (w>h*1.15 and w>4.2) or h<3.6: m=u0+w*rng.uniform(0.34,0.66); split(u0,m,z0,z1,l);split(m,u1,z0,z1,l)
        else: m=z0+h*rng.uniform(0.36,0.64); split(u0,u1,z0,m,l);split(u0,u1,m,z1,l)
    for l in range(2):
        z=0
        while z<HH:
            h=min(rng.choice([9.3,12.4,15.5]),HH-z); u=0
            if HH-z-h<4: h=HH-z
            while u<UU:
                w=min(rng.uniform(13,26),UU-u)
                if UU-u-w<6: w=UU-u
                split(u,u+w,z,z+h,l); u+=w
            z+=h
    c=np.array(cells); n=len(c); um=(c[:,0]+c[:,1])/2;zm=(c[:,2]+c[:,3])/2; bd=W['depth']/2; prot=rng.uniform(-0.25,0.5,n)*(c[:,4]==0)
    T=np.zeros((n,3)); x,y=q_xy(W['u0']+um,W['v0']+(c[:,4]+0.5)*bd-prot); T[:,0]=x;T[:,1]=y;T[:,2]=W['z0']+zm
    a0=um/UU;a1=zm/HH; nz_=fbm(np.stack([a0*3.0,a1*3.0,c[:,4]*0.7+3],1),4,91)
    dep=0.7+6.0*(1-a1)*0.62+3.2*a0+5.6*nz_+c[:,4]*2.8+rng.normal(0,0.22,n); dep=np.where(a1<0.10+0.12*a0,99,dep)
    R=np.stack([ux,vx,[0,0,1.0]],1)
    if np.linalg.det(R)<0: R=np.stack([-ux,vx,[0,0,1.0]],1)
    for k in range(n): b.add('auto',(c[k,1]-c[k,0],bd,c[k,3]-c[k,2]),R[None],T[k:k+1],dep[k:k+1],old=0.12,lod='mid',gap=0.994)
    return b,vx,ux
def wall_path(L,t,rnd,vx,ux):
    tau=np.maximum(t-L['a'],0); g=tau*tau/(tau+0.8); P=L['T']-vx*(g*(2.3+1.6*rnd[:,0]))[:,None]-ux*(np.maximum(tau-0.8,0)**2*(0.55+0.5*rnd[:,1]))[:,None]
    P[:,2]+=0.85*np.maximum(tau-0.55,0)**2*(0.7+0.7*rnd[:,2])+1.2*np.sin(tau*0.9+rnd[:,3]*6)*np.minimum(tau,1)*0.6
    q=qmul(qaxis(L['ax'],np.maximum(tau-0.35,0)**1.4*(0.16+0.30*rnd[:,3])),L['q']); return P,q
# =============================================================== launch from the lake
LC=pol(118,66)
def launch_init(rng,n):
    r=30*np.sqrt(rng.random(n)); a=rng.random(n)*6.283; t0=rng.uniform(-3.5,6.0,n); sz=0.8+2.4*rng.random(n)**1.8; return dict(r=r,a=a,t0=t0,sz=sz,rnd=rng.random((n,4)),ax=rand_unit(rng,n),q=rand_q(rng,n))
def launch_path(I,t):
    tau=t-I['t0']; k=np.maximum(tau+1.4,0); z=-I['sz']*0.9-1.2+1.05*k**1.75*(0.75+0.5*I['rnd'][:,0]); z=np.where(tau<-1.4,-6,z)
    u=np.maximum(tau,0); a=I['a']+0.22*u; r=I['r']*(1-0.05*u*u/(1+u)); P=np.stack([LC[0]+r*np.cos(a),LC[1]+r*np.sin(a),z],1)
    P[:,0]+=0.35*np.maximum(u-1.2,0)**2; P[:,1]-=0.9*np.maximum(u-1.0,0)**2
    q=qmul(qaxis(I['ax'],(k**1.2)*(0.10+0.25*I['rnd'][:,2])),I['q']); return P,q
