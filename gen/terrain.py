from lib import *
import time, cv2
CACHE=os.path.join(DATA,'cache'); os.makedirs(CACHE,exist_ok=True)
def azinterp(az,tab):
    k=np.array([t[0] for t in tab],float); v=np.array([t[1] for t in tab],float)
    k=np.concatenate([k-360,k,k+360]); v=np.tile(v,3); from scipy.interpolate import PchipInterpolator as P
    return P(k,v)(np.mod(az,360))

@njit(cache=True,parallel=True)
def erode(H,ndrop,seed,life,inertia,cap,dep,ero,evap,grav,minslope):
    n=H.shape[0]; R=3
    # brush
    bx=np.empty(64,np.int64);by=np.empty(64,np.int64);bw=np.empty(64);c=0;s=0.0
    for y in range(-R,R+1):
        for x in range(-R,R+1):
            d=math.sqrt(x*x+y*y)
            if d<R: bx[c]=x;by[c]=y;bw[c]=1-d/R;s+=bw[c];c+=1
    for i in range(c): bw[i]/=s
    nb=64
    for b in prange(nb):
        np.random.seed(seed*1000+b)
        for it in range(ndrop//nb):
            px=np.random.random()*(n-9)+4;py=np.random.random()*(n-9)+4
            if H[int(py),int(px)]<0.2: continue
            dx=0.0;dy=0.0;sp=1.0;w=1.0;sed=0.0
            for l in range(life):
                ix=int(px);iy=int(py);u=px-ix;v=py-iy
                a=H[iy,ix];b1=H[iy,ix+1];c1=H[iy+1,ix];d1=H[iy+1,ix+1]
                gx=(b1-a)*(1-v)+(d1-c1)*v;gy=(c1-a)*(1-u)+(d1-b1)*u
                h=a*(1-u)*(1-v)+b1*u*(1-v)+c1*(1-u)*v+d1*u*v
                dx=dx*inertia-gx*(1-inertia);dy=dy*inertia-gy*(1-inertia);L=math.sqrt(dx*dx+dy*dy)
                if L<1e-9: break
                dx/=L;dy/=L;nx=px+dx;ny=py+dy
                if nx<4 or ny<4 or nx>n-6 or ny>n-6: break
                jx=int(nx);jy=int(ny);p=nx-jx;q=ny-jy
                h2=H[jy,jx]*(1-p)*(1-q)+H[jy,jx+1]*p*(1-q)+H[jy+1,jx]*(1-p)*q+H[jy+1,jx+1]*p*q
                dh=h2-h; cc=max(-dh,minslope)*sp*w*cap
                if sed>cc or dh>0:
                    am=min(dh,sed) if dh>0 else (sed-cc)*dep
                    sed-=am; H[iy,ix]+=am*(1-u)*(1-v);H[iy,ix+1]+=am*u*(1-v);H[iy+1,ix]+=am*(1-u)*v;H[iy+1,ix+1]+=am*u*v
                else:
                    am=min((cc-sed)*ero,-dh)
                    for k in range(c): H[iy+by[k],ix+bx[k]]-=am*bw[k]
                    sed+=am
                sp=math.sqrt(max(0.0,sp*sp-dh*grav)); w*=(1-evap); px=nx;py=ny
                if h2<-0.5: break
@njit(cache=True)
def thermal(H,iters,talus):
    n,m=H.shape
    for _ in range(iters):
        D=np.zeros_like(H)
        for y in range(1,n-1):
            for x in range(1,m-1):
                h=H[y,x]
                for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
                    d=h-H[y+dy,x+dx]
                    if d>talus: t=(d-talus)*0.12; D[y,x]-=t; D[y+dy,x+dx]+=t
        H+=D
def hf_mesh(X,Y,H,zmin=-3.0,C=None,flip=False):
    ny,nx=H.shape; V=np.stack([X.ravel(),Y.ravel(),H.ravel()],1); F=grid_faces(nx,ny,flip=flip); keep=(H.ravel()[F]>zmin).any(1); F=F[keep]
    used=np.zeros(len(V),bool);used[F.ravel()]=True; mp=np.cumsum(used)-1; V2=V[used];F=mp[F]; C2=None if C is None else C.reshape(-1,C.shape[-1])[used]
    if abs(Y[0,1]-Y[0,0])>1e-6: return V2,F,C2,vnormals(V2.astype(float),F)
    gy,gx=np.gradient(H,Y[1,0]-Y[0,0],X[0,1]-X[0,0]); N=np.stack([-gx.ravel(),-gy.ravel(),np.ones(H.size)],1); N/=np.linalg.norm(N,axis=1,keepdims=True)
    return V2,F,C2,N[used]

SHORE=[(0,6800),(25,4200),(50,2600),(80,1750),(110,1300),(150,1500),(180,1500),(210,1350),(235,900),(262,700),(290,900),(315,2100),(338,4800)]
AMP=[(0,420),(25,620),(50,1250),(80,1900),(110,2150),(140,2500),(165,2250),(185,2000),(210,2500),(240,2000),(262,1500),(290,1400),(315,1150),(338,620)]
def mountains(n=2048,size=24000.0,force=False):
    p=f'{CACHE}/mount.npz'
    if os.path.exists(p) and not force: d=np.load(p); return d['X'],d['Y'],d['H']
    t=time.time(); a=np.linspace(-size/2,size/2,n); X,Y=np.meshgrid(a,a); r=np.hypot(X,Y); az=np.degrees(np.arctan2(X,Y))
    w1=fbm(grid_pts(X,Y,1/2600.,1.7),4,11).reshape(X.shape)*900; w2=fbm(grid_pts(X,Y,1/2600.,9.1),4,21).reshape(X.shape)*900
    XX,YY=X+w1,Y+w2
    rg=ridged(grid_pts(XX,YY,1/3800.,3.3),7,31,0.5).reshape(X.shape); rg2=ridged(grid_pts(XX,YY,1/1500.,8.3),6,41,0.52).reshape(X.shape); fb=fbm(grid_pts(X,Y,1/1900.,5.5),6,51).reshape(X.shape)
    sh=azinterp(az,SHORE)*(1+0.22*fbm(grid_pts(X,Y,1/1500.,2.2),4,61).reshape(X.shape)); am=azinterp(az,AMP)
    d=(r-sh); up=sstep(0,3600,d); low=sstep(-200,900,d)
    H=-30+low*95+am*(up**1.15)*(0.25+1.0*rg**1.25+0.30*rg2*rg+0.35*fb)+low*70*fb+60*low*rg2
    rgm=ridged(grid_pts(X+1.3*w1,Y+1.3*w2,1/1500.,12.7),5,141,0.46).reshape(X.shape); mid=sstep(60,1300,d)*sstep(5200,2000,d); H=H+mid*(340*(rgm-0.40))
    cell=size/(n-1); G=(H/cell).astype(np.float64)
    print('base',time.time()-t,H.max())
    def relax(G,s1=1.25):
        gy,gx=np.gradient(G); sl=np.hypot(gx,gy); B=cv2.GaussianBlur(G,(0,0),s1); w=0.95*(1-sstep(0.85,1.5,cv2.GaussianBlur(sl,(0,0),1.5)))+0.18; return G*(1-np.clip(w,0,1))+B*np.clip(w,0,1)
    for k in range(4):
        erode(G,800000,k+1,72,0.07,5.0,0.22,0.30,0.011,3.4,0.008); thermal(G,3,1.30); G[:]=relax(G,1.15); print('erode',k,round(time.time()-t,1))
    G[:]=relax(G,1.0)
    H=G*cell; np.savez(p,X=X.astype(np.float32),Y=Y.astype(np.float32),H=H.astype(np.float32)); return X,Y,H

# ---------------------------------------------------------------- quarry
QROT=np.radians(20.0)  # grid rotation: u axis roughly along cliff (north), v axis into the cliff (west)
def q_uv(X,Y): c,s=np.cos(QROT),np.sin(QROT); return (X*s*-1+Y*c),(-X*c-Y*s)   # u ~ +Y , v ~ -X
def q_xy(u,v): c,s=np.cos(QROT),np.sin(QROT); return (-u*s-v*c),(u*c-v*s)
FRONT=[(200,520),(215,330),(226,215),(238,150),(250,128),(262,128),(272,134),(279,146),(284,235),(291,420),(300,760),(312,900)]
WALL=dict(u0=-12.0,u1=66.0,v0=117.0,depth=8.8,z0=3.0,h=64.0)   # the shedding face
def quarry(step=0.62,force=False):
    p=f'{CACHE}/quarry.npz'
    if os.path.exists(p) and not force: d=np.load(p); return [d[k] for k in ('X','Y','H','C')]
    t0=time.time(); rng=np.random.default_rng(5)
    us=np.arange(-430,460)*step*1.0; vs=np.arange(120,1010)*step*0.92; U,Vv=np.meshgrid(us,vs); X,Y=q_xy(U,Vv); su,sv=us[1]-us[0],vs[1]-vs[0]; W0=WALL
    def target(x,y):
        r=np.hypot(x,y);az=np.degrees(np.arctan2(x,y)); f=azinterp(az,FRONT); d=r-f
        big=fbm(np.stack([x.ravel()/120,y.ravel()/120,np.full(x.size,1.3)],1),3,5).reshape(x.shape)
        dd=d+34*big
        T=np.interp(dd,[-40,0,4,14,20,34,40,62,70,105,112,150,170,260,420],[-12,-5,3,5,17,22,58,66,104,112,146,152,186,235,300])
        return T,d,big
    # irregular bench grid
    ul=np.concatenate([[-700],-700+np.cumsum(rng.choice([5,7,8,9,12,15,19],170))]).astype(float); vl=np.concatenate([[0],np.cumsum(rng.choice([4,5,6,8,9,12],110))]).astype(float)
    snap=lambda a,st:(np.round(a/st)+0.5)*st
    ul=np.unique(snap(ul,su));vl=np.unique(snap(vl,sv))
    lv=np.concatenate([[-12,-6,-1.5],2.6+np.cumsum(np.concatenate([[0],rng.choice([4.6,6.2,6.2,7.75,9.3,12.4],60)]))])
    uc,vc=(ul[1:]+ul[:-1])/2,(vl[1:]+vl[:-1])/2; UC,VC=np.meshgrid(uc,vc); xc,yc=q_xy(UC,VC); T,_,_=target(xc,yc); T=T+rng.normal(0,4.5,T.shape)*(T>0)
    W=WALL; uc_=(W['u0']+W['u1'])/2; jn=rng.uniform(-5,9,T.shape); reg=(VC>W['v0']+1+jn*0.8)&(UC>W['u0']-62-jn*2)&(UC<W['u1']+2); T=np.where(reg,np.maximum(T,W['h']+W['z0']+rng.uniform(-9,14,T.shape)),T); reg2=(VC>W['v0']-9+jn)&(VC<=W['v0']+6)&(UC>W['u0']-64)&(UC<W['u0']-3); T=np.where(reg2,np.maximum(T,rng.uniform(12,50,T.shape)),T); T=np.where((UC>W['u1']+2)&(UC<W['u1']+90)&(VC<W['v0']+60),np.minimum(T,rng.uniform(2,17,T.shape)),T)
    # merge neighbours into long benches
    T=0.5*T+0.5*cv2.GaussianBlur(T.astype(np.float32),(0,0),0.9); T[:, ::2]=np.where(rng.random(T[:, ::2].shape)<0.5,T[:, ::2],T[:, ::2])
    L=lv[np.clip(np.searchsorted(lv,T),0,len(lv)-1)]
    ju=0.035*noise(grid_pts(X,Y,1/1.3,3.0),3).reshape(X.shape);jv=0.035*noise(grid_pts(X,Y,1/1.3,7.0),4).reshape(X.shape)
    iu=np.clip(np.searchsorted(ul,U+ju)-1,0,len(uc)-1);iv=np.clip(np.searchsorted(vl,Vv+jv)-1,0,len(vc)-1)
    Hc=L[iv,iu]
    du=np.minimum(U+ju-ul[iu],ul[iu+1]-(U+ju));dv=np.minimum(Vv+jv-vl[iv],vl[iv+1]-(Vv+jv)); edge=np.minimum(du,dv)
    rub=fbm(grid_pts(X,Y,1/5.0,2.0),5,9).reshape(X.shape)
    Hc=Hc-0.5*sstep(0.7,0,edge)*sstep(0.05,0.3,noise(grid_pts(X,Y,1/3.1,1.0),12).reshape(X.shape))+0.35*np.maximum(rub,0)*2
    # natural rock
    T2,d,big=target(X,Y); w=fbm(grid_pts(X,Y,1/60.,4.4),4,15).reshape(X.shape)
    rg=ridged(grid_pts(X+20*w,Y-20*w,1/95.,6.6),6,17).reshape(X.shape); rg2=ridged(grid_pts(X,Y,1/26.,2.6),5,27).reshape(X.shape)
    Hn=T2*0.92+sstep(10,120,d)*(70*(rg-0.45)+16*(rg2-0.4))+sstep(-5,30,d)*(14*(rg-0.4)+8*(rg2-0.4))
    q=13.0; f=Hn/q; fl=np.floor(f);fr=f-fl; Hn=np.where(Hn>0,(fl+np.clip((fr-0.28)/0.5,0,1)**1.5*0.75+0.25*fr)*q,Hn); Hn+=1.1*rub
    m=fbm(grid_pts(X,Y,1/110.,8.8),4,33).reshape(X.shape)+0.10*fbm(grid_pts(X,Y,1/14.,8.8),3,37).reshape(X.shape)
    az=np.degrees(np.arctan2(X,Y))%360
    cutw=sstep(188,150,d)*sstep(214,236,az)*sstep(312,288,az); cut=(m+0.62*cutw-0.30>0).astype(float)
    cut=np.where((np.abs(U-(WALL['u0']+WALL['u1'])/2)<60)&(Vv>70)&(Vv<172),1.0,cut)
    cut=cv2.GaussianBlur(cut.astype(np.float32),(0,0),0.8)
    H=Hn*(1-cut)+Hc*cut
    # alcove for the shedding wall
    W=WALL; inw=(U+ju>W['u0']-0.6)&(U+ju<W['u1']+0.6)
    H=np.where(inw&(Vv+jv>W['v0']-13)&(Vv+jv<W['v0']+W['depth']),W['z0']+0.15*rub,H); cut=np.where(inw&(Vv>W['v0']-14)&(Vv<W['v0']+30),1.0,cut)
    behind=inw&(Vv+jv>=W['v0']+W['depth'])&(Vv<W['v0']+30); H=np.where(behind,np.maximum(H,W['z0']+W['h']+3.0+6*np.round(1.2*noise(np.stack([np.floor(U.ravel()/13.0)*3.7,0*U.ravel(),0*U.ravel()],1),5).reshape(X.shape))),H)
    veg=np.clip(0.5+fbm(grid_pts(X,Y,1/40.,1.0),3,55).reshape(X.shape)*1.5,0,1)
    C=np.stack([cut,veg,np.zeros_like(cut),np.zeros_like(cut)],-1).astype(np.float32)
    print('quarry',H.shape,H.max(),time.time()-t0)
    np.savez(p,X=X.astype(np.float32),Y=Y.astype(np.float32),H=H.astype(np.float32),C=C); return X,Y,H,C

def islet(cx,cy,R,Hh,seed,step=0.25,flat=None):
    n=int(2.6*R/step); a=np.linspace(-1.3*R,1.3*R,n); X,Y=np.meshgrid(a,a); X=X+cx;Y=Y+cy; w=fbm(grid_pts(X,Y,1/(R*0.7),seed*1.1),4,seed).reshape(X.shape); w2=fbm(grid_pts(X,Y,1/(R*0.7),seed*2.3+5),4,seed+9).reshape(X.shape)
    r=np.hypot(X-cx+w*R*0.7,(Y-cy+w2*R*0.7))/R
    pr=np.interp(r,[0,0.35,0.55,0.72,0.86,1.0,1.15,1.3],[1.0,0.88,0.80,0.45,0.20,0.02,-0.25,-0.6])
    rg=ridged(grid_pts(X+w*4,Y,1/(R*0.55),seed*3.1),6,seed+3).reshape(X.shape); rg2=ridged(grid_pts(X,Y,1/(R*0.16),seed*1.7),5,seed+5).reshape(X.shape)
    H=pr*Hh+Hh*0.45*(rg-0.45)*sstep(1.25,0.6,r)+Hh*0.14*(rg2-0.4)
    q=max(0.9,Hh*0.11); f=H/q; fl=np.floor(f);fr=f-fl; H=np.where(H>0,(fl+np.clip((fr-0.25)/0.5,0,1)*0.8+0.2*fr)*q,H)
    H+=0.12*fbm(grid_pts(X,Y,1/1.1,3.3),4,seed+1).reshape(X.shape)
    if flat is not None: fx,fy,fr_,fz=flat; dd=np.hypot(X-fx,Y-fy); k=sstep(fr_*1.5,fr_*0.9,dd); H=H*(1-k)+fz*k
    C=np.zeros(X.shape+(4,),np.float32); C[...,1]=0.75+0.25*w
    return X,Y,H,C
def lakebed(step=0.45):
    a=np.arange(-85,85,step); X,Y=np.meshgrid(a,a); r=np.hypot(X,Y)
    f=fbm(grid_pts(X,Y,1/16.,1.1),5,71).reshape(X.shape); rk=ridged(grid_pts(X,Y,1/9.,4.1),5,73).reshape(X.shape)
    H=-2.6-5.5*sstep(5,60,r)+1.5*f+1.2*np.maximum(rk-0.55,0)*3
    H=np.minimum(H,-0.7)
    return X,Y,H
if __name__=='__main__':
    X,Y,H=mountains(force=True); X,Y,H,C=quarry(force=True)
