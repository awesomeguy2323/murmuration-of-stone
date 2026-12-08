from lib import *
import terrain as tn, flock as fk, flora as fl, sys, time, shutil
from scipy.interpolate import PchipInterpolator
EYE=np.array([0.0,0.0,5.02]); PLAT=3.32
# ------------------------------------------------------------------ camera
VK=[(0,1.0),(0.35,3.0),(0.75,14),(1.3,38),(2.2,44),(3.3,42),(4.3,38),(5.2,40),(6.4,43),(7.5,45),(8.15,40),(8.65,20),(9.0,5.0),(9.22,-1.2),(9.5,-2.6),(9.8,-0.6),(10.1,0.4)]
def cam_tables():
    t=np.linspace(0,10.1,4041); v=PchipInterpolator(*zip(*VK))(t)
    # each little turning step pushes the body round, then it coasts
    w=np.clip(v/40,0,1); v=v*(1+0.16*w*np.sin(2*np.pi*1.28*t+0.6)+0.05*w*np.sin(2*np.pi*2.56*t+1.9))
    y=np.concatenate([[0],np.cumsum((v[1:]+v[:-1])/2*np.diff(t))]); e=np.interp(10.0,t,y); return t,y*(360.4/e)-4.0,w
_T,_Y,_W=cam_tables()
PK=[(-4,4.6),(10,4.6),(45,1.5),(75,2.0),(112,6.5),(140,11),(165,16.2),(185,17.6),(205,14.0),(235,9),(262,8),(290,4.0),(318,1.5),(340,2.6),(360,4.9)]
_rg=np.random.default_rng(77); _TR=[(f,_rg.random(5)*6.283) for f in (2.7,3.9,5.3,6.9,8.6)]
def cam(t):
    yaw=float(np.interp(t,_T,_Y)); pitch=float(PchipInterpolator(*zip(*PK))(np.clip(yaw,-4,360))); rate=(np.interp(t+0.02,_T,_Y)-np.interp(t-0.02,_T,_Y))/0.04; w=float(np.interp(t,_T,_W))
    n=lambda f,p,a:a*(np.sin(2*np.pi*f*t+p)+0.5*np.sin(2*np.pi*f*2.13*t+p*1.7+1)+0.25*np.sin(2*np.pi*f*4.7*t+p*2.3))
    tr=lambda k,a:a*sum(np.sin(2*np.pi*f*t+ph[k])/(f/2.7)**0.9 for f,ph in _TR)
    ph=2*np.pi*1.28*t; foot=w*(abs(np.sin(ph/2+0.3))**0.7-0.62)          # body rises between footfalls
    land=w*np.exp(-9*((t*1.28+0.095)%1.0)/1.28)*np.sin(2*np.pi*7.5*(((t*1.28+0.095)%1.0)/1.28))  # damped jolt as a foot lands
    yaw+=n(0.41,0.4,0.22)+tr(0,0.030)*(1+0.8*w)+0.055*land; pitch+=n(0.33,2.1,0.26)+tr(1,0.034)*(1+0.8*w)+0.30*foot+0.17*land; roll=n(0.27,1.2,0.34)+tr(2,0.026)+0.016*rate+0.55*w*np.sin(ph/2+1.0)+0.07*land
    pos=EYE+np.array([n(0.21,0.3,0.016)+0.030*w*np.sin(ph/2),n(0.17,1.9,0.016)+0.026*w*np.cos(ph/2),0.008*np.sin(2*np.pi*0.27*t)+n(0.5,1,0.004)+0.026*foot-0.004*land])
    a,e,r=np.radians([yaw,pitch,roll]); f=np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)]); rt=np.array([np.cos(a),-np.sin(a),0]); up=np.cross(rt,f)
    pos=pos+0.30*np.array([np.sin(a),np.cos(a),0])+0.03*up      # arms hold the camera out in front, so it swings on an arc
    rt2=rt*np.cos(r)-up*np.sin(r); up2=rt*np.sin(r)+up*np.cos(r); return pos,rt2,up2,f,yaw,pitch
OFPS=60; SHUTTER=0.40; READOUT=0.0085
def write_cam():
    n=int(DUR*OFPS); out=np.zeros((n,2,12),np.float32)
    for i in range(n):
        for k,tt in enumerate((i/OFPS,(i+SHUTTER)/OFPS+READOUT)): p,r,u,f,_,_=cam(tt); out[i,k]=np.concatenate([p,r,u,f])
    out.tofile(f'{DATA}/camera.bin')

def build(quick=False):
    t0=time.time(); rng=np.random.default_rng(11); S=Scene(); I34=np.eye(4)[:3]
    # particle meshes (must stay first four)
    def ico(sub):
        p=(1+5**.5)/2; V=np.array([[-1,p,0],[1,p,0],[-1,-p,0],[1,-p,0],[0,-1,p],[0,1,p],[0,-1,-p],[0,1,-p],[p,0,-1],[p,0,1],[-p,0,-1],[-p,0,1]],float); V/=np.linalg.norm(V[0]); F=np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
        for _ in range(sub):
            E={};V=list(V);G=[]
            def m(a,b):
                k=(min(a,b),max(a,b))
                if k not in E: x=(V[a]+V[b])/2;V.append(x/np.linalg.norm(x));E[k]=len(V)-1
                return E[k]
            for a,b,c in F: x,y,z=m(a,b),m(b,c),m(c,a); G+=[[a,x,z],[b,y,x],[c,z,y],[x,y,z]]
            V=np.array(V);F=np.array(G)
        return V,F
    V,F=ico(1); p0=S.mesh('drop',V,F,N=V); Vb,Fb,Cb=block((1,1,1),4,77,bevel=0.06,chips=6,rough=0.03); S.mesh('pebble',Vb,Fb,Cb)
    # fluff: a dandelion-like star of fine filaments
    r2=np.random.default_rng(4); parts=[]
    for d in rand_unit(r2,90):
        d[2]=abs(d[2])*0.75+0.15; d/=np.linalg.norm(d); d*=r2.uniform(0.75,1.1); s=np.cross(d,[0.3,0.2,1]);s/=np.linalg.norm(s); c=np.array([0,0,0.02]); parts.append((np.array([c-s*0.006,c+s*0.006,d+s*0.011,d-s*0.011]),np.array([[0,1,2],[0,2,3]])))
    parts.append((np.array([[-.010,0,-1.0],[.010,0,-1.0],[.010,0,0.02],[-.010,0,0.02]]),np.array([[0,1,2],[0,2,3]]))); parts.append((np.array([[-.035,0,-1.25],[.035,0,-1.25],[0.015,0,-0.95],[0,.035,-1.2]]),np.array([[0,1,2],[1,2,3],[0,3,2]])))
    Vf,Ff,Cf,Uf=merge(parts); S.mesh('fluff',Vf,Ff); S.mesh('spare',V,F,N=V)
    stones=add_stones(S); print('stones',time.time()-t0)
    # ---------------------------------------------------------------- landscape
    X,Y,H=tn.mountains(); st=1
    Vm,Fm,_,Nm=tn.hf_mesh(X[::st,::st].astype(float),Y[::st,::st].astype(float),H[::st,::st].astype(float),-6)
    # drop triangles that face away or sit behind the first ridges (cheap horizon test)
    S.static(S.mesh('mountains',Vm,Fm,N=Nm),MAT['MOUNT'],I34,0.3)
    X,Y,H,C=tn.quarry(); Vq,Fq,Cq,Nq=tn.hf_mesh(X.astype(float),Y.astype(float),H.astype(float),-4,C,flip=True); Nq=-Nq if Nq[:,2].mean()<0 else Nq; S.static(S.mesh('quarry',Vq,Fq,Cq,N=Nq),MAT['QUARRY'],I34,0.2)
    X,Y,Hb=tn.lakebed(); Vl,Fl,_,Nl=tn.hf_mesh(X,Y,Hb,-99); S.static(S.mesh('bed',Vl,Fl,N=Nl),MAT['BED'],I34,0.1)
    print('terrain',time.time()-t0)
    cyp=[S.mesh(f'cyp{i}',*(lambda q:(q[0],q[1],q[2]))(fl.cypress(20+i))) for i in range(4)]; cypH=[S.mesh(f'cypH{i}',*(lambda q:(q[0],q[1],q[2]))(fl.cypress(30+i,n=70000,leaf=0.0050))) for i in range(3)]; bshH=[S.mesh(f'bushH{i}',*(lambda q:(q[0],q[1],q[2]))(fl.bush(50+i,n=16000))) for i in range(3)]; con=[S.mesh(f'con{i}',*(lambda q:(q[0],q[1],q[2]))(fl.conifer(70+i))) for i in range(4)]; bsh=[S.mesh(f'bush{i}',*(lambda q:(q[0],q[1],q[2]))(fl.bush(40+i))) for i in range(4)]
    def plant(P,ids,mat,s0,s1,cols,zoff=-0.2,tilt=0.04):
        n=len(P); 
        if n==0: return
        a=rng.random(n)*6.283; R=rotz(a); tl=rng.normal(0,tilt,(n,2)); R[:,0,2]+=tl[:,0];R[:,1,2]+=tl[:,1]; s=rng.uniform(s0,s1,n); M=mat34(R*s[:,None,None],P+[0,0,zoff]); k=rng.integers(0,len(ids),n); c=np.array(cols)[rng.integers(0,len(cols),n)]*(0.75+0.5*rng.random((n,1)))
        for j,m in enumerate(ids):
            w=k==j; S.static(m,mat,M[w],rng.random(w.sum()),np.concatenate([c[w],np.zeros((w.sum(),1))],1),np.repeat(s[w][:,None],3,1))
    CG=[(0.060,0.082,0.030),(0.050,0.072,0.028),(0.075,0.092,0.034)]; BG=[(0.10,0.115,0.035),(0.14,0.13,0.045),(0.075,0.095,0.035),(0.19,0.15,0.06)]
    def scatter(X,Y,H,n,dens,slopemin=0.80,zr=(2.5,400)):
        gy,gx=np.gradient(H,np.hypot(X[1,0]-X[0,0],Y[1,0]-Y[0,0]),np.hypot(X[0,1]-X[0,0],Y[0,1]-Y[0,0])); nz=1/np.sqrt(1+gx*gx+gy*gy); w=(nz>slopemin)*(H>zr[0])*(H<zr[1])*dens; w=w.ravel()/w.sum(); i=rng.choice(w.size,n,p=w); return np.stack([X.ravel()[i],Y.ravel()[i],H.ravel()[i]],1)
    X,Y,H,C=[a.astype(float) for a in tn.quarry()]
    r=np.hypot(X,Y); cl=np.clip(fbm(grid_pts(X,Y,1/45.,2.0),4,77).reshape(X.shape)*2.2+0.12,0,1)**2
    P=scatter(X,Y,H,1500,cl*(0.25+C[...,1])*(0.35+(1-C[...,0])),0.72); plant(P,cyp,MAT['LEAF'],0.45,1.15,CG)
    P=scatter(X,Y,H,6500,(0.2+cl)*(0.3+C[...,1])*(0.5+(1-C[...,0])),0.60); plant(P,bsh,MAT['LEAF'],0.5,2.2,BG,-0.15)
    # waterfalls that follow the real cliff profile
    from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator as RG
    Uq,Vq_=tn.q_uv(X,Y); hq=RG((Vq_[:,0],Uq[0]),H,bounds_error=False,fill_value=-12); G_falls=[]
    for k,(az,wd,zt) in enumerate(((225.3,5.2,61),(229.2,2.0,57),(238.6,3.4,59))):
        d=pol(az,1.0); sdv=np.array([d[1],-d[0],0]); r=np.arange(60,520,0.4); u_,v_=tn.q_uv(r*d[0],r*d[1]); h=hq(np.stack([v_,u_],1)); env=np.maximum.accumulate(h)
        if env.max()<zt: zt=env.max()*0.9
        z=np.linspace(zt,-0.4,110); rr=r[np.clip(np.searchsorted(env,z),0,len(r)-1)]-1.6; rr=np.minimum.accumulate(rr); rr=np.minimum(rr,rr[0]-0.16*np.sqrt(np.maximum(zt-z,0)*2)*2.0); rr=np.convolve(np.pad(rr,3,'edge'),np.ones(7)/7,'valid'); 
        lip=np.interp(np.arange(110),[0,1,2,3,5],[2.6,1.3,0.55,0.15,0.0]); rr=rr+lip; z=z.copy(); z[:4]=z[0]+np.array([0.25,0.22,0.12,-0.15]); 
        for lay in range(3):
            w=wd*(0.60+0.55*np.linspace(0,1,110))*(1-0.18*lay); nw=13; uu=np.linspace(0,1,nw); c=d[None]*(rr-0.45*lay-0.0)[:,None]; c[:,2]=z; c=c+sdv*(0.5*lay-0.5+0.8*np.sin(np.linspace(0,5,110)+lay))[:,None]; Vf=(c[:,None]+sdv*((uu[None]-0.5)*w[:,None])[...,None]-d*(0.45*np.sin(np.pi*uu)[None,:]*np.linspace(0.2,1,110)[:,None])[...,None]).reshape(-1,3); Uf=np.stack([np.tile(uu,110),np.repeat(np.linspace(0,1,110),nw)],1); pass
            S.static(S.mesh(f'fall{k}_{lay}',Vf,grid_faces(nw,110),None,Uf),MAT['FALL'],I34,0.13*k+0.31*lay+0.05,(zt*1.0,wd,26.0+3*lay,0),flags=1)
        G_falls.append((d*(rr[-1]-2.5),wd,zt)); print('fall',az,round(float(rr[0])),round(float(rr[-1])),round(float(zt)))
    G0=dict(falls=G_falls)
    isl=[(*fk.BPTS[0]+np.array([3.0,-9.0]),15.0,7.5,101,(41.5,-1.5,6.5,fk.ZP+0.0),12),(*pol(136,150)[:2],20.0,30.0,102,None,9),(*pol(149,245)[:2],24.0,44.0,103,None,12),(*pol(211,190)[:2],22.0,24.0,104,None,14),(*pol(318,260)[:2],26.0,40.0,105,None,14),(*pol(334,420)[:2],30.0,30.0,106,None,10),(*pol(27,360)[:2],24.0,22.0,107,None,9),(*pol(64,230)[:2],22.0,26.0,108,None,10),(*pol(98,300)[:2],34.0,52.0,109,None,16)]
    for i,(cx,cy,R,Hh,sd,flat,nt) in enumerate(isl):
        X,Y,H,C=tn.islet(cx,cy,R,Hh,sd,step=0.22 if R<16 else 0.34,flat=flat); Vi,Fi,Ci,Ni=tn.hf_mesh(X,Y,H,-2.5,C); S.static(S.mesh(f'isl{i}',Vi,Fi,Ci,N=Ni),MAT['QUARRY'],I34,0.4+i*0.01)
        d=np.ones_like(H)
        if flat is not None: d=(np.hypot(X-flat[0],Y-flat[1])>flat[2]*1.2)*1.0
        P=scatter(X,Y,H,nt,d*np.maximum(H,0)**1.2,0.62,(1.5,400)); plant(P,cypH if i<2 else cyp,MAT['LEAF'],0.5,1.1 if R<16 else 1.35,CG,-0.4); P=scatter(X,Y,H,nt*(16 if i==0 else 9),d,0.5,(1.2,400)); plant(P,bshH if i<2 else bsh,MAT['LEAF'],0.3,1.2,BG,-0.1)
    # forest on the far shore
    X,Y,H=[a.astype(float) for a in tn.mountains()]; r=np.hypot(X,Y); az=np.degrees(np.arctan2(X,Y))%360; sh=tn.azinterp(az,tn.SHORE)
    fd=np.clip(fbm(grid_pts(X,Y,1/420.,6.0),4,177).reshape(X.shape)*2.0+0.55,0.02,1)*((az>38)&(az<243))*(r<sh*1.1+1500)*(1-0.93*sstep(330,480,H+90*fbm(grid_pts(X,Y,1/300.,2.0),3,178).reshape(X.shape)))/np.maximum(r/1500,1)**1.5
    P=scatter(X,Y,H,160000,fd*(1-sstep(560,760,H)),0.55,(3,760)); P[:,:2]+=rng.uniform(-6,6,(len(P),2)); plant(P,con,MAT['LEAF'],11,25,[(0.040,0.058,0.026),(0.050,0.066,0.026),(0.032,0.050,0.026),(0.075,0.078,0.026)],-1.0,0.02)
    print('flora',time.time()-t0)
    # ---------------------------------------------------------------- the pier underfoot
    def pave(cells,name,lod_n,zt,old):
        # cells: list of (x,y,ang,l,w); unique hi-res slab per class
        protos=[]
        for k in range(9): Vp,Fp,Cp=block((1.3,0.95,0.34),lod_n,500+k*13,bevel=0.030,chips=7,rough=0.012,sawn=True); Cp[:,1]=np.clip((-Vp[:,2]+0.12)*4,0,1); protos.append(S.mesh(f'{name}{k}',Vp,Fp,Cp))
        cells=np.array(cells); n=len(cells); k=rng.integers(0,9,n); R=rotz(cells[:,2]+np.pi*rng.integers(0,2,n)); tl=rng.normal(0,0.009,(n,2)); R[:,2,0]+=tl[:,0];R[:,2,1]+=tl[:,1]; sc=np.stack([cells[:,3]/1.3,cells[:,4]/0.95,np.full(n,1.0)],1); T=np.stack([cells[:,0],cells[:,1],zt-0.17+rng.normal(0,0.010,n)],1); M=mat34(R,T,sc)
        for j in range(9): w=k==j; S.static(protos[j],MAT['PAVE'],M[w],rng.random(w.sum())*0.55+0.02,(old,0,0,0),sc[w])
    PR=4.5; cells=[]; y=-PR-0.6; ang=np.radians(17)
    while y<PR+0.6:
        w=rng.uniform(0.62,1.05); x=-PR-1+rng.uniform(-0.6,0.6)
        while x<PR+1:
            l=rng.uniform(0.75,1.65); cx,cy=x+l/2,y+w/2
            if np.hypot(cx,cy)<PR+0.25*rng.normal()*0.6: cells.append((cx*np.cos(ang)-cy*np.sin(ang),cx*np.sin(ang)+cy*np.cos(ang),ang,l-0.035,w-0.035))
            x+=l
        y+=w
    pave(cells,'pv',74,PLAT,1.0)
    # drum of ashlar under the platform
    for lv in range(6):
        R0=PR-0.35+0.05*lv; n=15; a=(np.arange(n)+0.5*(lv%2))/n*6.283; rad=np.stack([np.cos(a),np.sin(a),0*a],1);tan=np.stack([-np.sin(a),np.cos(a),0*a],1); w=2*np.pi*R0/n
        ids=np.array(stones['brick']['shi']); k=rng.integers(0,len(ids),n); sc=np.tile([w/1.9,1.1,0.62/0.9],(n,1)); M=mat34(basis(tan,np.tile([0,0,1.0],(n,1))),rad*R0+np.array([0,0,PLAT-0.62-0.62*lv]),sc)
        for j in range(n): S.static(int(ids[k[j]]),MAT['PAVE'],M[j],rng.random(),(0.9,0,0,0),sc[j])
    V,F=[],[]; n=64; a=np.arange(n)/n*6.283; V=np.concatenate([[[0,0,PLAT-0.055]],np.stack([np.cos(a)*(PR-0.3),np.sin(a)*(PR-0.3),0*a+PLAT-0.055],1)]); F=np.stack([np.zeros(n,int),1+np.arange(n),1+(np.arange(n)+1)%n],1); S.static(S.mesh('soil',V,F),MAT['SOIL'],I34,0.5)
    # causeway to the tower
    ca=np.arctan2(fk.TC[1]+78,fk.TC[0]); cd=np.array([np.cos(ca),np.sin(ca)]);cn=np.array([-cd[1],cd[0]]); Lc=np.hypot(fk.TC[0],fk.TC[1])-80; near=[];far=[]; s=PR-0.4
    while s<Lc:
        l=rng.uniform(0.7,1.1)*(1 if s<40 else 1.8); w=-2.1
        while w<2.1:
            ww=rng.uniform(0.8,1.5) if s<40 else 2.1; ww=min(ww,2.1-w+0.05); 
            if 2.1-(w+ww)<0.35: ww=2.1-w
            c=cd*(s+l/2)+cn*(w+ww/2); (near if s<40 else far).append((c[0],c[1],ca,l-0.035,ww-0.035)); w+=ww
        s+=l
    pave(near,'pn',40,PLAT-0.02,0.9); pave(far,'pf',8,PLAT-0.02,0.7)
    b=fk.Batch(); m=int((Lc-PR)/2.4); s=PR+(np.arange(m)+0.5)*2.4; xd=np.r_[cd,0]
    for lv in range(4):
        for sg in (-1,1): b.add('auto',(2.4,1.0,0.8),np.tile(basis(xd[None],np.array([[0,0,1.0]])),(m,1,1)),np.stack([cd[0]*s+cn[0]*sg*1.62,cd[1]*s+cn[1]*sg*1.62,0*s+PLAT-0.74-0.8*lv],1)+np.array([*(cd*0.0),0]),-9,old=0.9,lod='mid')
    Vs=np.array([[*(cd*(PR-1)+cn*w),PLAT-0.10] for w in (-2,2)]+[[*(cd*Lc+cn*w),PLAT-0.10] for w in (2,-2)]); S.static(S.mesh('soil2',Vs,np.array([[0,1,2],[0,2,3]]),N=np.tile([0,0,1.0],(4,1))),MAT['SOIL'],I34,0.5)
    # lamp posts down the causeway
    sp=np.arange(9.0,Lc,11.0); lampP=[]
    for k_,s in enumerate(sp):
        for sg in (-1,1):
            p=np.r_[cd*s+cn*sg*1.92,PLAT]; b.add('post',(0.30,0.30,1.15),basis(xd[None],np.array([[0,0,1.0]])),(p+[0,0,0.55])[None],-9,old=0.9,lod='mid'); b.add('cube',(0.40,0.40,0.14),basis(xd[None],np.array([[0,0,1.0]])),(p+[0,0,1.18])[None],-9,old=0.6,lod='mid'); lampP.append(p+[0,0,1.36])
    lampP=np.array(lampP); nL=len(lampP); lp=[]
    def lathe(prof,seg=14): a=np.arange(seg)/seg*6.283; pr=np.array(prof); V=np.stack([np.outer(pr[:,0],np.cos(a)),np.outer(pr[:,0],np.sin(a)),np.repeat(pr[:,1:2],seg,1)],-1).reshape(-1,3); return V,grid_faces(seg,len(pr),wrap_u=True)
    parts=[lathe([(0.0,0),(0.10,0),(0.11,0.02),(0.085,0.04),(0.0,0.045)]),lathe([(0.0,0.33),(0.12,0.33),(0.125,0.345),(0.06,0.40),(0.02,0.43),(0.028,0.45),(0.0,0.475)])]
    for k in range(6): a_=k/6*6.283; v,f=lathe([(0.0,0.03),(0.007,0.03),(0.007,0.34),(0.0,0.34)],6); v=v+[0.088*np.cos(a_),0.088*np.sin(a_),0]; parts.append((v,f))
    Vl_,Fl_,_,_=merge(parts); S.static(S.mesh('lantern',Vl_,Fl_),MAT['BRONZE'],mat34(np.tile(np.eye(3),(nL,1,1)),lampP-[0,0,0.11]),0.3,(0,0,0,0))
    Vf_,Ff_=lathe([(0.0,0.06),(0.022,0.075),(0.033,0.11),(0.026,0.16),(0.010,0.22),(0.0,0.25)],10); S.static(S.mesh('flame',Vf_,Ff_),MAT['LAMP'],mat34(np.tile(np.eye(3),(nL,1,1)),lampP-[0,0,0.11]),0.5,(1.0,0.46,0.13,34.0))
    L_static=fk.emit(S,stones,b,'fixed',rng)
    # grass + flowers in the joints
    tf=[S.mesh(f'tuft{i}',*fl.tuft(60+i,n=52,h=0.11+0.035*i,spread=0.05+0.012*i,flowers=[0,0,3,5,0,4][i])) for i in range(6)]
    P=[]; cc=np.array(cells)
    for c in cc:
        for e in range(4):
            if rng.random()<0.62:
                for _ in range(rng.integers(1,4)):
                    u=rng.uniform(-0.5,0.5); lx,ly=(u*c[3],c[4]/2+0.015) if e==0 else (u*c[3],-c[4]/2-0.015) if e==1 else (c[3]/2+0.015,u*c[4]) if e==2 else (-c[3]/2-0.015,u*c[4]); x=c[0]+lx*np.cos(c[2])-ly*np.sin(c[2]);y=c[1]+lx*np.sin(c[2])+ly*np.cos(c[2]); P.append((x,y,PLAT-0.03))
    P=np.array(P); rr=np.hypot(P[:,0],P[:,1]); dn=fbm(np.stack([P[:,0]*0.6,P[:,1]*0.6,0*rr],1),3,8)+0.16*(rr-2.6); P=P[(dn>-0.02)&(rr>0.9)]
    for nc in near:
        if rng.random()<0.5: sg=rng.choice([-1,1]); P=np.vstack([P,[nc[0]+cn[0]*sg*nc[4]/2,nc[1]+cn[1]*sg*nc[4]/2,PLAT-0.05]])
    n=len(P); k=rng.integers(0,6,n); s=rng.uniform(0.6,1.7,n); R=rotz(rng.random(n)*6.28); M=mat34(R*s[:,None,None],P); 
    for j in range(6): w=k==j; S.static(tf[j],MAT['GRASS'],M[w],rng.random(w.sum()),(0.125,0.155,0.040,float([0,0,0,1,0,2][j])),np.repeat(s[w][:,None],3,1))
    # loose pebbles on the paving
    n=260; a=rng.random(n)*6.28; r=1.0+3.5*np.sqrt(rng.random(n)); sz=0.008+0.030*rng.random(n)**3; R=np.stack([np.eye(3)]*n)@rotz(rng.random(n)*6.28); S.static(1,MAT['STONE'],mat34(R*sz[:,None,None],np.stack([r*np.cos(a),r*np.sin(a),PLAT+sz*0.3],1)),rng.random(n),(0.4,0,0,0),np.repeat(sz[:,None],3,1))
    # sleeping stones on the lakebed
    n=420; r=5+62*rng.random(n)**0.8; a=rng.random(n)*6.28; sz=0.5+1.9*rng.random(n)**2; x,y=r*np.cos(a),r*np.sin(a); from scipy.interpolate import RegularGridInterpolator as RGI
    Xb,Yb,Hb=tn.lakebed(); zz=RGI((Yb[:,0],Xb[0]),Hb)(np.stack([y,x],1)); q=rand_unit(rng,n); R=rotz(rng.random(n)*6.28); tl=rng.normal(0,0.22,(n,2)); R[:,2,0]+=tl[:,0];R[:,2,1]+=tl[:,1]; fam=rng.choice(['cube','brick','slab','wedge'],n)
    for f in ('cube','brick','slab','wedge'):
        ids=stones[f]['mid']
        for j,m in enumerate(ids): w=(fam==f)&(np.arange(n)%len(ids)==j); S.static(m,MAT['STONE'],mat34(R[w]*sz[w][:,None,None],np.stack([x,y,np.minimum(zz+0.18*sz,-0.9-0.4*sz)],1)[w]),rng.random(w.sum()),(0.25,0,0,0),np.repeat(sz[w][:,None],3,1))
    print('pier',time.time()-t0)
    # ---------------------------------------------------------------- flying architecture
    G=dict(G0)
    def reg(name,batch): 
        L=fk.emit(S,stones,batch,name,rng); n=len(L['T']); L['rnd']=rng.random((n,4)); L['ax']=rand_unit(rng,n); G[name]=L; print(name,n); return L
    G['fixed']=L_static
    gb,nk=fk.gate_layout(rng); g=reg('gate',gb); bl=reg('bridge',fk.bridge_layout(rng)); 
    ss=np.linspace(0,fk.BLEN,3000); pp=fk.BCS(ss); from scipy.spatial import cKDTree; bl['s']=ss[cKDTree(pp).query(bl['T'][:,:2])[1]]
    reg('tower',fk.tower_layout(rng)); wb,vx,ux=fk.wall_layout(rng); reg('wall',wb); G['wall']['vx']=vx;G['wall']['ux']=ux
    def loose(name,n,smin,smax,pw,lod,goldf=0.02,wet=0.0,old=0.35,fams=('cube','brick','slab','wedge','post','drum','rough'),pr=(0.12,0.24,0.12,0.12,0.07,0.04,0.34)):
        fam=rng.choice(len(fams),n,p=np.array(pr)/sum(pr)); sz=smin+(smax-smin)*rng.random(n)**pw; order=np.argsort(fam,kind='stable'); sz=sz[order];fam=fam[order]; mesh=np.empty(n,int)
        for k,f in enumerate(fams): w=fam==k; ids=np.array(stones[f][lod]); mesh[w]=ids[rng.integers(0,len(ids),w.sum())]
        sc=sz[:,None]*np.stack([rng.uniform(0.8,1.2,n) for _ in range(3)],1); gold=rng.random(n)<goldf
        S.dyn(name,mesh,np.where(gold,MAT['GOLD'],MAT['STONE']),sc,rng.random(n),np.tile([old,wet,0,0],(n,1))); return sz
    N=dict(river=5200,grit=9000,m1=8000,m2=6000,m3=9000,crown=1800,launch=420)
    G['river']=fk.river_init(rng,N['river']); G['river']['n']=N['river']; loose('river',N['river'],0.35,4.4,3.0,'mid',0.015)
    G['grit']=fk.river_init(rng,N['grit']); G['grit']['r']=G['grit']['r']*1.25; G['grit']['n']=N['grit']; loose('grit',N['grit'],0.06,0.55,2.6,'lo',0.0)
    for nm in ('m1','m2','m3'): G[nm]=dict(q=fk.murmur_init(rng,N[nm]),n=N[nm]); loose(nm,N[nm],0.6,4.0 if nm=='m3' else 5.0,3.0,'lo',0.012)
    n=N['crown']; G['crown']=dict(u=rng.random(n)*1.15,a=rng.integers(0,3,n)*2.094+rng.normal(0,0.17,n),r=rng.normal(0,1,n),ph=rng.random((n,3))*6.28,n=n); loose('crown',n,0.7,4.6,2.4,'lo',0.02)
    G['launch']=fk.launch_init(rng,N['launch']); G['launch']['n']=N['launch']; sz=loose('launch',N['launch'],0.35,3.6,2.4,'hi',0.015,wet=0.9,old=0.75); G['launch']['sz']=sz
    for nm in ('river','grit','m1','m2','m3','crown','launch'): n=N[nm]; G[nm]['ax']=rand_unit(rng,n);G[nm]['q0']=rand_q(rng,n);G[nm]['w']=rng.uniform(0.15,0.75,n)
    import actors
    actors.build(S,stones,G,rng,globals())
    print('layout',time.time()-t0)
    write_cam(); 
    import pickle; pickle.dump(dict(G=G,groups=S.groups,ndyn=S.ndyn,defv=S.defv),open(f'{DATA}/anim.pkl','wb'))
    S.write(p0); print('built',time.time()-t0)

def eval_dyn(A,t):
    """all rigid instance poses at time t -> (N,7)"""
    G=A['G']; o=np.zeros((A['ndyn'],7),np.float32); o[:,3]=1
    def put(name,P,q):
        k=0
        for a,n in A['groups'][name]: o[a:a+n,:3]=P[k:k+n];o[a:a+n,3:]=q[k:k+n];k+=n
    L=G['fixed']; put('fixed',L['T'],L['q'])
    L=G['gate']; P,q=fk.gate_path(L,t,L['rnd']); kp,f=fk.key_path(t); ik=np.nonzero(np.abs(L['a']-9.15)<1e-6)[0]; an=0.50*f; c_,s_=np.cos(an),np.sin(an); piv=fk.GC+np.array([0,0,67.5]); o_=L['T'][ik]-piv; P[ik]=kp+np.stack([o_[:,0]*c_-o_[:,1]*s_,o_[:,0]*s_+o_[:,1]*c_,o_[:,2]],1); q[ik]=qmul(qaxis(np.tile([0,0,1.0],(len(ik),1)),np.full(len(ik),an)),L['q'][ik]); put('gate',P,q)
    L=G['bridge']; put('bridge',*fk.bridge_path(L,t,L['rnd'])); L=G['tower']; put('tower',*fk.tower_path(L,t,L['rnd'])); L=G['wall']; put('wall',*fk.wall_path(L,t,L['rnd'],L['vx'],L['ux']))
    spin=lambda I:qmul(qaxis(I['ax'],I['w']*t),I['q0'])
    put('river',fk.river_path(G['river'],t),spin(G['river'])); put('grit',fk.river_path(G['grit'],t),spin(G['grit']))
    for nm,C,sc,sd,v,ax in (('m1',np.array([610,-20,235.]),260,7,np.array([-9,-12,2.5]),np.array([0.15,1,0])),('m2',np.array([-420,-330,395.]),235,23,np.array([12,9,-1.5]),np.array([0.75,-0.65,0])),('m3',np.array([-300,520,250.]),215,41,np.array([14,-5,1.0]),np.array([1,0.35,0]))):
        P=fk.murmur_path(G[nm]['q'],t,C,sc,sd,v,ax); P[:,2]=fk.skim(P[:,2],25,20); put(nm,P,spin(G[nm]))
    I=G['crown']; u=I['u']+0.012*t; z=215+560*u; rr=(34+135*u**1.5)*(1+0.10*np.sin(I['ph'][:,0]+t)); a=I['a']-5.2*u*2-0.11*t; w=3+6.5*u; P=fk.TC+np.stack([rr*np.cos(a)+w*np.sin(I['ph'][:,0]+0.5*t)*I['r']*0.6,rr*np.sin(a)+w*np.cos(I['ph'][:,1]+0.4*t)*I['r']*0.6,z+w*0.8*np.sin(I['ph'][:,2]+0.6*t)],1); put('crown',P,spin(I))
    P,q=fk.launch_path(G['launch'],t); put('launch',P,q)
    import actors; actors.eval_dyn(A,t,put)
    return o
def frames(a,b,step=1):
    import pickle, actors; A=pickle.load(open(f'{DATA}/anim.pkl','rb'))
    for d in ('dyn','def','part','puff','rip'): os.makedirs(f'{DATA}/{d}',exist_ok=True)
    for f in range(a,b,step):
        eval_dyn(A,f/FPS).astype(np.float32).tofile(f'{DATA}/dyn/f{f:04d}.bin')
        if A['defv']: actors.eval_def(A,f/FPS).astype(np.float32).tofile(f'{DATA}/def/f{f:04d}.bin')
if __name__=='__main__':
    c=sys.argv[1]
    if c=='build': build()
    if c=='cam': write_cam()
    if c=='frames': frames(*[int(x) for x in sys.argv[2:]])
