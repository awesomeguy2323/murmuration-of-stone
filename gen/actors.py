from lib import *
import flock as fk
from scipy.interpolate import CubicSpline
WINDV=np.array([0.90,0.42,0.02]); PLAT=3.32
SIM={}
def sim(n):
    if n not in SIM: SIM[n]=np.load(f'{DATA}/sim/{n}.npy',mmap_mode='r')
    return SIM[n]
def simf(n,t,off=0.0):
    a=sim(n); m=len(a)-2; x=np.abs(((t*FPS+off)+m)%(2*m)-m); i=int(x); f=x-i; return a[i]*(1-f)+a[min(i+1,m+1)]*f
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.0]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def head(d): return Rz(np.arctan2(-d[0],d[1]))      # local +y -> d
# ------------------------------------------------------------- paths
_rk=[(-1.0,pol(48,150,9)),(0.6,pol(60,92,5.5)),(1.7,pol(74,46,4.0)),(2.5,pol(90,20,4.3)),(3.1,pol(108,12.2,4.8)),(3.7,pol(130,10.0,5.3)),(4.3,pol(152,11.8,6.5)),(5.0,pol(169,20,9.6)),(6.2,pol(178,48,19)),(8.0,pol(181,102,40)),(10.4,pol(183,190,80))]
RIDE=CubicSpline([k[0] for k in _rk],np.array([k[1] for k in _rk]))
BOATS=[dict(p=(-15.3,-41.4),v=(0.30,6.9),b=0.62,col=(0.40,0.078,0.052),o=0),dict(p=(-52,40),v=(0.7,4.6),b=0.45,col=(0.54,0.35,0.13),o=60),dict(p=(-88,118),v=(1.2,4.2),b=0.5,col=(0.60,0.56,0.47),o=130),dict(p=(84,118),v=(-2.4,3.6),b=0.35,col=(0.40,0.10,0.065),o=200),dict(p=(96,-110),v=(-1.0,3.8),b=0.4,col=(0.54,0.35,0.13),o=30),dict(p=(-70,-104),v=(0.4,4.4),b=0.5,col=(0.60,0.56,0.47),o=90)]
CA=np.arctan2(fk.TC[1]+78,fk.TC[0]); CD=np.array([np.cos(CA),np.sin(CA)]); CNn=np.array([-CD[1],CD[0]])
def pose(a,t):
    k=a[0]
    if k=='caller': p=pol(324.5,4.02,PLAT+0.005); R=head(azel(8))@Ry(0.006*np.sin(t*0.9))@Rx(0.008*np.sin(t*0.7+1)); return R,p,1.0
    if k=='self': return head(azel(0)),np.array([0,0,PLAT]),1.0
    if k=='pil':
        _,s0,lat,sp,ph=a; s=s0+sp*t; p=fk.bxyz(s); tt=fk.bframe(np.array([s]))[0]; d=np.array([tt[0],tt[1],0]); sd=np.array([-d[1],d[0],0]); w=2*np.pi*0.92*t+ph; p=p+sd*lat+[0,0,0.030*np.abs(np.sin(w))-0.01]; return head(d)@Ry(0.028*np.sin(w))@Rx(-0.03+0.015*np.sin(2*w)),p,1.0
    if k=='walk':
        _,s0,lat,sp,ph,dr=a; s=s0+dr*sp*t; p=np.r_[CD*s+CNn*lat,PLAT]; w=2*np.pi*0.92*t+ph; return head(np.r_[CD*dr,0])@Ry(0.028*np.sin(w))@Rx(-0.03),p+[0,0,0.03*abs(np.sin(w))],1.0
    if k=='slab':
        p=RIDE(t);v=RIDE(t,1);ac=RIDE(t,2); d=v/np.linalg.norm(v); hd=np.array([v[0],v[1],0]);hd/=np.linalg.norm(hd); sd=np.array([hd[1],-hd[0],0]); lat=ac@sd; bank=np.clip(np.arctan2(lat,14.0),-0.5,0.5); return head(hd)@Rx(np.arcsin(d[2])*0.75)@Ry(bank+0.03*np.sin(t*2.1)),p+[0,0,0.10*np.sin(t*1.9)],1.0
    if k=='rider': R,p,_=pose(('slab',),t); return R@Rz(0.25)@Rx(0.16),p+R@np.array([0.05,0.25,0.30]),1.0
    if k=='boat':
        b=BOATS[a[1]]; p=np.array([b['p'][0]+b['v'][0]*t,b['p'][1]+b['v'][1]*t,0.03+0.05*np.sin(1.5*t+a[1])]); d=np.array([*b['v'],0]);d/=np.linalg.norm(d); return head(d)@Ry(0.045+0.035*np.sin(1.15*t+a[1]*2))@Rx(0.012+0.022*np.sin(1.6*t+a[1])),p,1.0
    if k=='crew': R,p,_=pose(('boat',a[1]),t); o=np.array(a[2:5]); return R@Rz(a[5]),p+R@o,1.0
def xf(P,V,loc=None):
    R,p,s=P
    if loc is not None: V=V@loc[0].T+loc[1]
    return V*s@R.T+p
# ------------------------------------------------------------- geometry
def tube(P,r,seg=8,caps=True):
    P=np.asarray(P,float); n=len(P); r=np.broadcast_to(r,n); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-12; A=np.zeros_like(P); ref=np.array([0,0,1.0]) if abs(T[0,2])<0.9 else np.array([1.0,0,0]); A[0]=np.cross(T[0],ref); A[0]/=np.linalg.norm(A[0])
    for i in range(1,n): v=A[i-1]-T[i]*(A[i-1]@T[i]); A[i]=v/(np.linalg.norm(v)+1e-12)      # parallel transport, no twists
    B=np.cross(T,A); a=np.arange(seg)/seg*2*np.pi
    V=P[:,None]+r[:,None,None]*(A[:,None]*np.cos(a)[None,:,None]+B[:,None]*np.sin(a)[None,:,None]); V=V.reshape(-1,3); F=grid_faces(seg,n,wrap_u=True)
    return V,F
def ball(c,r,seg=14):
    th=np.linspace(0,np.pi,seg);ph=np.arange(seg)/seg*2*np.pi; T,Pn=np.meshgrid(th,ph,indexing='ij'); r=np.broadcast_to(r,3); V=np.stack([np.sin(T)*np.cos(Pn)*r[0],np.sin(T)*np.sin(Pn)*r[1],np.cos(T)*r[2]],-1).reshape(-1,3)+np.array(c); return V,grid_faces(seg,seg,wrap_u=True)
def hull():
    n,m=80,22; x=np.linspace(-1,1,n); v=np.linspace(0,1,m); Xg,V_=np.meshgrid(x,v,indexing='ij'); L=4.6; a=np.abs(Xg); bow=(Xg>0)
    b=1.02*np.clip(1-a**2.5,0,1)**0.80+0.012; zs=0.60+np.where(bow,1.15,0.85)*a**3.2; zk=-0.30+np.where(bow,0.95,0.6)*a**4.5
    Y=Xg*L+np.where(bow,0.35,-0.15)*a**4*V_; X=b*V_**0.50; Z=zk+(zs-zk)*V_**1.35; out=[]
    for sg in (1,-1):
        P=np.stack([sg*X,Y,Z],-1).reshape(-1,3); out.append((P,grid_faces(m,n,flip=sg<0))); Pi=np.stack([sg*np.maximum(X-0.045,0),Y,Z+0.02],-1).reshape(-1,3); out.append((Pi,grid_faces(m,n,flip=sg>0)))
        out.append(tube(np.stack([sg*X[:,-1],Y[:,-1],Z[:,-1]],1),0.040)); out.append(tube(np.stack([sg*X[2:-2,-6]*1.015,Y[2:-2,-6],Z[2:-2,-6]],1),0.016,6))
    # deck boards, thwarts, ribs
    for y in (-2.9,-1.2,0.9,2.4):
        w=1.02*(1-abs(y/L)**2.5)**0.8*0.93; out.append((lambda q:(q[0]+[0,y,0.36],q[1]))(block((2*w,0.30,0.05),8,int(y*10)+99,bevel=0.008,chips=0)[:2]))
    yy=np.linspace(-3.4,3.2,40); 
    for k in range(5): xx=(k-2)*0.24; out.append(tube(np.stack([0*yy+xx,yy,0*yy+0.02],1),0.05,5))
    for yr in np.linspace(-3.6,3.6,15):
        i=int((yr/L+1)/2*(n-1)); 
        for sg in (1,-1): out.append(tube(np.stack([sg*(X[i,2:]-0.06),0*X[i,2:]+yr,Z[i,2:]+0.02],1),0.022,5))
    # curling stem and stern posts
    for sg,h in ((1,1.9),(-1,1.4)):
        t=np.linspace(0,1,40); ang=t*4.3; rr=0.42*(1-t*0.80); cy=sg*(L+0.50);cz=0.60+(1.15 if sg>0 else 0.85)+h*0.45; base=np.array([0,sg*(L+0.1),(1.15 if sg>0 else .85)-0.1]); cv=np.stack([0*t,cy-sg*rr*np.sin(ang)*-1-sg*0.0,cz-rr*np.cos(ang)+0.2],1); st=np.linspace(0,1,14)[:,None]; stem=base*(1-st)+cv[0]*st; stem[:,1]+=sg*0.10*np.sin(st[:,0]*np.pi); pth=np.concatenate([stem[:-1],cv]); ker=np.ones(9)/9; pth=np.stack([np.convolve(np.pad(pth[:,q],4,'edge'),ker,'valid') for q in range(3)],1); out.append(tube(pth,np.concatenate([np.linspace(0.075,0.065,13),np.linspace(0.065,0.028,40)]),12))
    return merge(out)
MH=8.9; YARD=8.1
def spars():
    o=[tube([[0,0.5,-0.1],[0,0.48,4],[0,0.45,MH+0.5]],[0.085,0.075,0.045],12),tube([[-2.95,0.62,YARD],[0,0.62,YARD+0.03],[2.95,0.62,YARD]],[0.03,0.055,0.03],10),tube([[0.85,-5.6,-0.5],[0.62,-4.2,0.95],[0.35,-3.2,1.28]],[0.03,0.035,0.028],8),(lambda q:(q[0]@Rx(0.9).T+[0.88,-5.75,-0.62],q[1]))(block((0.06,0.9,0.30),6,5,bevel=0.01,chips=0)[:2])]
    return merge(o)
def ropes():
    top=np.array([0,0.45,MH]); o=[]
    for e in ((0.98,-0.4,0.62),(-0.98,-0.4,0.62),(0.97,-1.0,0.64),(-0.97,-1.0,0.64),(0,4.5,1.6),(0,-4.5,1.35)): e=np.array(e); t=np.linspace(0,1,12)[:,None]; P=top*(1-t)+e*t; o.append(tube(P,0.011,5))
    for sg in (1,-1): a=np.array([sg*3.07,0.62,YARD-6.95]);e=np.array([sg*0.80,-3.0,0.75]); t=np.linspace(0,1,16)[:,None]; P=a*(1-t)+e*t; P[:,2]-=0.25*np.sin(t[:,0]*np.pi); o.append(tube(P,0.010,5)); a=np.array([sg*2.9,0.62,YARD]);e=top; P=a*(1-t)+e*t; o.append(tube(P,0.009,5))
    return merge(o)
BSP,BCH=9,5
def bird_topo():
    b=np.array([(-0.40,0.004,0),(-0.36,0.030,0.002),(-0.22,0.050,0.002),(-0.05,0.075,0),(0.10,0.078,0),(0.22,0.055,0.012),(0.29,0.040,0.026),(0.345,0.042,0.034),(0.385,0.032,0.034),(0.41,0.014,0.030),(0.50,0.003,0.020)]); seg=10; a=np.arange(seg)/seg*2*np.pi; V=np.stack([b[:,1:2]*np.cos(a),np.repeat(b[:,:1],seg,1),b[:,2:3]+b[:,1:2]*0.85*np.sin(a)],-1).reshape(-1,3); F=grid_faces(seg,len(b),wrap_u=True); C=np.zeros((len(V),4)); C[9*seg:,2]=1; C[7*seg:8*seg,0]=0.0
    tl=np.array([[0,-0.30,0.0],[-0.10,-0.56,0.0],[-0.03,-0.52,0.0],[0.03,-0.52,0],[0.10,-0.56,0]]);tf=np.array([[0,1,2],[0,2,3],[0,3,4]]);tc=np.zeros((5,4));tc[:,1]=0.8
    parts=[(V,F,C),(tl,tf,tc)]
    s=np.linspace(0,1,BSP);c=np.linspace(0,1,BCH); S_,Cc=np.meshgrid(s,c,indexing='ij'); wc=np.zeros((BSP*BCH,4)); wc[:,0]=sstep(0.74,0.95,S_+0.10*Cc).ravel(); wc[:,1]=1
    for sg in (1,-1): parts.append((np.zeros((BSP*BCH,3)),grid_faces(BCH,BSP,flip=sg>0),wc))
    return merge(parts),len(V)+5
(_BV,_BF,_BC,_BU),_NB=bird_topo()
def bird_verts(phi,gl):
    """phi (n,), gl glide amount -> (n,nv,3) local, +y forward"""
    n=len(phi); out=np.repeat(_BV[None],n,0); s=np.linspace(0,1,BSP); c=np.linspace(0,1,BCH); half=0.70
    a1=(0.10+0.60*np.sin(phi)*(1-gl)+0.06*gl)[:,None];a2=(-0.10+0.75*np.sin(phi-1.0)*(1-gl)-0.12*gl)[:,None]; k=0.42; si=np.minimum(s,k)[None];so=np.maximum(s-k,0)[None]
    fold=(1-0.10*np.maximum(np.cos(phi),0)*(1-gl))[:,None]; x=half*(si*np.cos(a1)+so*np.cos(a1+a2)*fold)+0.045; z=half*(si*np.sin(a1)+so*np.sin(a1+a2))+0.035
    ch=np.interp(s,[0,0.3,0.6,0.85,1],[0.20,0.215,0.175,0.11,0.02]); le=np.interp(s,[0,0.3,0.5,0.8,1],[0.13,0.185,0.175,0.06,-0.07]); tw=0.35*np.cos(phi)[:,None]*s[None]*(1-gl)[:,None]
    for w,sg in enumerate((1,-1)):
        y=le[None,:,None]-ch[None,:,None]*c[None,None,:]+np.zeros((n,1,1)); sc=0.014*(np.arange(BCH)==BCH-1)[None,None,:]*((np.arange(BSP)%2)[None,:,None]); y=y-sc; zz=z[:,:,None]+0.020*np.sin(np.pi*c)[None,None,:]*(1-s)[None,:,None]-tw[:,:,None]*(0.5-c)[None,None,:]*-0.10; xx=np.repeat((sg*x)[:,:,None],BCH,2)
        a=_NB+w*BSP*BCH; out[:,a:a+BSP*BCH]=np.stack([xx,y,zz],-1).reshape(n,-1,3)
    return out
FLOCKS=[
 (26,[(-1,(-40,70,14)),(1,(2,44,12)),(2.2,(22,20,9.5)),(3.2,(34,-6,11)),(4.4,(30,-40,18)),(7,(-10,-110,40)),(11,(-120,-220,90))],(5,4,2.2)),
 (46,[(-1,(90,-300,120)),(3,(50,-330,150)),(5,(-40,-350,165)),(7,(-110,-420,180)),(11,(0,-560,220))],(38,22,18)),
 (120,[(-1,(-150,260,22)),(4,(-110,190,20)),(7.2,(-52,112,19)),(8.2,(-28,90,21)),(9.1,(-5,76,25)),(10,(18,66,29)),(11.5,(60,56,34))],(13,11,6.5)),
 (16,[(-1,(-10,-120,20)),(3,(-38,-60,16)),(5.2,(-34,-16,12)),(6.4,(-20,2,9.0)),(7.4,(-13,18,9.5)),(8.6,(-9,44,14)),(11,(10,120,30))],(4.0,3.5,1.8))]
def ribbon_lead(k,t):
    """lead point of ribbon k at (vector) time t"""
    t=np.asarray(t,float)
    if k[0]=='slab': return RIDE(t)
    if k[0]=='key':
        tau=np.maximum(9.15-t,0);f=fk.f_(tau,0.9); return fk.GC+np.array([k[1],0,84.5])+np.stack([1.2*f*np.sin(0.5*f),-5*f*0.35,4.6*f],-1)
    if k[0]=='river': s=k[1]+15.0*t; s=np.clip(s,0,fk.RLEN); C=fk.RCS(s); return C+np.stack([4*np.sin(s/60.+0.5*t+k[2]),4*np.cos(s/47.+k[2]),3.5*np.sin(s/43.+k[2])],-1)
    if k[0]=='orb': c=np.array(k[1:4]);r,w,ph,zz=k[4:8]; a=w*t+ph; return c+np.stack([r*np.cos(a),r*0.6*np.sin(a),zz*np.sin(a*1.3+ph)+k[8]*t],-1)
    if k[0]=='tow': u=k[1]+0.022*t; z=150+430*u; rr=52+95*np.maximum(u,0)**1.4; a=k[2]-9.0*u-0.22*t; return fk.TC+np.stack([rr*np.cos(a),rr*np.sin(a),z],-1)
RIB=[(('slab',),2.4,1.05,(0.43,0.075,0.050),0.55,0.06),(('key',-3.4),9.5,2.6,(0.43,0.075,0.050),3.4,0.9),(('key',3.4),8.5,2.6,(0.56,0.36,0.13),3.0,0.9)]
for i,s0 in enumerate((95,190,300,395,470,560,650)): RIB.append((('river',float(s0),i*1.7),4.2,1.7,[(0.43,0.075,0.050),(0.56,0.36,0.13),(0.60,0.56,0.47)][i%3],1.6,0.12))
for i in range(4): RIB.append((('tow',0.05+0.22*i,i*1.6),5.5,3.4,[(0.43,0.075,0.050),(0.56,0.36,0.13)][i%2],3.0,0.15))
for c in ((610,-20,235,150,-0.16,0.4,40,2.5),(-300,520,250,130,0.17,2.0,36,1.0),(-300,520,235,90,0.21,4.4,30,1.0),(-420,-330,395,130,-0.15,1.0,35,-1.5)): RIB.append((('orb',*c),8.0,4.2,(0.43,0.075,0.050),4.5,0.2))
NU_R,NW_R=320,7
def ribbon_verts(i,t):
    k,T,W,col,amp,wd=RIB[i]; u=np.linspace(0,1,NU_R); tt=t-u*T; c=ribbon_lead(k,tt)
    c=c+WINDV[None]*(u*T)[:,None]*wd*10.0*(0.4 if k[0]!='key' else 1.0); d=np.gradient(c,axis=0); seg=np.linalg.norm(d,axis=1); L=np.concatenate([[0],np.cumsum((seg[1:]+seg[:-1])/2)]); d/=seg[:,None]+1e-9
    sd=np.cross(d,[0,0,1.0]); sd/=np.linalg.norm(sd,axis=1,keepdims=True)+1e-9; up=np.cross(sd,d); env=sstep(0,0.35,u)*(0.35+0.65*u); Lw=max(6.0,W*9); ph=i*2.3; sl=min(1.0,(9.5/Lw)**0.75); t_=t; t=t*sl
    o1=np.sin(2*np.pi*L/Lw-5.2*t+ph)+0.45*np.sin(2*np.pi*L/(Lw*0.43)-8.3*t+ph*2); o2=np.sin(2*np.pi*L/(Lw*1.37)-4.1*t+ph*1.3)+0.4*np.sin(2*np.pi*L/(Lw*0.57)-7.1*t+ph)
    c=c+up*(amp*env*o1)[:,None]+sd*(amp*0.9*env*o2)[:,None]; c[:,2]-=0.10*amp*u*u*6; c[:,2]=fk.skim(c[:,2],1.2,1.5)
    d=np.gradient(c,axis=0);d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9; tw=0.9*np.sin(2*np.pi*L/(Lw*1.9)-2.6*t+ph)*env+0.5*env*np.sin(2*np.pi*L/(Lw*0.8)-5*t); s2=np.cross(d,[0,0,1.0]);s2/=np.linalg.norm(s2,axis=1,keepdims=True)+1e-9;u2=np.cross(s2,d); a=s2*np.cos(tw)[:,None]+u2*np.sin(tw)[:,None]; nrm=np.cross(d,a)
    w=np.linspace(-0.5,0.5,NW_R); prof=W*np.minimum(1,np.minimum(u*40+0.15,1)); tail=np.clip((u-0.965)/0.035,0,1); V=c[:,None]+a[:,None]*(w[None,:]*prof[:,None])[...,None]+nrm[:,None]*((0.10*W*np.cos(np.pi*w))[None,:]*np.sin(L/Lw*4-3*t)[:,None])[...,None]
    V=V-d[:,None]*((tail[:,None]*(1-2*np.abs(w))[None,:]*-W*0.0))[...,None]; return V.reshape(-1,3)
# ------------------------------------------------------------- flybys: single stones passing close
#  (t_closest, az, el, dist, velocity xyz, size, family, gold)
FLY=[(1.60,63,14,10,(-1.0,-7,0.3),0.62,'rough',0),(2.30,47,24,11,(-1.5,-6.5,0.4),0.60,'brick',0),(2.95,68,19,9,(-2.5,-7.5,0.5),0.42,'cube',1),(4.05,181,30,15,(-5,-5,1),0.95,'rough',0),(5.20,229,23,10,(-6,2,0.5),0.70,'rough',0),(5.65,188,12,9,(-5,3,0.4),0.36,'wedge',1),(6.60,232,25,12,(-5.5,2.0,1.0),0.85,'rough',0),(7.45,276,25,11,(-5.0,3.5,4.0),0.62,'rough',0)]
def build(S,stones,G,rng,env):
    p=np.load(f'{DATA}/sim/parts.npz'); A=dict(defs=[],rig=[]); E=np.eye(3)
    rV,rF,rC,_=merge([(p['rV'],p['rF'],p['rC']),(p['s1V'],p['s1F'],p['s1C']),(p['s2V'],p['s2F'],p['s2C'])]); mr=S.mesh('fig_robe',rV,rF,rC); rS=rV.copy(); lo=rS[:,2]<0.95; kk=np.clip((0.95-rS[:,2])/0.92,0,1); rS[:,2]=np.where(lo,0.95-kk*0.44,rS[:,2]); rS[:,1]+=0.16*kk; rS[:,0]*=1+0.06*kk; mrs=S.mesh('fig_robe_sit',rS,rF,rC); mh=S.mesh('fig_hood',p['hV'],p['hF'],p['hC'])
    H=(0.392,0.375,1.205); hp=[ball(H,(0.030,0.044,0.040))]+[tube(np.array([[H[0]-0.012,H[1]+0.02,H[2]+0.026-0.018*k],[H[0]+0.020,H[1]+0.045,H[2]+0.026-0.018*k],[H[0]+0.045,H[1]+0.028,H[2]+0.024-0.018*k],[H[0]+0.047,H[1]+0.002,H[2]+0.022-0.018*k]]),[0.0105,0.0105,0.010,0.008],8) for k in range(4)]+[ball((0,0.055,1.61),(0.075,0.075,0.11))]; hv=merge(hp); mhd=S.mesh('fig_hand',hv[0],hv[1])
    SX,SY=0.425,0.40; stf=merge([tube([[SX,SY,0.0],[SX+0.004,SY,0.9],[SX-0.004,SY+0.004,1.8],[SX,SY,2.72]],[0.017,0.0165,0.0155,0.0135],10)]); mst=S.mesh('staff',stf[0],stf[1])
    t_=np.linspace(0,2*np.pi*0.93,40); fin=merge([tube(np.stack([SX+0.095*np.sin(t_),SY+0*t_,2.83-0.095*np.cos(t_)],1),0.0095,8),ball((SX,SY,2.725),0.026),ball((SX+0.095*np.sin(t_[-1]),SY,2.83-0.095*np.cos(t_[-1])),0.016),tube([[SX,SY,2.60],[SX,SY,2.70]],0.020,10)]); mfn=S.mesh('finial',fin[0],fin[1])
    pole=merge([tube([[0,0,-1.1],[0,0,1.2],[0,0,3.9]],[0.022,0.021,0.016],8)]); mpl=S.mesh('pole',pole[0],pole[1]); pf=merge([ball((0,0,3.98),0.06),tube(np.stack([0.13*np.sin(t_),0*t_,4.14-0.13*np.cos(t_)],1),0.014,6)]); mpf=S.mesh('polefin',pf[0],pf[1])
    def rig(mesh,mat,ps,params=(0,0,0,0),flags=0,loc=None,sc=(1,1,1),seed=0.5): S.dyn('actors',mesh,mat,sc,seed,params,flags); A['rig'].append((ps,loc))
    nu,nv=int(p['nu']),int(p['nv'])
    def deform(spec,V,F,C,UV,mat,params,flags=0): m=S.mesh(f'def{len(A["defs"])}',V,F,C,UV,deform=True); A['defs'].append(spec); S.static(m,mat,np.eye(4)[:3],rng.random(),params,flags=flags)
    def figure(ps,simn,off,stride,robe,clk,staff=True,flags=0,hand=True,sit=False):
        rig(mrs if sit else mr,MAT['CLOTH'],ps,(*robe,0.10),flags,seed=rng.random()); rig(mh,MAT['CLOTH'],ps,(*clk,0.12),flags,seed=0.37)
        if hand and not flags: rig(mhd,MAT['MATTE'],ps,(0.30,0.17,0.105,0.55))
        if staff: rig(mst,MAT['WOOD'],ps,(0.8,0.75,0.7,0),flags); rig(mfn,MAT['BRONZE'] if flags else MAT['GOLD'],ps,(0,0,0,0),flags)
        iu=np.arange(0,nu,stride) if stride==1 else np.unique(np.r_[np.arange(0,nu,stride),nu-1]); iv=np.arange(nv) if stride==1 else np.unique(np.r_[np.arange(0,nv,stride),nv-1]); idx=(iv[:,None]*nu+iu[None]).ravel(); V=sim(simn)[0][idx]; U,Vv=np.meshgrid(iu/(nu-1),iv/(nv-1)); C=np.zeros((len(idx),4)); C[:,2]=((Vv>0.962)&(Vv<0.980)).ravel()*0.8+((np.abs(U-0.5)>0.493)).ravel()*0.8
        deform(('cloth',simn,off,idx,ps,None),V,grid_faces(len(iu),len(iv)),C,np.stack([U.ravel(),Vv.ravel()],1),MAT['CLOTH'],(*clk,0.10),flags)
    pn=sim('pennant'); NUp,NVp=110,22
    def pennant(ps,loc,off,col,sc=1.0,stride=1):
        iu=np.unique(np.r_[np.arange(0,NUp,stride),NUp-1]);iv=np.unique(np.r_[np.arange(0,NVp,stride),NVp-1]); idx=(iv[:,None]*NUp+iu[None]).ravel(); U,Vv=np.meshgrid(iu/(NUp-1),iv/(NVp-1)); C=np.zeros((len(idx),4)); C[:,2]=((np.abs(Vv-0.5)>0.40)).ravel()*1.0
        F_=grid_faces(len(iu),len(iv)); cu=U.ravel()[F_].mean(1);cv=Vv.ravel()[F_].mean(1); F_=F_[(1-cu)>0.17*(1-2*np.abs(cv-0.5))]
        deform(('cloth','pennant',off,idx,ps,(loc,sc)),pn[0][idx],F_,C,np.stack([U.ravel(),Vv.ravel()*0.2],1),MAT['SILK'],(*col,0))
    RED=(0.125,0.044,0.034);SAF=(0.265,0.175,0.082);IND=(0.050,0.062,0.092);CRM=(0.400,0.365,0.300);EARTH=(0.125,0.095,0.070);SLV=(0.215,0.212,0.205)
    figure(('caller',),'caller',0,1,(0.085,0.066,0.052),RED); pennant(('caller',),('yaw',-0.16,np.array([SX+0.018,SY,2.60])),0,(0.54,0.36,0.14),0.25); pennant(('caller',),('yaw',0.10,np.array([SX+0.018,SY,2.64])),140,(0.36,0.070,0.048),0.32)
    figure(('self',),'caller',40,2,CRM,RED,staff=False,flags=2)
    cols=[(CRM,SAF),(EARTH,RED),(CRM,IND),(SLV,SAF),(EARTH,CRM),(CRM,RED)]
    s=9.0; i=0
    while s<56:
        ps=('pil',s,(-1 if i%2 else 1)*rng.uniform(0.35,1.0),1.15,rng.random()*6.28); c=cols[(i*5+i//3)%6]; st=(i%3!=1); figure(ps,'caller',float(rng.integers(0,280)),3,c[0],c[1],staff=not st)
        if st:
            rig(mpl,MAT['WOOD'],ps,(0.8,0.75,0.7,0),loc=(E,np.array([0.40,0.40,1.2]))); rig(mpf,MAT['GOLD'],ps,(0,0,0,0),loc=(E,np.array([0.40,0.40,1.2]))); pennant(ps,('world',-0.35,np.array([0.40,0.40,5.0])),float(rng.integers(0,280)),[(0.43,0.080,0.055),(0.56,0.36,0.13),(0.58,0.54,0.46)][(i//2)%3],1.35,2)
        s+=rng.uniform(1.5,3.6); i+=1
    for k,(s0,lat,dr) in enumerate(((14.0,0.85,1),(16.6,-0.75,1),(22.5,0.5,1),(29,-0.8,1),(34,0.6,1),(47,-0.4,1),(55,0.7,1),(72,0,1))):
        ps=('walk',s0+1.0,lat,0.85,rng.random()*6.28,dr); c=cols[(k*5+1)%6]; figure(ps,'caller',float(rng.integers(0,280)),2 if k<3 else 4,c[0],c[1],staff=k%2==1)
        if k%2==0: rig(mpl,MAT['WOOD'],ps,(0.8,0.75,0.7,0),loc=(E,np.array([0.40,0.40,1.2]))); rig(mpf,MAT['GOLD'],ps,loc=(E,np.array([0.40,0.40,1.2]))); pennant(ps,('world',-0.35,np.array([0.40,0.40,5.0])),float(rng.integers(0,280)),[(0.43,0.080,0.055),(0.56,0.36,0.13)][(k//2)%2],0.95,1)
    # rider on the slab
    V,F,C=block((2.0,4.2,0.50),80,4242,bevel=0.035,chips=12,rough=0.012); sl=S.mesh('riderslab',V,F,C); rig(sl,MAT['STONE'],('slab',),(0.75,0.35,0,0),seed=0.63)
    V,F,C=block((2.12,0.34,0.16),40,4243,bevel=0.02,chips=3); gb=S.mesh('slabband',V,F,C)
    for y in (-1.75,1.75): rig(gb,MAT['GOLD'],('slab',),loc=(E,np.array([0,y,0.20])),seed=0.2)
    figure(('rider',),'rider',0,1,CRM,IND)
    # boats
    hv=hull(); mhull=S.mesh('hull',hv[0],hv[1]); sp=spars(); msp=S.mesh('spars',sp[0],sp[1]); rp=ropes(); mrp=S.mesh('ropes',rp[0],rp[1]); sa=sim('sail')[0]; SNU,SNV=100,124
    for b,B in enumerate(BOATS):
        P_=('boat',b); rig(mhull,MAT['WOOD'],P_,(1.0,0.92,0.85,0.9),seed=0.1+0.13*b); rig(msp,MAT['WOOD'],P_,(1.25,1.15,1.0,0),seed=0.3); rig(mrp,MAT['MATTE'],P_,(0.30,0.24,0.16,0.9)); rig(S.names['lantern'],MAT['BRONZE'],P_,loc=(E*1.4,np.array([0,4.3,2.15]))); rig(S.names['flame'],MAT['LAMP'],P_,(1.0,0.46,0.13,30.0),loc=(E*1.4,np.array([0,4.3,2.15])))
        st=1 if b==0 else 2; iu=np.unique(np.r_[np.arange(0,SNU,st),SNU-1]);iv=np.unique(np.r_[np.arange(0,SNV,st),SNV-1]); idx=(iv[:,None]*SNU+iu[None]).ravel(); U,Vv=np.meshgrid(iu/(SNU-1)*2-1,iv/(SNV-1)); X_=U*(2.75+.55*Vv);Z_=-7.3*Vv+3.4; r=np.hypot(X_,Z_); em=sstep(0.09,0.03,np.abs(r-1.55)-0.17)+sstep(0.06,0.02,np.abs(r-1.02)-0.05); an=np.arctan2(Z_,X_); em=em+sstep(0.05,0.0,np.abs(np.sin(an*6))*r/6-0.04)*(r>1.80)*(r<2.35); em=em+(Vv>0.955)+(Vv<0.03); C=np.zeros((len(idx),4));C[:,2]=np.clip(em,0,1).ravel()
        deform(('cloth','sail',B['o'],idx,P_,(('brace',B['b'],np.array([0,0.66,YARD-0.04])),1.0)),sa[idx],grid_faces(len(iu),len(iv)),C,np.stack([(U.ravel()+1)*0.5,Vv.ravel()*1.3],1),MAT['SILK'],(*B['col'],1.0))
        figure(('crew',b,0.15,-3.55,0.10,0.15),'helm',30.0*b,1 if b==0 else 4,EARTH,SAF if b%2==0 else RED,staff=False)
        for (x,y,z,yw,ci) in ((-0.32,-1.5,-0.42,0.4,2),(0.30,1.7,-0.42,-0.5,0)): figure(('crew',b,x,y,z,yw),'helm',100.0+30*b,2 if b==0 else 4,cols[ci][0],cols[ci][1],staff=False,sit=True)
    # streamers and their gilded lead stones
    V0=np.zeros((NU_R*NW_R,3)); U,W=np.meshgrid(np.linspace(0,1,NU_R),np.linspace(0,1,NW_R),indexing='ij')
    for i,R in enumerate(RIB):
        C=np.zeros((NU_R*NW_R,4)); deform(('rib',i),ribbon_verts(i,1.0),grid_faces(NW_R,NU_R),C,np.stack([W.ravel()*0.3,U.ravel()*R[1]*2],1),MAT['SILK'],(*R[3],2.0))
    lead=[i for i,R in enumerate(RIB) if R[0][0] in('river','orb','tow')]; A['lead']=lead; n=len(lead); ids=stones['brick']['mid']; S.dyn('leads',np.array([ids[k%len(ids)] for k in range(n)]),MAT['GOLD'],np.array([[2.2,2.4,2.4] if RIB[i][0][0]=='river' else [4.5,4.5,4.5] for i in lead]),rng.random(n)); A['lax']=rand_unit(rng,n)
    # birds
    A['fl']=[]
    for k,(n,keys,spd) in enumerate(FLOCKS):
        F=np.concatenate([_BF+j*len(_BV) for j in range(n)]); fl=dict(k=k,n=n,o=rng.normal(size=(n,3))*np.array(spd),ph=rng.random((n,6))*6.28,fr=rng.uniform(2.3,3.1,n),sz=rng.uniform(1.0,1.35,n)*(1.5 if k in(1,2) else 1.0),lag=rng.normal(0,0.35,n)); A['fl'].append(fl); deform(('birds',k),np.zeros((n*len(_BV),3))+np.random.default_rng(1).normal(size=(n*len(_BV),3)),F,np.tile(_BC,(n,1)),None,MAT['BIRD'],(0,0,0,0))
    # close flybys with unique high-res geometry
    A['fly']=dict(ax=rand_unit(rng,len(FLY)),q=rand_q(rng,len(FLY)),w=rng.uniform(0.35,0.8,len(FLY)))
    for k,f in enumerate(FLY):
        dm,_,kw=FAM[f[6]]; V,F,C=block(dm,110,9000+k*7,bevel=0.026,chips=10,**kw); m=S.mesh(f'fly{k}',V,F,C); S.dyn('fly',m,MAT['GOLD'] if f[7] else MAT['STONE'],(f[5],)*3,rng.random(),(0.8,0.25,0,0))
    G['actors']=A
def eval_dyn(A,t,put):
    a=A['G']['actors']; P=[];R=[]
    cache={}
    for ps,loc in a['rig']:
        if ps not in cache: cache[ps]=pose(ps,t)
        r,p,s=cache[ps]
        if loc is not None: p=p+r@loc[1]
        P.append(p);R.append(r)
    put('actors',np.array(P),q_from_R(np.array(R)))
    L=np.array([ribbon_lead(RIB[i][0],t) for i in a['lead']]); put('leads',L,qaxis(a['lax'],np.full(len(L),0.5*t)))
    f=a['fly']; P=np.zeros((len(FLY),3))
    for k,(tc,az,el,d,v,sz,fam,g) in enumerate(FLY): P[k]=np.array([0,0,5.0])+azel(az,el)*d+np.array(v)*(t-tc)+0.5*np.array([0,0,0.35])*(t-tc)**2
    P[:,2]=fk.skim(P[:,2],1.5,1.0); put('fly',P,qmul(qaxis(f['ax'],f['w']*t),f['q']))
def birds(fl,t):
    n,keys,spd=FLOCKS[fl['k']]; cs=CubicSpline([k[0] for k in keys],np.array([k[1] for k in keys],float)); 
    def pos(tt): c=cs(tt+fl['lag']); return c+fl['o']+np.stack([1.1*np.sin(0.8*tt+fl['ph'][:,0]),1.1*np.sin(0.7*tt+fl['ph'][:,1]),0.7*np.sin(1.1*tt+fl['ph'][:,2])],1)*(1 if fl['k'] not in (1,2) else 3)
    p=pos(t);v=(pos(t+0.05)-pos(t-0.05))/0.1; ac=(pos(t+0.1)-2*p+pos(t-0.1))/0.01; d=v/np.linalg.norm(v,axis=1,keepdims=True); sd=np.cross(d,[0,0,1.0]);sd/=np.linalg.norm(sd,axis=1,keepdims=True); bank=np.arctan2((ac*sd).sum(1),9.8)*0.9+0.12*np.sin(1.3*t+fl['ph'][:,3]); up=np.cross(sd,d); s2=sd*np.cos(bank)[:,None]-up*np.sin(bank)[:,None];u2=sd*np.sin(bank)[:,None]+up*np.cos(bank)[:,None]
    gl=sstep(0.35,0.75,np.sin(0.9*t+fl['ph'][:,4])); phi=2*np.pi*fl['fr']*t+fl['ph'][:,5]; V=bird_verts(phi,gl)*fl['sz'][:,None,None]; W=V[...,0:1]*s2[:,None]+V[...,1:2]*d[:,None]+V[...,2:3]*u2[:,None]+p[:,None]; W[...,2]+=(-0.05*np.sin(phi)*(1-gl))[:,None]; return W.reshape(-1,3)
def eval_def(A,t):
    a=A['G']['actors']; out=[]; cache={}; poses={}
    for d in a['defs']:
        if d[0]=='cloth':
            _,n,off,idx,ps,loc=d; k=(n,off)
            if k not in cache: cache[k]=simf(n,t,off)
            V=np.asarray(cache[k])[idx].astype(float); P=poses.setdefault(ps,pose(ps,t))
            if loc is not None:
                (mode,ang,o),sc=loc; V=V*sc
                if mode=='yaw': V=V@Rz(ang).T+o
                elif mode=='brace': V=V@Rz(ang).T+o
                elif mode=='world': # blow with the world wind regardless of heading
                    V=V@(Rz(np.arctan2(WINDV[1],WINDV[0])+ang*0.4)).T; out.append(V+P[1]+P[0]@o); continue
            if ps[0]=='crew':
                o=np.array(ps[2:5]);Rr=Rz(ps[5]); Vb=V@Rr.T+o; y=np.clip(np.abs(Vb[:,1])/4.6,0,0.995); hb=1.02*np.clip(1-y**2.5,0,1)**0.8; zs=0.60+1.0*y**3.2; zk=-0.30+0.8*y**4.5; vv=np.clip((Vb[:,2]-zk)/(zs-zk),0.02,1); lim=np.maximum(hb*vv**(0.5/1.35)-0.12,0.03); ins=Vb[:,2]<zs+0.05; Vb[:,0]=np.where(ins,np.clip(Vb[:,0],-lim,lim),Vb[:,0]); Vb[:,2]=np.maximum(Vb[:,2],zk+0.20); Vb[:,2]=np.where(Vb[:,2]<0.14,0.14+0.02*np.sin(Vb[:,0]*40),Vb[:,2]); R_,p_,_=pose(('boat',ps[1]),t); out.append(Vb@R_.T+p_); continue
            out.append(V@P[0].T+P[1])
        elif d[0]=='rib': out.append(ribbon_verts(d[1],t))
        elif d[0]=='birds': out.append(birds(a['fl'][d[1]],t))
    return np.concatenate(out)
