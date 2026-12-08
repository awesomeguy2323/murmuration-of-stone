from lib import *
import flock as fk, actors as ac, pickle, sys, time, struct
from scipy import fft as sf
GR=9.81
def sub(I,idx):
    n=len(next(v for v in I.values() if isinstance(v,np.ndarray))); return {k:(v[idx] if isinstance(v,np.ndarray) and v.ndim>0 and len(v)==n else v) for k,v in I.items()}
class FX:
    def __init__(s):
        A=pickle.load(open(f'{DATA}/anim.pkl','rb')); s.A=A; G=A['G']; rng=np.random.default_rng(123); s.rng=rng
        # --- stones leaving the lake
        L=G['launch']; n=L['n']; ts=np.linspace(-6,10.2,325); Z=np.stack([fk.launch_path(L,t)[0][:,2] for t in ts]); up=(Z[:-1]<0)&(Z[1:]>=0); te=np.full(n,99.0); 
        for i in range(n):
            k=np.nonzero(up[:,i])[0]
            if len(k): te[i]=ts[k[0]]
        s.lt=te; s.lp=np.array([fk.launch_path(sub(L,slice(i,i+1)),te[i])[0][0] if te[i]<90 else [0,0,-99] for i in range(n)]); s.lsz=L['sz']
        # --- skips of the bridge stones
        B=G['bridge']; lam,hh=fk.bridge_hop(B,B['rnd']); ev=[]
        for k in range(1,6):
            f=k*lam/25.0; tau=(f+np.sqrt(f*f+3*f))/2; t=B['a']-tau; m=(k*lam<125)&(t>-2.5)&(t<10.2)&(B['a']>0); ev.append((np.nonzero(m)[0],t[m]))
        ii=np.concatenate([e[0] for e in ev]);tt=np.concatenate([e[1] for e in ev]); o=np.argsort(tt); ii,tt=ii[o],tt[o]
        pos=fk.bridge_path(sub(B,ii),tt,B['rnd'][ii])[0] if False else np.array([fk.bridge_path({k:(B[k][j:j+1]) for k in('a','T','s','ax','q')},x,B['rnd'][j:j+1])[0][0] for j,x in zip(ii,tt)])
        s.st,s.sp,s.ssz=tt,pos,B['size'][ii]; keep=s.sp[:,2]>-3; s.st,s.sp,s.ssz=s.st[keep],s.sp[keep],s.ssz[keep]
        W=G['wall']; s.wt=W['a'];s.wp=W['T'];s.wz=W['size']; s.vx=W['vx']
        print('launch',(te<10).sum(),'skips',len(s.st),'wall',(s.wt<10).sum())
        # ---- build ballistic particle table: t0,life,p0,v0,size,type
        T=[];P=[];V=[];R=[];Y=[];LF=[]
        def add(t,p,v,r,ty,life=3.0): T.append(t);P.append(p);V.append(v);R.append(r);Y.append(np.full(len(t),ty));LF.append(np.full(len(t),life))
        # crown splashes
        for t0,p,sz,cnt in list(zip(s.st,s.sp,s.ssz,np.full(len(s.st),22)))+list(zip(s.lt,s.lp,s.lsz,np.full(n,150))):
            if t0>10.3 or t0<-3: continue
            c=int(cnt); a=rng.random(c)*6.283; rr=0.25+0.45*sz*rng.random(c); sp=rng.uniform(0.8,2.6,c)*(0.55+0.28*sz); vz=rng.uniform(1.2,5.2,c)*(0.50+0.22*sz); add(t0+rng.uniform(-0.05,0.18,c),np.stack([p[0]+rr*np.cos(a),p[1]+rr*np.sin(a),0*a+0.05],1),np.stack([sp*np.cos(a),sp*np.sin(a),vz],1),0.0045+0.0125*rng.random(c)**2.5,0)
        # water streaming off freshly risen stones
        for i in range(n):
            if te[i]>10: continue
            c=int(230*min(1.6,s.lsz[i]/1.6)); tb=te[i]+0.15+3.2*rng.random(c)**1.8; k=tb<10.3; tb=tb[k]; c=len(tb)
            if c==0: continue
            Li={kk:(np.repeat(L[kk][i:i+1],c,0)) for kk in('r','a','t0','sz','rnd','ax','q')}; p1=fk.launch_path(Li,tb)[0];p2=fk.launch_path(Li,tb+0.02)[0]; v=(p2-p1)/0.02; o=rng.normal(size=(c,3));o/=np.linalg.norm(o,axis=1,keepdims=True); o[:,2]=-np.abs(o[:,2]); add(tb,p1+o*(s.lsz[i]*0.52)[...,None] if np.ndim(s.lsz[i]) else p1+o*s.lsz[i]*0.52,v*0.8+rng.normal(0,0.25,(c,3)),0.004+0.010*rng.random(c)**2.5,0,4.0)
        # rubble shaken from the shedding wall
        for i in np.nonzero((s.wt>-3)&(s.wt<10.2))[0]:
            c=rng.integers(6,18); tb=s.wt[i]+rng.uniform(0,0.9,c); p=s.wp[i]+rng.normal(size=(c,3))*np.array([1.3,1.3,0.8])-s.vx*rng.uniform(1.8,3.6,(c,1)); p[:,2]-=1.2; add(tb,p,-s.vx[None]*rng.uniform(0.4,2.4,(c,1))+rng.normal(0,0.5,(c,3)),0.05+0.26*rng.random(c)**3,1,6.0)
        s.T=np.concatenate(T);s.P=np.concatenate(P);s.V=np.concatenate(V);s.R=np.concatenate(R);s.Y=np.concatenate(Y);s.LF=np.concatenate(LF); print('particles',len(s.T))
        m=520; s.fp=rng.uniform([-13,-13,0],[13,13,6.5],(m,3)); s.fph=rng.random((m,4))*6.28; s.fr=rng.uniform(0.010,0.020,m)
    def particles(s,t):
        a=t-s.T; m=(a>=0)&(a<s.LF); a=a[m][:,None]; p=s.P[m]+s.V[m]*a; p[:,2]-=0.5*GR*a[:,0]**2; v=s.V[m].copy(); v[:,2]-=GR*a[:,0]; k=p[:,2]>np.where(s.Y[m]==1,0.0,0.0); out=np.concatenate([p,v,s.R[m][:,None],s.Y[m][:,None]],1)[k]
        ph=s.fph; w=ac.WINDV*1.15; q=s.fp+w*t+np.stack([0.35*np.sin(0.9*t+ph[:,0]),0.35*np.sin(0.8*t+ph[:,1]),0.30*np.sin(0.6*t+ph[:,2])],1); q[:,:2]=(q[:,:2]+13)%26-13; q[:,2]=q[:,2]%6.5+2.2; r=np.hypot(q[:,0],q[:,1]); k=(r>2.2)
        fv=np.tile(w,(len(q),1)); out=np.concatenate([out,np.concatenate([q,fv,s.fr[:,None],np.full((len(q),1),2)],1)[k]])
        return out.astype(np.float32)
    def puffs(s,t):
        o=[]; G=s.A['G']
        for k,(b,wd,zt) in enumerate(G['falls']):
            for j in range(7):
                c=(0.16*t+j/7+0.37*k)%1; e=np.sin(np.pi*c); o.append((b[0]-b[0]/np.hypot(b[0],b[1])*(1+5*c)+ac.WINDV[0]*4*c+1.2*np.sin(j*2.1),b[1]-b[1]/np.hypot(b[0],b[1])*(1+5*c)+ac.WINDV[1]*4*c+0.6*wd*np.sin(j*3.7),0.8+4.5*c+(j%3)*0.9,1.5+2.6*c,0.048*e,0.95,0.96,0.98))
        def pick(T,P,Z,life,mx):
            a=t-T; i=np.nonzero((a>0)&(a<life))[0]; st=max(1,int(np.ceil(len(i)/mx))); return i[::st],a[i[::st]],st
        i,a,st=pick(s.lt,s.lp,s.lsz,2.6,60)
        for j,x in zip(i,a): p=s.lp[j]; o.append((p[0]+0.5*x,p[1]+0.3*x,0.35+0.55*x,0.55+0.40*s.lsz[j]+0.75*x,0.26*np.exp(-1.9*x)*min(1,x*12)*st**0.5,0.96,0.97,0.98))
        i,a,st=pick(s.st,s.sp,s.ssz,1.3,70)
        for j,x in zip(i,a): p=s.sp[j]; o.append((p[0]+0.6*x,p[1]+0.3*x,0.25+0.6*x,0.40+0.9*x,0.17*np.exp(-2.6*x)*min(1,x*15)*st**0.5,0.96,0.97,0.98))
        i,a,st=pick(s.wt,s.wp,s.wz,3.6,80)
        for j,x in zip(i,a): p=s.wp[j]-s.vx*(2.6+1.4*x); o.append((p[0]+0.8*x,p[1]+0.5*x,p[2]-1.6*x-0.5,1.7+1.5*x,0.026*np.exp(-0.95*x)*min(1,x*5)*st**0.5,0.80,0.70,0.56))
        return np.array(o[:256],np.float32)
def ripples(fx,n0=0,n1=301):
    N=1024;S=256.0;cx,cy=25.0,35.0; h=S/N; k=2*np.pi*np.fft.fftfreq(N,h); kr=2*np.pi*np.fft.rfftfreq(N,h); KX,KY=np.meshgrid(kr,k); K=np.hypot(KX,KY); w=np.sqrt(GR*K*(1+K*K*7.5e-6)); dt=1/60; c,sn=np.cos(w*dt),np.sin(w*dt); wi=np.where(w>0,1/np.maximum(w,1e-9),dt); damp=np.exp(-(0.10+0.010*K**2)*dt); cut=1/(1+(K/(0.80*np.pi/h))**10)
    H=np.zeros_like(K,dtype=np.complex64);V=H.copy(); ax=(np.arange(N)+0.5)*h-S/2; X=ax+cx;Y=ax+cy; rng=np.random.default_rng(5)
    open(f'{DATA}/rip/meta.bin','wb').write(struct.pack('<4f',cx,cy,S,1.0))
    ev=sorted([(t,p[0],p[1],0.035+0.020*z,0.38+0.10*z) for t,p,z in zip(fx.st,fx.sp,fx.ssz)]+[(t,p[0],p[1],0.10+0.085*z,0.60+0.28*z) for t,p,z in zip(fx.lt,fx.lp,fx.lsz) if t<11]); ei=0; pre=6.0; t=-pre; t0=time.time()
    while ei<len(ev) and ev[ei][0]<t: ei+=1
    edge=np.minimum(sstep(0,10,(ax+S/2)),sstep(0,10,(S/2-ax))); mask=(edge[:,None]*edge[None,:]).astype(np.float32)
    def stamp(F,x,y,a,sg,ang=None,el=1.0):
        R=int(4*sg*el/h)+2; i0=int((y-cy+S/2)/h);j0=int((x-cx+S/2)/h)
        if i0<R+1 or j0<R+1 or i0>N-R-2 or j0>N-R-2: return
        yy=Y[i0-R:i0+R+1][:,None]-y;xx=X[j0-R:j0+R+1][None]-x
        if ang is not None: u=xx*np.cos(ang)+yy*np.sin(ang);v=-xx*np.sin(ang)+yy*np.cos(ang); d=(u/el)**2+v**2
        else: d=xx**2+yy**2
        F[i0-R:i0+R+1,j0-R:j0+R+1]+=a*np.exp(-d/(2*sg*sg))
    steps=int((pre+n1/30)*60)+2
    for st_ in range(steps):
        if st_%2==0:
            fr=int(round(t*30))
            if abs(t*30-fr)<1e-3 and n0<=fr<n1: (sf.irfft2(H*cut,s=(N,N),workers=-1)).astype(np.float16).tofile(f'{DATA}/rip/f{fr:04d}.bin')
        F=np.zeros((N,N),np.float32);Fh=np.zeros((N,N),np.float32)
        for b in range(len(ac.BOATS)):
            R,p,_=ac.pose(('boat',b),t); d=R@np.array([0,1.0,0]); an=np.arctan2(d[1],d[0]); ramp=sstep(-pre,-pre+2,t)
            for off,am in ((3.4,-3.4),(0.0,-1.0),(-3.4,2.6)): q=p+d*off; stamp(F,q[0],q[1],am*dt*ramp,0.50,an,1.7)
        while ei<len(ev) and ev[ei][0]<t+dt: _,x,y,am,sg=ev[ei]; stamp(Fh,x,y,-am,sg); ei+=1
        for _ in range(26): # drips under the rising flock
            r=34*np.sqrt(rng.random());a=rng.random()*6.283; stamp(Fh,fk.LC[0]+r*np.cos(a),fk.LC[1]+r*np.sin(a),0.010+0.016*rng.random(),0.30)
        H=H+sf.rfft2(Fh,workers=-1);V=V+sf.rfft2(F,workers=-1); H2=(H*c+V*wi*sn)*damp; V=(-H*w*sn+V*c)*damp; H=H2; t+=dt
        if st_%6==0: hh=sf.irfft2(H,s=(N,N),workers=-1)*mask;vv=sf.irfft2(V,s=(N,N),workers=-1)*mask; H=sf.rfft2(hh,workers=-1).astype(np.complex64);V=sf.rfft2(vv,workers=-1).astype(np.complex64)
    hh=sf.irfft2(H,s=(N,N),workers=-1); print('ripples',round(time.time()-t0,1),'s rms',hh.std(),'max',np.abs(hh).max())
if __name__=='__main__':
    os.makedirs(f'{DATA}/rip',exist_ok=True); 
    for d in ('part','puff'): os.makedirs(f'{DATA}/{d}',exist_ok=True)
    fx=FX(); mode=sys.argv[1]
    if mode in('all','rip'): ripples(fx)
    if mode in('all','pp'):
        r=range(0,301) if len(sys.argv)<3 else [int(x) for x in sys.argv[2:]]
        for f in r:
            p=fx.particles(f/FPS); open(f'{DATA}/part/f{f:04d}.bin','wb').write(struct.pack('<I',len(p))+p.tobytes()); q=fx.puffs(f/FPS); open(f'{DATA}/puff/f{f:04d}.bin','wb').write(struct.pack('<I',len(q))+q.tobytes())
        print('last: parts',len(p),'puffs',len(q))
