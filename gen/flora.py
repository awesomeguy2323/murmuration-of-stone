from lib import *
def leaf_cloud(pts,nrm,size,rng,up=0.5,elong=2.4):
    """one bent-free diamond (2 tris) per point, oriented around nrm/up"""
    n=len(pts); d=nrm*(1-up)+np.array([0,0,1.0])*up+0.45*rng.normal(size=(n,3)); d/=np.linalg.norm(d,axis=1,keepdims=True)
    s=np.cross(d,rng.normal(size=(n,3))); s/=np.linalg.norm(s,axis=1,keepdims=True); sz=size*(0.6+0.8*rng.random((n,1)))
    a=pts;b=pts+d*sz*elong*0.45+s*sz*0.5;c=pts+d*sz*elong;e=pts+d*sz*elong*0.45-s*sz*0.5
    V=np.stack([a,b,c,e],1).reshape(-1,3); k=np.arange(n)*4; F=np.concatenate([np.stack([k,k+1,k+2],1),np.stack([k,k+2,k+3],1)]); return V,F
def cypress(seed,h=12.0,n=9000,leaf=0.012):
    rng=np.random.default_rng(seed); prof=lambda u:np.interp(u,[0,0.03,0.10,0.3,0.55,0.75,0.9,1],[0.10,0.42,0.80,1.0,0.90,0.62,0.30,0.03]); R=h*rng.uniform(0.085,0.115); lean=rng.normal(0,0.035,2); bend=rng.normal(0,0.03,2)
    ax=lambda u:np.stack([h*(lean[0]*u+bend[0]*np.sin(u*3.1)),h*(lean[1]*u+bend[1]*np.sin(u*3.1)),0*u],1)
    # upright branch plumes, each a little flame of foliage
    m=170; bu=rng.random(m)**0.9*0.93; ba=rng.random(m)*6.283; bl=h*(0.055+0.085*rng.random(m))*(1-0.45*bu); bo=R*prof(bu)*rng.uniform(0.45,1.02,m)*(1+0.22*(rng.random(m)<0.12))
    w=bl*prof(bu)**0.5; k=rng.choice(m,n,p=w/w.sum()); t=rng.random(n)**0.8; a=rng.random(n)*6.283; pr=0.21*bl[k]*np.sin(np.pi*np.clip(t*0.9+0.08,0,1))**0.8; dep=rng.random(n)**1.6; r=pr*(1-0.6*dep)
    cx=np.cos(ba[k]);sy=np.sin(ba[k]); out=bo[k]*(0.72+0.28*t); P=np.stack([out*cx+r*np.cos(a),out*sy+r*np.sin(a),0.25+bu[k]*h*0.93+t*bl[k]],1)+ax(bu[k]); N=np.stack([0.6*cx+np.cos(a),0.6*sy+np.sin(a),0*a+0.15],1); N/=np.linalg.norm(N,axis=1,keepdims=True)
    V,F=leaf_cloud(P,N,h*leaf,rng,0.66,3.0); C=np.zeros((len(V),4)); tone=rng.random(m); C[:,0]=np.repeat(np.clip(tone[k]*0.75+0.25*rng.random(n),0,1),4); ao=np.clip((np.hypot(P[:,0]-ax(bu[k])[:,0],P[:,1]-ax(bu[k])[:,1])/(R*prof(bu[k])+1e-3)-0.35)/0.75,0,1)*(1-0.6*dep); C[:,1]=np.repeat(0.10+0.80*ao,4)+0.10*np.tile([0,0.5,1,0.5],n)
    mm=16;kk=18; th=np.arange(kk)/kk*6.283; uu=np.linspace(0.0,0.94,mm); U,T=np.meshgrid(uu,th,indexing='ij'); rr=R*prof(U)*0.50*(1+0.25*np.sin(T*3+U*14+seed)); A_=ax(uu)[:,None,:]; Vc=(np.stack([rr*np.cos(T),rr*np.sin(T),0.3+U*h],-1)+A_).reshape(-1,3); Fc=grid_faces(kk,mm,wrap_u=True); Cc=np.zeros((len(Vc),4))
    tk=np.array([[0.14*np.cos(t_),0.14*np.sin(t_),z] for z in (-1.0,1.4) for t_ in th]); 
    return merge([(V,F,C),(Vc,Fc,Cc),(tk,grid_faces(kk,2,wrap_u=True),np.zeros((len(tk),4)))])
def bush(seed,R=1.0,n=3000):
    rng=np.random.default_rng(seed); d=rand_unit(rng,n); d[:,2]=np.abs(d[:,2])*0.9-0.05; lob=0.75+0.45*noise(d*1.9+seed,seed)+0.2*noise(d*4.3+seed,seed+1); dep=rng.random(n)**2; P=d*(R*lob*(1-0.4*dep))[:,None]*np.array([1,1,0.75]); V,F=leaf_cloud(P,d,R*0.055,rng,0.25,2.0)
    C=np.zeros((len(V),4)); C[:,0]=np.repeat(rng.random(n),4); C[:,1]=np.repeat(1-0.85*dep,4); return merge([(V,F,C)])
def tuft(seed,n=46,h=0.17,spread=0.07,flowers=0):
    rng=np.random.default_rng(seed); parts=[]; K=5
    for i in range(n):
        a=rng.random()*6.283; b=spread*np.sqrt(rng.random()); base=np.array([b*np.cos(a),b*np.sin(a),-0.01]); H=h*(0.45+0.75*rng.random()); lean=rng.uniform(0.15,0.9)*H; da=a+rng.normal(0,0.7); w=0.0016+0.0017*rng.random()
        u=np.linspace(0,1,K); c=base+np.stack([np.cos(da)*lean*u**2,np.sin(da)*lean*u**2,H*u*(1-0.25*u*lean/H)],1); s=np.array([-np.sin(da),np.cos(da),0.0]); ww=(w*(1-u**1.6))[:,None]
        V=np.stack([c-s*ww,c+s*ww],1).reshape(-1,3); k=np.arange(K-1)*2; F=np.concatenate([np.stack([k,k+1,k+3],1),np.stack([k,k+3,k+2],1)]); C=np.zeros((len(V),4));C[:,0]=rng.random(); U=np.zeros((len(V),2));U[:,1]=np.repeat(u,2); parts.append((V,F,C,U))
    for i in range(flowers):
        a=rng.random()*6.283;b=spread*1.3*np.sqrt(rng.random()); H=h*(0.8+0.8*rng.random()); top=np.array([b*np.cos(a)*1.8,b*np.sin(a)*1.8,H]); bs=np.array([b*np.cos(a),b*np.sin(a),0]); s=np.array([0.0011,0,0]);s2=np.array([0,0.0011,0])
        V=np.array([bs-s,bs+s2,bs+s,top-s,top+s2,top+s]); F=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]]); C=np.zeros((6,4));U=np.zeros((6,2));U[3:,1]=0.6; parts.append((V,F,C,U))
        np_=6; r=0.011+0.006*rng.random(); tl=rng.normal(0,0.35,2)
        for p in range(np_):
            t=p/np_*6.283; d=np.array([np.cos(t),np.sin(t),0.25]);d[2]+=tl@d[:2]; sd=np.array([-np.sin(t),np.cos(t),0]); V=np.array([top,top+d*r*0.6+sd*r*0.42,top+d*r*1.15,top+d*r*0.6-sd*r*0.42]); F=np.array([[0,1,2],[0,2,3]]); C=np.zeros((4,4));C[:,2]=1; parts.append((V,F,C,np.full((4,2),1.0)))
    return merge(parts)

def conifer(seed,h=1.0,tiers=8,seg=11):
    rng=np.random.default_rng(seed); parts=[]
    for k in range(tiers):
        u=k/tiers; z0=0.10+0.86*u; R=0.17*(1-u)**0.85+0.012; dz=0.20*(1-u*0.5); a=np.arange(seg*2)/(seg*2)*6.283+rng.random()*6; r=np.where(np.arange(seg*2)%2==0,1.0,0.55)*R*(0.75+0.5*rng.random(seg*2)); ring=np.stack([r*np.cos(a),r*np.sin(a),z0-dz*0.35*r/R*(0.7+0.5*rng.random(seg*2))],1); top=np.array([[0,0,z0+dz]])
        V=np.concatenate([top,ring])*h; n=seg*2; F=np.stack([np.zeros(n,int),1+np.arange(n),1+(np.arange(n)+1)%n],1); C=np.zeros((n+1,4));C[:,0]=rng.random(n+1);C[0,1]=0.15;C[1:,1]=r/R*0.75+0.2; parts.append((V,F,C))
    return merge(parts)
