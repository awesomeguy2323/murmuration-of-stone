"""what the camera's microphones would have heard: every cue is taken from an event in the world"""
import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from lib import *
import build as b, actors as ac, fx as FXM, flock as fk
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
SR=48000; N=int(10*SR); rng=np.random.default_rng(2024); T=np.arange(N)/SR
tc=np.linspace(0,10,601); YAW=np.unwrap(np.radians([float(b.cam(t)[4]) for t in tc])); yaw=np.interp(T,tc,YAW)
def band(x,lo,hi,o=2):
    if lo<=0: s=butter(o,hi,'low',fs=SR,output='sos')
    elif hi>=SR/2: s=butter(o,lo,'high',fs=SR,output='sos')
    else: s=butter(o,[lo,hi],'band',fs=SR,output='sos')
    return sosfilt(s,x)
def white(n=N): return rng.standard_normal(n)
def norm(x): return x/(np.sqrt(np.mean(x**2))+1e-12)
def slow(rate,n=N):
    k=int(n/SR*rate)+4; return np.interp(np.linspace(0,k-1,n),np.arange(k),np.convolve(rng.standard_normal(k+2),[.25,.5,.25],'valid'))
def gains(az,y):
    r=az-y; s=np.sin(r)*0.80; back=0.70+0.30*np.cos(r); return np.sqrt(0.5*(1-s))*back,np.sqrt(0.5*(1+s))*back
dry=np.zeros((N,2)); wet=np.zeros((N+SR*4,2))
def cont(x,az,g,send=0.0):
    L,R=gains(az,yaw); dry[:,0]+=x*L*g; dry[:,1]+=x*R*g
    if send: wet[:N,0]+=x*L*g*send; wet[:N,1]+=x*R*g*send
def event(x,t,pos,g,send=0.5,ref=12.0,delay=True):
    d=max(2.0,float(np.linalg.norm(np.asarray(pos)-b.EYE))); t2=t+(d/343.0 if delay else 0); i=int(t2*SR)
    if i>=N or i+len(x)<0: return
    az=np.arctan2(pos[0],pos[1]); y=np.interp(t2,tc,YAW); L,R=gains(az,y); a=g*ref/(d+ref*0.5)
    j0=max(0,-i); n=min(len(x),N-i)
    if n<=j0: return
    seg=x[j0:n]*a; dry[i+j0:i+n,0]+=seg*L; dry[i+j0:i+n,1]+=seg*R; wet[i+j0:i+n,0]+=seg*L*send; wet[i+j0:i+n,1]+=seg*R*send
# ---------------------------------------------------------------- beds
gust=np.clip(0.62+0.42*slow(1.1)+0.22*slow(3.0),0.08,2.2)
cont(norm(band(white(),140,900))*gust,np.radians(245),0.018); cont(norm(band(white(),900,3800))*gust**1.6,np.radians(200),0.0048)
face=0.5+0.5*np.cos(np.radians(245)-yaw); buf=norm(band(white(),18,95))*np.clip(gust-0.55,0,2)**1.5*(0.25+0.75*face)*np.clip(1+0.9*slow(9),0,3)
for c in (0,1): dry[:,c]+=0.055*(0.75*buf+0.25*norm(band(white(),18,95))*np.clip(gust-0.6,0,2))
lap=np.clip(slow(2.3)+0.35,0,3)**1.3
for az in (20,140,260): cont(norm(band(white(),280,1500))*np.clip(slow(2.6)+0.25,0,3)**1.4,np.radians(az),0.0115); cont(norm(band(white(),1500,5200))*np.clip(slow(4)+0.1,0,3)**2,np.radians(az+40),0.0034)
for _ in range(90): # water plinks round the pier
    n=int(SR*rng.uniform(0.018,0.07)); tt=np.arange(n)/SR; f=rng.uniform(500,1900); x=np.sin(2*np.pi*(f*tt+f*rng.uniform(2,7)*tt*tt))*np.exp(-tt*rng.uniform(55,130))*np.minimum(1,tt*900); event(x,rng.uniform(0,10),pol(rng.uniform(0,360),rng.uniform(4,8),0.2),rng.uniform(0.004,0.018),0.1)
cont(norm(band(white(),350,5200)+0.8*band(white(),90,350))*(1+0.12*slow(6)),np.radians(231),0.023,0.35)      # the falls
tw=band(white(),28,120); cont(norm(tw)*(1+0.5*slow(1.5)),np.radians(115),0.050,0.3); cont(norm(band(white(),35,150))*np.clip(0.5+T/12,0,1.2)*(1+0.4*slow(2)),np.radians(252),0.042,0.4); cont(norm(band(white(),25,90))*(1+0.4*slow(1)),np.radians(180),0.030,0.4)
# ---------------------------------------------------------------- stone
def clack(size):
    n=int(SR*0.55); t=np.arange(n)/SR; f0=520/max(size,0.3)**0.75*rng.uniform(0.8,1.25); x=np.zeros(n)
    for k,r in enumerate((1,1.58,2.24,2.92,3.71,5.1)): x+=np.sin(2*np.pi*f0*r*rng.uniform(0.97,1.03)*t+rng.uniform(0,6.28))*np.exp(-t*(16+11*k)*rng.uniform(0.8,1.3))/(1+0.55*k)
    c=band(white(n),300,min(6500,9000/max(size,0.5)**0.5))*np.exp(-t*150); th=np.sin(2*np.pi*(62/max(size,1)**0.3)*t)*np.exp(-t*15)
    return (0.55*x+0.55*c+0.75*th)*np.minimum(1,t*3000)
TPL={s:[clack(s) for _ in range(14)] for s in (0.8,1.8,3.5,7.0)}
def far(x,d): return band(x,0,max(700.0,min(15000.0,9000.0*40/(d+40))),1)
TF={(s,k):[far(x,k) for x in v] for s,v in TPL.items() for k in (20,60,150,300,500)}
def pickt(size,d): s=min(TPL,key=lambda q:abs(np.log(q/size))); k=min((20,60,150,300,500),key=lambda q:abs(q-d)); v=TF[(s,k)]; return v[rng.integers(len(v))]
fx=FXM.FX(); G=fx.A['G']
for name,g,mx in (('gate',0.20,520),('bridge',0.20,620),('tower',0.22,420)):
    L=G[name]; m=np.nonzero((L['a']>-0.8)&(L['a']<9.05))[0]; m=rng.permutation(m)[:mx]
    for i in m: d=np.linalg.norm(L['T'][i]-b.EYE); event(pickt(max(0.5,L['size'][i]),d),L['a'][i],L['T'][i],g*rng.uniform(0.35,1.0)*(1.0+0.10*L['size'][i]),0.55)
W=G['wall']
for i in np.nonzero((W['a']>-0.6)&(W['a']<9.6))[0]:
    d=np.linalg.norm(W['T'][i]-b.EYE); event(pickt(W['size'][i],d),W['a'][i]+rng.uniform(0,0.12),W['T'][i],0.17*rng.uniform(0.4,1.1),0.7)
    if rng.random()<0.30: # grinding as it slides out of its socket
        n=int(SR*rng.uniform(0.35,0.8)); t=np.arange(n)/SR; x=band(white(n),90,900)*np.clip(1+1.2*np.interp(t,np.linspace(0,t[-1],60),rng.standard_normal(60)),0,3)*np.maximum(np.sin(np.pi*t/t[-1]),0)**0.7; event(x,W['a'][i],W['T'][i],0.30,0.6)
for _ in range(420): # flock stones knocking together overhead
    t=rng.uniform(-0.3,10); p=fk.river_path({k:(v[[int(rng.integers(G['river']['n']))]] if isinstance(v,np.ndarray) else v) for k,v in G['river'].items()},t)[0]; d=np.linalg.norm(p-b.EYE)
    if d<260: event(pickt(rng.choice([0.8,0.8,1.8]),d),t,p,0.085*rng.uniform(0.3,1),0.45)
# ---------------------------------------------------------------- water
def splash(size):
    n=int(SR*(0.35+0.30*size)); t=np.arange(n)/SR; e=np.minimum(1,t*140)*np.exp(-t*(7.5/(0.5+0.5*size))); x=band(white(n),180/size**0.5,2400)*e+0.65*band(white(n),2400,9000)*np.minimum(1,t*60)*np.exp(-t*6.0)+0.9*np.sin(2*np.pi*(95/size**0.4*t-30*t*t))*np.exp(-t*20); return x
SP={s:[splash(s) for _ in range(8)] for s in (0.6,1.2,2.4)}
def ps(z): s=min(SP,key=lambda q:abs(q-z)); return SP[s][rng.integers(8)]
for t,p,z in zip(fx.lt,fx.lp,fx.lsz):
    if t<10: event(ps(0.7*z),t,p,0.11*rng.uniform(0.6,1.1)*(0.5+0.35*z),0.35)
for i in rng.permutation(len(fx.st))[:900]: event(ps(0.35*fx.ssz[i]),fx.st[i],fx.sp[i],0.045*rng.uniform(0.4,1.0),0.35)
# ---------------------------------------------------------------- things passing
def whoosh(dur,f): n=int(SR*dur); t=np.linspace(-1,1,n); w=white(n); lo=band(w,f*0.35,f*1.0); hi=band(w,f,f*2.6); e=np.exp(-(t/0.34)**2); up=np.clip(0.75-0.6*t,0.05,1.3); return (lo*(1.1-0.4*up)+hi*up*0.6)*e
for (t0,az,el,d,v,sz,fam,g) in ac.FLY: dur=1.5; event(whoosh(dur,260/sz**0.5),t0-dur/2,azel(az,el)*d+b.EYE,0.34*sz**0.6,0.12,delay=False)
tr=np.arange(1.5,6.0,0.02); dd=np.array([np.linalg.norm(ac.RIDE(t)-b.EYE) for t in tr]); k=dd.argmin(); event(whoosh(2.6,150),tr[k]-1.3,ac.RIDE(tr[k]),0.85,0.2,delay=False)
def flap(n,rate,lo,hi,sharp):
    x=band(white(n),lo,hi); t=np.arange(n)/SR; ph=np.cumsum(rate*(1+0.35*np.interp(t,np.linspace(0,t[-1],int(t[-1]*5)+2),rng.standard_normal(int(t[-1]*5)+2))))/SR; return x*(0.10+np.clip(np.sin(2*np.pi*ph),0,1)**sharp)
cont(norm(flap(N,6.2,350,3200,5))*np.clip(gust,0.3,1.6),np.radians(327),0.0185); cont(norm(flap(N,2.6,90,1000,3)),np.radians(324),0.010)
bp=np.array([ac.pose(('boat',0),t)[1] for t in tc]); bd=np.interp(T,tc,np.linalg.norm(bp-b.EYE,axis=1)); baz=np.interp(T,tc,np.unwrap(np.arctan2(bp[:,0],bp[:,1]))); sl=norm(flap(N,1.7,70,1300,4))*12/(bd+4)
L_,R_=gains(baz,yaw); dry[:,0]+=0.030*sl*L_; dry[:,1]+=0.030*sl*R_; bw=norm(band(white(),350,2600))*(1+0.4*slow(5))*(10/(bd+2))**1.3; dry[:,0]+=0.020*bw*L_; dry[:,1]+=0.020*bw*R_
for t in (5.6,6.3,7.05,7.8): # hull and mast creak
    n=int(SR*0.42); tt=np.arange(n)/SR; f=rng.uniform(170,250); ph=2*np.pi*np.cumsum(f*(1+0.35*tt/0.42+0.03*np.interp(tt,np.linspace(0,.42,40),rng.standard_normal(40))))/SR; x=sum(np.sin(ph*h)/h**1.1 for h in (1,2,3,4,5,7))*np.maximum(np.sin(np.pi*tt/0.42),0)**1.4*(0.6+0.4*np.sign(np.sin(2*np.pi*34*tt))); event(x,t,ac.pose(('boat',0),t)[1],0.035,0.1)
def cry():
    n=int(SR*rng.uniform(0.16,0.34)); t=np.arange(n)/SR; u=t/t[-1]; f=rng.uniform(2500,3200)*(1+0.22*np.sin(np.pi*np.clip(u,0,1)**0.7)-0.30*u); ph=2*np.pi*np.cumsum(f)/SR; am=0.65+0.35*np.sin(2*np.pi*rng.uniform(45,75)*t); x=(np.sin(ph+0.9*np.sin(ph*0.5))+0.45*np.sin(2*ph)+0.22*np.sin(3*ph)+0.12*white(n))*am; return x*np.maximum(np.sin(np.pi*u),0)**0.6
for t0,fl in ((0.9,0),(1.7,0),(2.05,0),(2.9,0),(6.5,3),(6.95,3),(7.5,3),(8.25,2),(8.6,2),(8.75,2),(9.2,2),(9.45,2)):
    V=ac.birds(G['actors']['fl'][fl],t0); p=V[rng.integers(len(V))]
    for j in range(rng.integers(1,4)): event(cry(),t0+j*rng.uniform(0.2,0.34),p,0.050*rng.uniform(0.5,1),0.35)
# ---------------------------------------------------------------- the person holding the camera
k=0
while True:
    t=(k+1-0.095)/1.28; k+=1
    if t>9.9: break
    w=float(np.interp(t,b._T,b._W))
    if w<0.15: continue
    n=int(SR*0.30); tt=np.arange(n)/SR; th=np.sin(2*np.pi*(88*tt-70*tt*tt))*np.exp(-tt*34); gr=band(white(n),900,5200)*(np.exp(-((tt-0.05)/0.035)**2)+0.7*np.exp(-((tt-0.14)/0.05)**2))*np.clip(1+np.interp(tt,np.linspace(0,.3,90),rng.standard_normal(90)),0,3); x=(0.85*th+0.16*gr)*np.minimum(1,tt*700); i=int((t-0.02)*SR); m=min(n,N-i)
    for c,g in ((0,1.0 if k%2 else 0.85),(1,0.85 if k%2 else 1.0)): dry[i:i+m,c]+=0.105*w*g*x[:m]
    j=int(max(0,(t+0.05)*SR)); hn=int(SR*0.06); ht=np.arange(hn)/SR; hx=band(white(hn),120,900)*np.exp(-ht*70)*0.05*w
    if j+hn<N: dry[j:j+hn]+=hx[:,None]
cl=norm(band(white(),500,4200))*np.clip(slow(5)+0.0,0,3)**2*np.interp(T,b._T,b._W); dry+=0.0050*cl[:,None]   # sleeves rustling
# ---------------------------------------------------------------- the keystone (brought forward from its true 0.76 s lag so the lock is heard before the cut)
n=int(SR*3.0); t=np.arange(n)/SR; x=1.5*np.sin(2*np.pi*(44*t-3.2*t*t))*np.exp(-t*2.4)+0.9*np.sin(2*np.pi*71*t+0.4)*np.exp(-t*3.6)+0.5*np.sin(2*np.pi*117*t)*np.exp(-t*5.5)+0.30*np.sin(2*np.pi*186*t)*np.exp(-t*7)+1.1*band(white(n),60,700)*np.exp(-t*11)+0.35*band(white(n),700,2600)*np.exp(-t*26)
event(x*np.minimum(1,t*500),9.15+0.10,fk.GC+np.array([0,0,67.]),3.1,0.75,delay=False)
# ---------------------------------------------------------------- the valley answers
m=int(SR*3.4); ti=np.arange(m)/SR; ir=np.zeros((m,2))
for c in (0,1):
    tail=band(white(m),120,2200)*np.exp(-ti*1.75)*np.clip(ti/0.10,0,1); ir[:,c]=tail*0.010
    for dl,g in ((0.66,0.30),(0.79,0.24),(1.32,0.15),(1.9,0.10),(2.7,0.07)): q=int((dl+rng.uniform(-0.012,0.012))*SR); bl=int(SR*0.11); ir[q:q+bl,c]+=g*0.16*band(white(bl),120,1300)*np.exp(-np.arange(bl)/SR*26)
rv=np.stack([fftconvolve(wet[:N,c],ir[:,c])[:N] for c in (0,1)],1)
mix=dry+0.95*rv
mix+=0.00055*rng.standard_normal((N,2))                      # preamp hiss
mix=np.stack([band(mix[:,c],38,15500,1) for c in (0,1)],1)
# in-camera wind-cut filter and the presence lift of small microphones (the keystone's low end is let through at 45%)
lowpart=np.stack([band(mix[:,c],0,95,2) for c in (0,1)],1); kw=np.clip((T-9.18)/0.06,0,1)[:,None]
mix=mix-lowpart*(0.72-0.45*kw); mix=mix+np.stack([1.15*band(mix[:,c],420,15000,1)+0.55*band(mix[:,c],2200,9000,1) for c in (0,1)],1)
# automatic level control, as a camera would apply
lv=np.sqrt(np.maximum(sosfilt(butter(1,5,'low',fs=SR,output='sos'),(mix**2).mean(1)),1e-9)); g=(np.median(lv)/lv)**0.32; g=np.clip(sosfilt(butter(1,1.6,'low',fs=SR,output='sos'),np.r_[np.full(SR,g[:SR].mean()),g])[SR:],0.45,1.7); mix*=g[:,None]
mix*=10**(-19/20)/np.sqrt((mix**2).mean()); mix=np.tanh(mix*1.15)/1.15*0.97
f=int(0.06*SR); mix[:f]*=np.linspace(0,1,f)[:,None]; f=int(0.10*SR); mix[-f:]*=np.linspace(1,0,f)[:,None]
assert np.isfinite(mix).all(),'non-finite audio'
wavfile.write(f'{ROOT}/out/sound.wav',SR,(np.clip(mix,-1,1)*32767).astype(np.int16))
r=[round(20*np.log10(np.sqrt((mix[i*SR:(i+1)*SR]**2).mean())),1) for i in range(10)]; print('rms dB per second',r,'peak',round(float(np.abs(mix).max()),3),'L/R',[round(float(np.sqrt((mix[:,c]**2).mean())),3) for c in (0,1)])
