#include <metal_stdlib>
using namespace metal;
// ---------- units: km ----------
constant float RG=6360.0, RT=6460.0;
constant float3 BR=float3(5.802e-3,13.558e-3,33.1e-3);
constant float BMs=3.996e-3*1.9, BMa=4.4e-3*1.2;
constant float3 BO=float3(0.650e-3,1.881e-3,0.085e-3);
constant float HR=8.0, HM=1.2;
constant float MIEG=0.80;
constant float3 GROUND=float3(0.25,0.26,0.25);

struct U { float3 sun; uint W; uint H; uint y0; uint spp; float elMin; float elMax; float cov; };

inline float altOf(float3 p){ // p relative to ground point (0,0,0) on sphere surface, z up
  float r=length(p+float3(0,0,RG)); return (dot(p,p)+2*RG*p.z)/(r+RG);
}
inline float2 hitSphere(float3 o,float3 d,float ha){ // intersect sphere altitude ha, returns t0,t1 (or -1)
  float b=dot(o,d)+RG*d.z; float c=dot(o,o)+2*RG*o.z - ha*(2*RG+ha);
  float disc=b*b-c; if(disc<0) return float2(-1); float s=sqrt(disc);
  float q = b>0 ? -b-s : -b+s; float t0=q, t1=c/q; return float2(min(t0,t1),max(t0,t1));
}
inline void medium(float h, thread float3&sR, thread float&sM, thread float3&ext){
  h=max(h,0.0); float dr=exp(-h/HR), dm=exp(-h/HM), doz=max(0.0,1-abs(h-25.0)/15.0);
  sR=BR*dr; sM=BMs*dm; ext=sR+(BMs+BMa)*dm+BO*doz;
}
constexpr sampler lin(filter::linear,address::clamp_to_edge);
constexpr sampler rep(filter::linear,address::repeat);

inline float2 tUV(float h,float mu){ return float2(0.5+0.5*sign(mu)*sqrt(abs(mu)), sqrt(saturate(h/100.0))); }
inline float3 Tsun(texture2d<float> T,float h,float mu){ return T.sample(lin,tUV(h,mu)).rgb; }

kernel void k_trans(texture2d<float,access::write> out [[texture(0)]], uint2 g [[thread_position_in_grid]]){
  float2 uv=(float2(g)+0.5)/float2(out.get_width(),out.get_height());
  float a=uv.x*2-1; float mu=sign(a)*a*a; float h=uv.y*uv.y*100.0;
  float3 o=float3(0,0,max(h,0.001)); float3 d=float3(sqrt(max(0.0,1-mu*mu)),0,mu);
  float2 tg=hitSphere(o,d,0.0);
  if(tg.x>0.0||(tg.y>0&&tg.x>0)){ out.write(float4(0),g); return; }
  float tm=hitSphere(o,d,100.0).y; float3 tau=0; const int N=256;
  for(int i=0;i<N;i++){ float f0=float(i)/N,f1=float(i+1)/N; f0*=f0;f1*=f1; float t=(f0+f1)*0.5*tm; float3 sR,e; float sM; medium(altOf(o+d*t),sR,sM,e); tau+=e*(f1-f0)*tm; }
  out.write(float4(exp(-tau),1),g);
}
kernel void k_ms(texture2d<float,access::write> out [[texture(0)]], texture2d<float> T [[texture(1)]], uint2 g [[thread_position_in_grid]]){
  float2 uv=(float2(g)+0.5)/float2(out.get_width(),out.get_height());
  float a=uv.x*2-1; float mus=sign(a)*a*a; float h=uv.y*uv.y*100.0; h=clamp(h,0.01,99.9);
  float3 o=float3(0,0,h), sun=float3(sqrt(max(0.0,1-mus*mus)),0,mus);
  float3 L2=0,fms=0; const int SQ=8; 
  for(int i=0;i<SQ;i++)for(int j=0;j<SQ;j++){
    float ph=2*M_PI_F*(i+0.5)/SQ, ct=1-2*(j+0.5)/SQ, st=sqrt(1-ct*ct); float3 d=float3(st*cos(ph),st*sin(ph),ct);
    float2 tg=hitSphere(o,d,0.0); float2 tt=hitSphere(o,d,100.0); bool gnd=tg.x>0; float tm=gnd?tg.x:tt.y;
    float3 thr=1,L=0,f=0; const int N=24; float dt=tm/N;
    for(int k=0;k<N;k++){ float3 p=o+d*dt*(k+0.5); float hh=altOf(p); float3 sR,e;float sM; medium(hh,sR,sM,e);
      float3 up=normalize(p+float3(0,0,RG)); float3 Ts=Tsun(T,hh,dot(up,sun)); float3 sc=sR+sM; float3 tr=exp(-e*dt); float3 inte=(1-tr)/max(e,1e-7);
      L+=thr*sc*Ts*inte/(4*M_PI_F); f+=thr*sc*inte; thr*=tr; }
    if(gnd){ float3 p=o+d*tm; float3 up=normalize(p+float3(0,0,RG)); L+=thr*Tsun(T,0.0,dot(up,sun))*saturate(dot(up,sun))*GROUND/M_PI_F; }
    L2+=L; fms+=f;
  }
  L2/=SQ*SQ; fms/=SQ*SQ; 
  out.write(float4(L2/(1-min(fms,0.99)),1),g);
}
// ---------- tiling noises ----------
inline uint3 h3(uint3 x){ x=x*1664525u+1013904223u; x.x+=x.y*x.z; x.y+=x.z*x.x; x.z+=x.x*x.y; x^=x>>16u; x.x+=x.y*x.z; x.y+=x.z*x.x; x.z+=x.x*x.y; return x; }
inline float3 hf3(int3 c,int per,uint s){ uint3 u=uint3((c%per+per)%per)+uint3(s*101u,s*47u,s*13u); return float3(h3(u))/4294967295.0; }
inline float gradn(float3 p,int per,uint s){ int3 i=int3(floor(p)); float3 f=p-floor(p); float3 u=f*f*f*(f*(f*6-15)+10);
  float r=0; float v[8]; for(int k=0;k<8;k++){ int3 o=int3(k&1,(k>>1)&1,(k>>2)&1); float3 gr=normalize(hf3(i+o,per,s)*2-1); v[k]=dot(gr,f-float3(o)); }
  r=mix(mix(mix(v[0],v[1],u.x),mix(v[2],v[3],u.x),u.y),mix(mix(v[4],v[5],u.x),mix(v[6],v[7],u.x),u.y),u.z); return r; }
inline float worl(float3 p,int per,uint s){ int3 i=int3(floor(p)); float3 f=p-floor(p); float m=10; for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ int3 o=int3(x,y,z); float3 r=float3(o)+hf3(i+o,per,s)-f; m=min(m,dot(r,r)); } return 1-saturate(sqrt(m)); }
inline float rmp(float v,float a,float b,float c,float d){ return c+(v-a)/(b-a)*(d-c); }
kernel void k_n3(texture3d<float,access::write> out [[texture(0)]], uint3 g [[thread_position_in_grid]]){
  float3 p=(float3(g)+0.5)/float(out.get_width());
  float pf=0,a=1,n=0; for(int o=0;o<7;o++){ int per=4<<o; pf+=a*gradn(p*per,per,o); n+=a; a*=0.55; } pf=saturate(pf/n*1.6+0.5);
  float w0=worl(p*4,4,21)*0.625+worl(p*8,8,22)*0.25+worl(p*16,16,23)*0.125;
  float w1=worl(p*8,8,31)*0.625+worl(p*16,16,32)*0.25+worl(p*32,32,33)*0.125;
  float w2=worl(p*16,16,41)*0.625+worl(p*32,32,42)*0.25+worl(p*64,64,43)*0.125;
  float pw=rmp(pf,0,1,w0,1);
  out.write(float4(saturate(pw),w0,w1,w2),g);
}
inline float n2(float2 p,uint s){ return gradn(float3(p,0.5),1024,s); }
inline float fbm2(float2 p,int oct,uint s){ float a=0.5,r=0; for(int i=0;i<oct;i++){ r+=a*n2(p,s+i); p=float2(p.x*0.8-p.y*0.6,p.x*0.6+p.y*0.8)*2.03+17.3; a*=0.5;} return r; }

struct Cl { texture3d<float> N; float cov; };
constant float CB=1.7, CT=11.5;
constant int NT=13;
constant float4 TW[NT]={float4(11.0,-7.5,2.9,5.2),float4(4.6,-13.0,3.3,7.0),float4(-5.2,-13.2,3.0,5.6),float4(-11.5,-9.0,3.4,7.2),float4(15.0,-0.5,3.0,4.8),float4(-15.0,-1.5,3.2,5.2),float4(19.0,12.0,3.4,4.4),float4(-14.0,18.0,2.6,3.4),float4(9.5,-18.0,4.0,7.0),float4(-22.0,-13.0,4.4,6.6),float4(25.0,-9.0,4.6,6.4),float4(-20.0,9.0,3.2,4.4),float4(0.0,-22.0,4.6,7.2)};
inline float h1(uint a,uint b){ uint3 v=h3(uint3(a*73u+11u,b*151u+5u,a^b)); return float(v.x)/4294967295.0; }
inline float towers(float3 p,float h){
  float f=-10; 
  for(int i=0;i<NT;i++){ float4 t=TW[i]; float2 dq=p.xy-t.xy; if(dot(dq,dq)>t.z*t.z*3.4) continue;
    for(uint k=0;k<26u;k++){ float lv=float(k)/25.0; float a=h1(i,k*3u)*6.2832; float rr=t.z*sqrt(h1(i,k*3u+1u))*mix(1.05,0.22,pow(lv,0.75));
      float lean=lv*lv*1.1; float3 c=float3(t.x+cos(a)*rr+lean,t.y+sin(a)*rr, CB+0.25+lv*t.w*(0.82+0.25*h1(i,99u+k)));
      float r=t.z*mix(0.44,0.25,lv)*(0.75+0.55*h1(i,k*3u+2u)); float d=r-length(float3(p.xy,h)-c); 
      float kk=0.22; float m=saturate(0.5+0.5*(d-f)/kk); f=mix(f,d,m)+kk*m*(1-m); }
  }
  return f;
}
inline float covAt(float2 q,float cov,thread float&type){
  float az=atan2(q.x,q.y), r=length(q);
  float c=fbm2(q/9.0+3.7,4,5)*1.5+0.5;
  float c2=fbm2(q/2.6-9.1,4,15)*1.5+0.5;
  float front=0.5-0.5*cos(az-0.2);
  float base=mix(0.36,0.55,front)*cov;
  base*=smoothstep(3.0,9.0,r);
  type=saturate(0.10+0.28*smoothstep(0.5,0.9,c));
  return min(0.80,saturate(smoothstep(1-base-0.16,1-base+0.34,c*0.6+c2*0.4)*0.8));
}
inline float cloudD(Cl c,float3 p,float h,bool detail){
  float hf=(h-CB)/(CT-CB); if(hf<=0||hf>=1) return 0;
  float out=0;
  // explicit congestus towers
  float f=towers(p,h);
  if(f>-1.15){
    float w0=c.N.sample(rep,p/6.4+0.21,level(0)).g; float w1=c.N.sample(rep,p/2.5+0.63,level(0)).g;
    f+=1.05*(w0-0.52)+0.62*(w1-0.50);
    if(detail&&f>-0.45&&f<0.5){ float3 wv=c.N.sample(rep,p/1.7,level(0)).rgb-0.5; float3 q=p+0.05*wv; f+=0.27*(c.N.sample(rep,q/1.02+0.11,level(0)).g-0.5)+0.125*(c.N.sample(rep,q/0.46+0.77,level(0)).g-0.5)+0.065*(c.N.sample(rep,q/0.2+0.4,level(0)).g-0.5); }
    f=min(f,(h-CB-0.05)*1.4+0.12*(w1-0.5));
    out=saturate(f/0.085);
  }
  // field of small fair-weather cumulus
  if(hf<0.24){ float type; float3 ww=(c.N.sample(rep,p/4.0,level(0)).rgb-0.5)*1.3; float cv=covAt(p.xy+ww.xy,c.cov,type); 
    if(cv>0.03){ float topf=mix(0.07,0.50,type); if(hf<topf){
      float4 s=c.N.sample(rep,p/5.2+0.13,level(0)); float lf=s.g*0.5+s.b*0.3+s.a*0.2; float b=rmp(s.r,lf-1.0,1.0,0.0,1.0);
      float g=saturate(hf/0.02)*pow(saturate((topf-hf)/(topf*0.8)),0.5);
      float d=saturate(saturate(rmp(b*g,1.0-cv,1.0,0.0,1.0))*2.0);
      if(d>0&&detail){ float4 s1=c.N.sample(rep,p/1.15,level(0)), s2=c.N.sample(rep,p/0.36+0.4,level(0)); float e=s1.g*0.4+s1.b*0.25+s2.g*0.2+s2.b*0.15; d=saturate(rmp(d,mix(e,1-e,saturate(hf*12))*0.72,1.0,0.0,1.0)*1.6); }
      out=max(out,d); } } }
  return out;
}
inline float hg(float c,float g){ float g2=g*g; return (1-g2)/(4*M_PI_F*pow(max(1e-4,1+g2-2*g*c),1.5)); }

inline float3 atmo(float3 o,float3 d,float tmax,float3 sun,texture2d<float> T,texture2d<float> MS,thread float3&trans,float jit){
  float2 tt=hitSphere(o,d,100.0); float tm=min(tt.y,tmax); float mu=dot(d,sun);
  float pr=3.0/(16*M_PI_F)*(1+mu*mu); float pm=hg(mu,MIEG)*0.85+hg(mu,-0.1)*0.15;
  float3 thr=1,L=0; const int N=72; 
  for(int i=0;i<N;i++){ float f0=float(i)/N,f1=float(i+1)/N; f0*=f0;f1*=f1; float t=mix(f0,f1,jit)*tm; float dt=(f1-f0)*tm;
    float3 p=o+d*t; float h=altOf(p); float3 sR,e;float sM; medium(h,sR,sM,e); float3 up=normalize(p+float3(0,0,RG)); float ms=dot(up,sun);
    float3 Ts=Tsun(T,h,ms); float3 mm=MS.sample(lin,tUV(h,ms)).rgb;
    float3 S=Ts*(sR*pr+sM*pm)+mm*(sR+sM); float3 tr=exp(-e*dt); L+=thr*S*(1-tr)/max(e,1e-7); thr*=tr; }
  trans=thr; return L;
}
inline uint pcg(thread uint&s){ s=s*747796405u+2891336453u; uint w=((s>>((s>>28u)+4u))^s)*277803737u; return (w>>22u)^w; }
inline float rnd(thread uint&s){ return float(pcg(s)>>8)*(1.0/16777216.0); }

kernel void k_sky(texture2d<float,access::write> out [[texture(0)]], texture2d<float> T [[texture(1)]], texture2d<float> MS [[texture(2)]], texture3d<float> N3 [[texture(3)]], constant U&u [[buffer(0)]], uint2 g0 [[thread_position_in_grid]]){
  uint2 g=uint2(g0.x,g0.y+u.y0); if(g.y>=u.H) return;
  uint s=g.x*1973u+g.y*9277u*131u+7u; pcg(s);
  Cl c; c.N=N3; c.cov=u.cov; float3 acc=0; float3 sun=u.sun;
  float3 amb0=0; // sky ambient estimate
  for(uint k=0;k<u.spp;k++){
    float2 uv=(float2(g)+float2(rnd(s),rnd(s)))/float2(u.W,u.H);
    float az=uv.x*2*M_PI_F; float el=u.elMax-(u.elMax-u.elMin)*uv.y; // row0=top
    float3 d=float3(sin(az)*cos(el),cos(az)*cos(el),sin(el)); if(d.z<0.0004) {d.z=0.0004; d=normalize(d);}
    float3 o=float3(0,0,0.005); float3 tr; float jit=rnd(s);
    float3 L=atmo(o,d,1e6,sun,T,MS,tr,0.5);
    float3 ambTop=MS.sample(lin,tUV(6.0,sun.z)).rgb*4.5*float3(0.9,1.0,1.1)+float3(0.010,0.018,0.034); float3 ambBot=Tsun(T,1.0,sun.z)*sun.z*0.16*GROUND+float3(0.004,0.006,0.010);
    // ---- cirrus & altocumulus sheets (2D, thin) ----
    float mu=dot(d,sun);
    for(int lay=0;lay<2;lay++){
      float ha=lay==0?9.8:7.0; float t=hitSphere(o,d,ha).y; float3 p=o+d*t; float2 q=p.xy; float dn;
      if(lay==0){ float2 w=float2(fbm2(q/16.0+5.0,6,60),fbm2(q/16.0-8.0,6,70)); float2 a=float2(q.x*0.80+q.y*0.60,-q.x*0.60+q.y*0.80)+w*3.2; 
        float st=fbm2(float2(a.x/11.0,a.y/1.5)+w*0.8,9,80)*0.75+fbm2(float2(a.x/4.0,a.y/0.35)+w*2.0,6,110)*0.45+0.5; float m=smoothstep(-0.10,0.40,fbm2(q/24.0+4.2,4,90)); dn=pow(saturate((st-0.44)*1.6),1.6)*m*0.50; }
      else { float2 w=float2(fbm2(q/5.0+15.0,3,61),fbm2(q/5.0-18.0,3,71)); float2 a=q+w*2.0; float cell=worl(float3(a/0.95,0.3),1024,91)*0.6+worl(float3(a/0.42,0.7),1024,92)*0.4; 
        float m=smoothstep(0.02,0.34,fbm2(q/17.0+31.5,4,95)); dn=saturate(cell*1.7-0.72+0.35*fbm2(a/0.2,4,98))*m*0.9; }
      dn*=smoothstep(0.02,0.16,d.z);
      if(dn>0.001){ float h=altOf(p); float3 up=normalize(p+float3(0,0,RG)); float3 Ts=Tsun(T,h,dot(up,sun)); float ph=hg(mu,0.72)*0.6+hg(mu,0.1)*0.4; float tau=dn*1.1; float al=1-exp(-tau/ max(0.25,d.z));
        float3 C=Ts*(ph*1.6+0.10)+ambTop*0.8; float3 tr2; float3 ins=atmo(o,d,t,sun,T,MS,tr2,0.5); L=mix(L,ins+tr2*C,al); }
    }
    // ---- volumetric cumulus ----
    float ta=hitSphere(o,d,CB).y, tb=hitSphere(o,d,CT).y; tb=min(tb,75.0);
    if(ta<tb){
      float t=ta; float thr=1; float3 C=0; float tw=0,wt=0; float fine=mix(0.018,0.05,saturate(ta/25.0)); float coarse=fine*5.0; 
      t+=coarse*jit; int miss=0; bool in=false; float ph[7]; { float gg=0.80; float w=1; for(int n=0;n<7;n++){ ph[n]=(hg(mu,gg)*0.62+hg(mu,-0.25*gg-0.05)*0.38)*w; gg*=0.62; w*=0.62; } }
      for(int i=0;i<1400&&t<tb&&thr>0.004;i++){
        float3 p=o+d*t; float h=altOf(p); 
        if(!in){ if(cloudD(c,p,h,false)>0){ in=true; miss=0; t-=coarse; t=max(t,ta)+fine*rnd(s); continue;} t+=coarse*(1.0+t*0.012); continue; }
        float st=fine*(1.0+t*0.02); float dn=cloudD(c,p,h,true);
        if(dn>0){ miss=0;
          float sig=dn*46.0; // per km
          float tau=0; float ls=0.035; float tp=ls*rnd(s); float3 ld=sun; 
          for(int j=0;j<12;j++){ float3 lp=p+ld*(tp+ls*0.5); float lh=altOf(lp); tau+=cloudD(c,lp,lh,j<6)*46.0*ls; tp+=ls; ls*=1.45; }
          float3 up=normalize(p+float3(0,0,RG)); float3 Ts=Tsun(T,h,dot(up,sun));
          float ss=0; float a=1; for(int n=0;n<7;n++){ ss+=ph[n]*exp(-a*tau); a*=0.48; }
          float hf=saturate((h-CB)/(CT-CB)); 
          float3 Lc=Ts*ss*1.55+(mix(ambBot,ambTop,saturate(0.25+hf*1.1)))*(0.30+0.35*exp(-dn*2.0));
          float e=exp(-sig*st); float w=thr*(1-e); C+=w*Lc; tw+=w*t; wt+=w; thr*=e;
        } else { miss++; if(miss>7){ in=false; } }
        t+=st;
      }
      if(wt>1e-4){ float tc=tw/wt; float3 tr2; float3 ins=atmo(o,d,tc,sun,T,MS,tr2,0.5); float al=1-thr; L=L*thr+ins*al+tr2*C; }
    }
    acc+=L;
  }
  out.write(float4(acc/float(u.spp)*20.0,1),g); // solar irradiance scale = 20
}
kernel void k_sun(texture2d<float> T [[texture(0)]], constant U&u [[buffer(0)]], device float4*o [[buffer(1)]]){ o[0]=float4(Tsun(T,0.005,u.sun.z)*20.0,0); }
