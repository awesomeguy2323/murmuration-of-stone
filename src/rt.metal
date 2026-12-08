#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Vtx { packed_float3 p; packed_float3 n; uint c; uint uv; };
struct Inst { float4 r0,r1,r2; uint vOff,iOff,mat,flags; float4 params; float4 sc; }; // sc.xyz scale, sc.w seed
struct Puff { float4 pr; float4 q; }; // pos,radius ; density, albedo rgb
struct Uni {
  float4 c0p,c0r,c0u,c0f, c1p,c1r,c1u,c1f;   // camera at shutter open/close
  float4 sunDir, sunE;                       // w: cos radius
  float4 amb;                                // mean sky radiance, w: fog density scale
  float4 misc;                               // tanHalfX, tanHalfY, lensRadius, focusDist
  float4 misc2;                              // time, slice0, slice1 (0..1), elMin
  float4 rip;                                // ripple centre xy, size, amp
  uint4 dim;                                 // W,H,frame,sampleBase
  uint4 cfg;                                 // spp, pano, nPuff, flags
  float4 skyP;                               // elMin, elMax, fogH, mist
};
#define PI M_PI_F
// ---------------------------------------------------------------- rng
inline uint hsh(uint x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x; }
inline uint hc(uint a,uint b){ return hsh(a^(b*0x9e3779b9u+0x7f4a7c15u+(a<<6)+(a>>2))); }
inline uint lk(uint x,uint s){ x+=s; x^=x*0x6c50b47cu; x^=x*0xb82f1e52u; x^=x*0xc7afe638u; x^=x*0x8d22f6e6u; return x; }
inline uint nus(uint x,uint s){ return reverse_bits(lk(reverse_bits(x),s)); }
inline uint sob1(uint i){ uint r=0; for(uint v=1u<<31;i;i>>=1,v^=v>>1) if(i&1) r^=v; return r; }
struct Rng { uint idx, seed, d; };
inline float2 r2(thread Rng&g){ uint s=hc(g.seed,g.d++); uint i=nus(g.idx,s); uint x=nus(reverse_bits(i),hc(s,1u)), y=nus(sob1(i),hc(s,2u)); return min(float2(x,y)*2.3283064365386963e-10f,float2(0.99999994f)); }
inline float r1(thread Rng&g){ return r2(g).x; }
// ---------------------------------------------------------------- noise
inline uint3 h3(uint3 x){ x=x*1664525u+1013904223u; x.x+=x.y*x.z; x.y+=x.z*x.x; x.z+=x.x*x.y; x^=x>>16u; x.x+=x.y*x.z; x.y+=x.z*x.x; x.z+=x.x*x.y; return x; }
inline float3 hf3(int3 c){ return float3(h3(uint3(c))>>8u)*(1.0/16777216.0); }
inline uint hfin(uint h){ h^=h>>15; h*=0x85ebca6bu; h^=h>>13; h*=0xc2b2ae35u; h^=h>>16; return h; }
inline float gdot(uint h,float3 f){ uint k=h&15u; float u=k<8u?f.x:f.y; float v=k<4u?f.y:((k==12u||k==14u)?f.x:f.z); return (((k&1u)?-u:u)+((k&2u)?-v:v))*0.7071; }
inline float gn(float3 p){ float3 fl=floor(p); int3 i=int3(fl); float3 f=p-fl; float3 u=f*f*f*(f*(f*6-15)+10);
  uint3 q=uint3(i)*uint3(0x8da6b343u,0xd8163841u,0xcb1ab31fu); uint3 r=q+uint3(0x8da6b343u,0xd8163841u,0xcb1ab31fu);
  float a=gdot(hfin(q.x^q.y^q.z),f), b=gdot(hfin(r.x^q.y^q.z),f-float3(1,0,0)), c=gdot(hfin(q.x^r.y^q.z),f-float3(0,1,0)), d=gdot(hfin(r.x^r.y^q.z),f-float3(1,1,0));
  float e=gdot(hfin(q.x^q.y^r.z),f-float3(0,0,1)), g=gdot(hfin(r.x^q.y^r.z),f-float3(1,0,1)), h=gdot(hfin(q.x^r.y^r.z),f-float3(0,1,1)), k=gdot(hfin(r.x^r.y^r.z),f-float3(1,1,1));
  return mix(mix(mix(a,b,u.x),mix(c,d,u.x),u.y),mix(mix(e,g,u.x),mix(h,k,u.x),u.y),u.z); }
inline float fbm(float3 p,int o){ float a=0.5,r=0; for(int i=0;i<o;i++){ r+=a*gn(p); p=p*2.03+float3(17.1,3.7,9.2); p=float3(p.x*0.8-p.y*0.6,p.x*0.6+p.y*0.8,p.z); a*=0.5; } return r; }
inline float ridged(float3 p,int o){ float a=0.5,r=0,w=1; for(int i=0;i<o;i++){ float n=1-abs(gn(p))*2.0; n*=n*w; w=saturate(n*1.5); r+=a*n; p=p*2.07+float3(5.1,13.7,1.2); p=float3(p.x,p.y*0.8-p.z*0.6,p.y*0.6+p.z*0.8); a*=0.5; } return r; }
inline float2 wor(float3 p){ float3 fl=floor(p); int3 i=int3(fl); float3 f=p-fl; float m=9,m2=9; uint3 q0=uint3(i-1)*uint3(0x8da6b343u,0xd8163841u,0xcb1ab31fu); uint3 q=q0;
  for(int z=-1;z<=1;z++){ q.y=q0.y; for(int y=-1;y<=1;y++){ q.x=q0.x; for(int x=-1;x<=1;x++){ uint h=hfin(q.x^q.y^q.z); float3 r=float3(x,y,z)+float3(h&1023u,(h>>10)&1023u,(h>>20)&1023u)*(1.0/1023.0)-f; float d=dot(r,r); if(d<m){m2=m;m=d;} else if(d<m2) m2=d; q.x+=0x8da6b343u; } q.y+=0xd8163841u; } q.z+=0xcb1ab31fu; }
  return sqrt(float2(m,m2)); }
inline float hval(uint3 q){ return float(hfin(q.x^q.y^q.z)&65535u)*(1.0/65535.0)-0.5; }
inline float lin(float3 p){ float3 w=float3(sin(p.y*1.7+p.z*0.6),sin(p.z*1.9+p.x*0.7),sin(p.x*1.6+p.y*0.5))*0.22; p+=w; p=float3(p.x*0.80-p.y*0.60,p.x*0.48+p.y*0.64-p.z*0.60,p.x*0.36+p.y*0.48+p.z*0.80);
  p+=(p.x+p.y+p.z)/3.0; float3 fl=floor(p),f=p-fl; const uint3 K=uint3(0x8da6b343u,0xd8163841u,0xcb1ab31fu); uint3 q=uint3(int3(fl))*K, r=q+K; uint3 a,b; float fa,fb,fc;
  if(f.x>=f.y){ if(f.y>=f.z){ a=uint3(r.x,q.y,q.z);b=uint3(r.x,r.y,q.z);fa=f.x;fb=f.y;fc=f.z; } else if(f.x>=f.z){ a=uint3(r.x,q.y,q.z);b=uint3(r.x,q.y,r.z);fa=f.x;fb=f.z;fc=f.y; } else { a=uint3(q.x,q.y,r.z);b=uint3(r.x,q.y,r.z);fa=f.z;fb=f.x;fc=f.y; } }
  else { if(f.y<f.z){ a=uint3(q.x,q.y,r.z);b=uint3(q.x,r.y,r.z);fa=f.z;fb=f.y;fc=f.x; } else if(f.x<f.z){ a=uint3(q.x,r.y,q.z);b=uint3(q.x,r.y,r.z);fa=f.y;fb=f.z;fc=f.x; } else { a=uint3(q.x,r.y,q.z);b=uint3(r.x,r.y,q.z);fa=f.y;fb=f.x;fc=f.z; } }
  return (1-fa)*hval(q)+(fa-fb)*hval(a)+(fb-fc)*hval(b)+fc*hval(r); }
inline float3 facet(float3 p){ // x: height made of blended fracture planes, y: distance to nearest joint, z: block id
  float3 fl=floor(p); int3 i=int3(fl); float3 f=p-fl; float m=9,m2=9,sw=1e-6,sh=0; uint hm=0; uint3 q0=uint3(i-1)*uint3(0x8da6b343u,0xd8163841u,0xcb1ab31fu); uint3 q=q0;
  for(int z=-1;z<=1;z++){ q.y=q0.y; for(int y=-1;y<=1;y++){ q.x=q0.x; for(int x=-1;x<=1;x++){ uint h=hfin(q.x^q.y^q.z); float3 r=float3(x,y,z)+float3(h&1023u,(h>>10)&1023u,(h>>20)&1023u)*(1.0/1023.0)-f; float d=dot(r,r); if(d<m){m2=m;m=d;hm=h;} else if(d<m2) m2=d;
    if(d<1.1){ uint k=h*0x9E3779B1u; k^=k>>15; float3 g=float3(k&1023u,(k>>10)&1023u,(k>>20)&1023u)*(2.0/1023.0)-1.0; float w=exp(-15.0*d); sw+=w; sh-=w*dot(g,r); }
    q.x+=0x8da6b343u; } q.y+=0xd8163841u; } q.z+=0xcb1ab31fu; }
  return float3(sh/sw,sqrt(m2)-sqrt(m),float((hm*0x9E3779B1u)>>22)*(1.0/1023.0)); }
inline float sst(float a,float b,float x){ return smoothstep(a,b,x); }

constexpr sampler sky_s(filter::linear,s_address::repeat,t_address::clamp_to_edge);
constexpr sampler rep_s(filter::linear,address::repeat);
constexpr sampler cl_s(filter::linear,address::clamp_to_zero);

struct Ctx {
  constant Uni&u; device const Vtx*V; device const uint*I; device const Inst*G; device const Puff*P;
  instance_acceleration_structure as; texture2d<float> sky; texture2d<float> skyB; texture2d_array<float> waves; texture2d<float> rip;
};
inline float3 envTex(texture2d<float> t,constant Uni&u,float3 d){ float az=atan2(d.x,d.y)/(2*PI); az-=floor(az); float el=asin(clamp(d.z,-1.0,1.0)); float v=(u.skyP.y-el)/(u.skyP.y-u.skyP.x); return t.sample(sky_s,float2(az,v),level(0)).rgb; }
inline float3 env(thread Ctx&c,float3 d,bool sharp){ d.z=max(d.z,0.002); d=normalize(d); return sharp?envTex(c.sky,c.u,d):envTex(c.skyB,c.u,d); }

// ---------------------------------------------------------------- water
inline float2 slopes(thread Ctx&c,float2 p){
  float t=c.u.misc2.x; float r=length(p);
  float2 s0=c.waves.sample(rep_s,p/97.0,0,level(0)).xy;
  float2 p1=float2(p.x*0.809-p.y*0.588,p.x*0.588+p.y*0.809);
  float2 a1=c.waves.sample(rep_s,p1/23.0,1,level(0)).xy; float2 s1=float2(a1.x*0.809+a1.y*0.588,-a1.x*0.588+a1.y*0.809);
  float2 s2=c.waves.sample(rep_s,p/5.3+0.3,2,level(0)).xy;
  // cat's-paws: wandering patches of breeze
  float g=fbm(float3(p/130.0+float2(t*0.010,t*0.02),3.1),4); float g2=fbm(float3(p.x/34.0,p.y/90.0+t*0.05,9.7),3);
  float m=sst(-0.16,0.26,g+0.45*g2); float calm=mix(0.30,1.25,m);
  float2 s=s0*mix(0.75,1.1,m)+s1*calm+s2*calm*calm*mix(1.0,0.75,sst(40.0,300.0,r));
  // interactive ripples
  float2 q=(p-c.u.rip.xy)/c.u.rip.z+0.5;
  if(all(q>0.004)&&all(q<0.996)){ float e=1.0/c.rip.get_width(); float hx=c.rip.sample(cl_s,q+float2(e,0),level(0)).x-c.rip.sample(cl_s,q-float2(e,0),level(0)).x; float hy=c.rip.sample(cl_s,q+float2(0,e),level(0)).x-c.rip.sample(cl_s,q-float2(0,e),level(0)).x; 
    float2 ed=min(q,1-q); float fade=sst(0.004,0.05,min(ed.x,ed.y)); s+=float2(hx,hy)/(2*e*c.u.rip.z)*c.u.rip.w*fade; }
  return s;
}
inline float fresW(float ci){ ci=abs(ci); float g=sqrt(1.333*1.333-1+ci*ci); float a=(g-ci)/(g+ci), b=(ci*(g+ci)-1)/(ci*(g-ci)+1); return 0.5*a*a*(1+b*b); }
// focusing pattern of light refracted/reflected by waves (mean ~1)
inline float caustic(float2 p,float t,float sharp){
  float2 w=0.35*float2(gn(float3(p*0.55,t*0.35)),gn(float3(p*0.55+31.0,t*0.35)));
  p+=w*1.6; float v=0,a=1; 
  for(int i=0;i<2;i++){ float n=gn(float3(p*(0.85+0.75*i)+i*13.0,t*(0.55+0.3*i))); float r=1-abs(n)*2.6; v+=a*pow(saturate(r),mix(1.5,7.0,sharp)); a*=0.75; }
  float mean=mix(0.80,0.36,sharp); return mix(1.0, v/mean, 0.9);
}
constant float3 WA=float3(0.36,0.072,0.066);   // absorption 1/m
constant float3 WS=float3(0.030,0.040,0.044);  // milky calcite scatter

// ---------------------------------------------------------------- fog
inline float hgp(float c,float g){ float g2=g*g; return (1-g2)/(4*PI*pow(max(1e-4,1+g2-2*g*c),1.5)); }
inline float mistD(thread Ctx&c,float3 p){ if(p.z>48) return 0; float r=length(p.xy); float k=c.u.skyP.w*exp(-max(p.z,0.0)/11.0)*sst(120.0,420.0,r)*sst(6000.0,1800.0,r); if(k<2e-6) return 0; float t=c.u.misc2.x; float n=fbm(float3(p.xy/85.0+float2(t*0.04,-t*0.03),p.z/30.0),2); return k*sst(0.0,0.30,n+0.06); }
inline bool shadowed(thread Ctx&c,float3 o,float3 d,float mx,uint mask);

inline float3 sunCone(constant Uni&u,float2 x,float rad){ float3 w=u.sunDir.xyz; float3 a=normalize(cross(float3(0,0,1),w)), b=cross(w,a); float r=rad*sqrt(x.x),ph=2*PI*x.y; return normalize(w+a*(r*cos(ph))+b*(r*sin(ph))); }

inline float3 fog(thread Ctx&c,float3 o,float3 d,float tEnd,thread Rng&g,thread float3&T,bool full){
  float tm=min(tEnd,26000.0); float mu=dot(d,c.u.sunDir.xyz); float fd=c.u.amb.w, H=c.u.skyP.z;
  float phs=hgp(mu,0.83)*0.42+hgp(mu,0.45)*0.40+hgp(mu,-0.15)*0.18; float phr=3.0/(16*PI)*(1+mu*mu);
  const int K=full?7:3; float3 tr=1,A=0; float wsum=0; float3 pick=0; float pt=-1; float3 Wsel=0; float ur=r1(g); float jit=r1(g);
  for(int i=0;i<K;i++){ float a=float(i)/K,b=float(i+1)/K; float t0=tm*a*a,t1=tm*b*b; float t=mix(t0,t1,jit); float dt=t1-t0; float3 p=o+d*t;
    float dens=fd*exp(-max(p.z,0.0)/H); float ray=0.0000085*exp(-max(p.z,0.0)/7000.0); float m=full?mistD(c,p):0.0;
    float3 sg=float3(dens+m)+ray*float3(0.55,1.25,2.9); float3 e=exp(-sg*dt); float3 w=tr*(1-e);
    float wl=w.g; float fr=(dens+m)/(sg.g);
    float3 J=c.u.amb.xyz*(1.0+0.25*sst(0.0,1.0,fr));
    A+=w*J*0.93;
    wsum+=wl; if(wl>0&&ur<wl/wsum){ ur=ur*wsum/wl; pt=t; Wsel=w/wl*(fr*phs+(1-fr)*phr);} else if(wl>0){ ur=(ur-wl/wsum)/(1-wl/wsum);} tr*=e; }
  if(pt>=0&&wsum>1e-6){ float vis=1; float3 p=o+d*pt; if(full&&pt<6000) vis=shadowed(c,p,c.u.sunDir.xyz,6000,1u|4u)?0.0:1.0; A+=Wsel*wsum*vis*c.u.sunE.xyz*0.95; }
  // analytic gaussian puffs (spray, dust, mist)
  if(full&&c.u.cfg.z>0){ float ts=0,pk=-1; float3 col=0; float uu=r1(g);
    for(uint i=0;i<c.u.cfg.z;i++){ float4 pr=c.P[i].pr; float4 q=c.P[i].q; float3 oc=pr.xyz-o; float tb=dot(oc,d); float s=pr.w; if(tb<-3*s||tb-3*s>tm) continue; float d2=dot(oc,oc)-tb*tb; if(d2>9*s*s) continue;
      float x1=(tm-tb)/s, x0=(-tb)/s; float cdf=1/(1+exp(-1.7*x1))-1/(1+exp(-1.7*x0)); float tau=q.x*s*2.5066*exp(-0.5*d2/(s*s))*cdf; if(tau<1e-4) continue; 
      ts+=tau; if(uu<tau/ts){ uu=uu*ts/tau; pk=max(0.05,min(tb+s*(r1(g)-0.5),tm)); col=q.yzw; } else uu=(uu-tau/ts)/(1-tau/ts); }
    if(ts>0){ float e=exp(-ts); float3 p=o+d*pk; float vis=shadowed(c,p,c.u.sunDir.xyz,3000,1u|4u)?0.0:1.0; float ph=hgp(mu,0.6)*0.55+0.45/(4*PI)*1.6; A=A*(0.5+0.5*e)+(1-e)*col*(vis*c.u.sunE.xyz*ph*1.4+c.u.amb.xyz*1.1); tr*=e; } }
  T=tr; return A;
}

// ---------------------------------------------------------------- materials
struct Surf { float3 alb; float rough; float3 f0; float3 N; float3 tr; float3 em; float alpha; float wet; };
enum { M_STONE=0,M_GOLD=1,M_QUARRY=2,M_MOUNT=3,M_BED=4,M_SILK=5,M_CLOTH=6,M_WOOD=7,M_LEAF=8,M_BIRD=9,M_DROP=10,M_FALL=11,M_PAVE=12,M_MATTE=13,M_BRONZE=14,M_FLUFF=15,M_LAMP=16,M_GRASS=17,M_SOIL=18 };


struct Face { int ax; float m; float2 uv; float k; };
inline Face faceOf(float3 nl,float3 p,float seed){ float3 an=abs(nl); Face f; f.ax=an.x>an.y?(an.x>an.z?0:2):(an.y>an.z?1:2); float sg=nl[f.ax]>0?1.0:0.0; f.m=fract(sin(float(f.ax)*12.9898+sg*4.137+seed*78.233)*43758.5453); f.k=fract(f.m*17.31); f.uv=f.ax==0?p.yz:(f.ax==1?p.xz:p.xy); if(f.k>0.5) f.uv=f.uv.yx; return f; }
inline float stoneH(float3 p,float seed,float chip,Face fc,float px){ // height (m) for bump
  float3 q=p+seed*37.0; float m=fc.m; float h=0.020*fbm(q*1.5,3);
  float split=sst(0.34,0.38,m)*sst(0.64,0.60,m), drill=sst(0.64,0.68,m)*sst(0.84,0.80,m), sawn=sst(0.34,0.30,m), nat=sst(0.80,0.84,m);
  split=max(split,chip); float A=0.15*sawn+1.0*split+0.55*drill+0.5*nat; if(chip>0.5) A=1.0;
  if(A>0.25){ float3 wq=q*float3(1.0,1.0,1.25)+0.12*gn(q*1.3); h+=A*(0.170*lin(wq*1.3)+0.075*lin(wq*3.4+7.0)+0.030*lin(wq*8.7+3.0)+(px<0.03?0.0110*lin(wq*23.0):0.0)+0.018*fbm(q*6.5,4)); } else h+=A*0.04*fbm(q*5.0,4);
  if(px<0.03){ h+=(0.35+0.65*A)*0.0075*fbm(q*27.0,3); }
  if(px<0.006){ h+=(0.5+0.5*A)*0.0022*fbm(q*95.0,3); }
  if(chip<0.5){
    if(sawn>0&&px<0.02){ float w=fc.uv.x*95.0+3.0*gn(q*1.1); h+=0.0011*sawn*sin(w)*(0.5+gn(float3(fc.uv.x*30.0,fc.uv.y*0.7,seed*9.0))); h+=0.0035*sawn*sst(0.2,0.5,gn(float3(fc.uv.x*9.0,fc.uv.y*0.15,seed*5.0))); }
    if(drill>0){ float g=fc.uv.x/0.21+0.06*gn(float3(fc.uv*1.2,seed)); float d=abs(fract(g)-0.5)*2; float run=sst(-0.2,0.05,gn(float3(floor(g)*3.1,fc.uv.y*0.6,seed*7.0))+0.12); h-=drill*run*0.055*sqrt(saturate(1-(d*d)/(0.30*0.30))); }
  }
  if(nat>0||sawn>0){ float2 w=wor(q*float3(15.0,15.0,24.0)); float reg=sst(-0.02,0.22,fbm(q*1.1+5.0,2)); h-=0.012*(0.5*sawn+nat)*reg*sst(0.36,0.08,w.x); if(px<0.01){ float2 w2=wor(q*47.0); h-=0.004*reg*sst(0.36,0.1,w2.x); } }
  if(fract(seed*23.7)<0.16){ float2 cw=wor(float3(q.x*0.30,q.y*0.30,q.z*0.30)+0.10*float3(gn(q*2.1),gn(q*2.1+4.0),gn(q*2.1+8.0))); h-=0.018*sst(0.012,0.0,cw.y-cw.x)*sst(0.12,0.30,gn(q*0.5+3.0)); }
  return h;
}
inline float quarryH(float3 p,float cut,float steep,float px){
  float h=0;
  if(cut>0.02){ 
    float z=p.z; float w=0.25*gn(float3(p.xy*0.06,z*0.02)); float on=sst(-0.10,0.25,gn(float3(p.xy*0.035,z*0.09)));
    float ln=abs(fract(z/0.93+w)-0.5)*2; h-=cut*steep*0.030*on*sst(0.10,0.0,ln);
    float b=z/3.1+0.015*gn(float3(p.xy*0.1,1)); float ln2=abs(fract(b)-0.5)*2; h-=cut*steep*0.14*sst(0.04,0.0,ln2)*sst(-0.25,0.1,gn(float3(p.xy*0.03,floor(b)*3.7)));
    float bx=(p.x*0.35+p.y*0.94)/8.1+0.37*floor(b); float vx=abs(fract(bx)-0.5)*2; h-=cut*steep*0.14*sst(0.016,0.0,vx)*sst(-0.2,0.15,gn(float3(floor(bx)*5.1,floor(b)*3.3,2.0)));
    float dr=abs(fract((p.x*0.35+p.y*0.94)/0.46)-0.5)*2; float dm=sst(0.26,0.34,gn(float3(p.xy*0.07+9.0,floor(b)*1.9)))*sst(-0.15,0.15,gn(p*float3(0.9,0.9,0.35))); if(px<0.5) h-=cut*steep*0.07*dm*sqrt(saturate(1-dr*dr/0.12));
    h+=cut*(0.10*fbm(p*0.5,4)+0.26*lin(p*float3(0.7,0.7,0.45))*sst(0.0,0.3,gn(p*0.07+4.0))+0.02*fbm(p*4.0,3));
  }
  float nat=1-cut; if(nat>0.02){ float3 w=p+1.6*float3(gn(p*0.16),gn(p*0.16+7.0),gn(p*0.16+19.0)); float3 q=w*float3(1.0,1.0,1.55); 
    h+=nat*0.55*fbm(p*0.20,4); float jm=sst(0.10,0.34,gn(p*0.13+3.0)+0.10); if(jm>0.01){ float2 a=wor(q*0.155); h-=nat*0.30*jm*sst(0.045,0.0,a.y-a.x); }
    h+=nat*(3.0*lin(q*0.135)+1.15*lin(q*0.40+11.0)+0.42*lin(q*1.15+5.0));
    float bed=abs(fract(w.z/1.35+0.35*gn(p*0.10))-0.5)*2; h-=nat*0.16*sst(0.16,0.0,bed)*sst(-0.2,0.25,gn(float3(p.xy*0.08,floor(w.z/1.35)*3.3)));
    if(px<0.22){ h+=nat*0.150*lin(q*3.3+2.0); }
    if(px<0.09){ h+=nat*(0.052*lin(q*9.1)+0.034*fbm(p*7.0,4)); }
    if(px<0.03) h+=nat*(0.0160*lin(q*25.0)+0.0075*fbm(p*38.0,3)); }
  return h;
}
inline void grad4(thread float3*o){ o[0]=float3(1,-1,-1);o[1]=float3(-1,-1,1);o[2]=float3(-1,1,-1);o[3]=float3(1,1,1); }

inline float3 hue(float s){ // measured-ish limestone / marble reflectances
  float a=fract(s*7.13), b=fract(s*13.7);
  float3 c=mix(float3(0.585,0.555,0.500),float3(0.690,0.670,0.630),b);
  if(a<0.16) c=mix(float3(0.560,0.500,0.415),float3(0.610,0.560,0.480),b);
  else if(a<0.34) c=mix(float3(0.440,0.435,0.425),float3(0.540,0.530,0.515),b);
  else if(a<0.38) c=float3(0.530,0.455,0.395);
  return c;
}

inline Surf shade(thread Ctx&c,device const Inst&in,float3 P,float3 Pl,float3 N,float3 Ng,float3 rd,float4 vc,float2 uv,float dist,bool full,float3x3 M3){
  Surf s; s.alb=float3(0.6); s.rough=0.75; s.f0=float3(0.04); s.N=N; s.tr=float3(0); s.em=float3(0); s.alpha=1; s.wet=0; float seed=in.sc.w; float t=c.u.misc2.x;
  float px=dist*(c.u.cfg.y==1u?0.0014:2.0*c.u.misc.x/float(c.u.dim.x)); // pixel footprint (m)
  if(!full){
    if(in.mat==M_STONE||in.mat==M_PAVE){ float3 b=in.params.z>0.5?float3(0.75,0.69,0.60):hue(seed); s.alb=b*mix(0.86,0.62,in.params.x)*mix(1.0,0.55,in.params.y); return s; }
    if(in.mat==M_QUARRY){ float flat=sst(0.55,0.85,N.z); float3 b=mix(float3(0.42,0.385,0.33),float3(0.66,0.60,0.50),vc.x); s.alb=mix(b,float3(0.16,0.15,0.06),flat*(1-vc.x)*0.8); return s; }
    if(in.mat==M_MOUNT){ s.alb=P.z<420?float3(0.05,0.065,0.028):(P.z<850?float3(0.22,0.20,0.14):float3(0.55,0.55,0.55)); return s; }
    if(in.mat==M_BED||in.mat==M_SOIL){ s.alb=float3(0.28,0.23,0.15); return s; }
    if(in.mat==M_WOOD){ s.alb=float3(0.28,0.17,0.10)*in.params.xyz; return s; }
    if(in.mat==M_CLOTH){ s.alb=in.params.xyz; s.tr=s.alb*in.params.w; return s; }
    if(in.mat==M_SILK){ s.alb=in.params.xyz*0.55; s.tr=in.params.xyz*0.42; return s; }
  }
  switch(in.mat){
  case M_STONE: case M_PAVE: case M_GOLD: {
    float chip=vc.x; float3 q=Pl+seed*37.0; float old=in.params.x; float wet=in.params.y; float3 nl=float3(dot(N,M3[0]),dot(N,M3[1]),dot(N,M3[2])); Face fc=faceOf(nl,Pl,seed); if(in.mat==M_PAVE&&nl.z>0.6) fc.m=0.12+0.75*step(0.45,fract(seed*5.1));
    float3 base=in.params.z>0.5?mix(float3(0.700,0.680,0.640),float3(0.620,0.570,0.490),fract(seed*7.13)*0.6):hue(seed); float n1=fbm(q*0.9,full?4:2); float n2=full?fbm(q*5.5,4):0.0; float n3=full&&px<0.02?fbm(q*34.0,3):0.0;
    base*=1.0+0.40*n1+0.26*n2+0.22*n3;
    float wf=fract(fc.m*7.7); base*=mix(float3(1.06),float3(0.74,0.73,0.71),wf*wf*(0.45+0.55*old)); base=mix(base,base*float3(0.98,0.88,0.75),sst(0.12,0.42,fbm(q*0.42+31.0,3)+0.18*(fc.k-0.5))*0.6);
    float bed=gn(float3(q.xy*0.5,q.z*5.0)); base=mix(base,base*float3(0.88,0.82,0.74),sst(0.0,0.5,bed)*0.55);
    if(fract(seed*3.77)<0.22&&full){ float3 w=q*0.75+0.9*float3(gn(q*0.9),gn(q*0.9+7.0),gn(q*0.9+19.0)); float v=1-abs(gn(w))*2.0; v=pow(saturate(v),30.0); float v2=pow(saturate(1-abs(gn(w*2.3+4.0))*2.0),34.0)*0.5; base=mix(base,base*float3(0.62,0.63,0.66),saturate(v+v2)*0.75*sst(-0.1,0.25,gn(q*0.6+13.0)+0.35*n2)); }
    base=mix(base,base*1.12+0.025,chip*0.8);
    float hC=0; if(full&&px<0.40){ hC=stoneH(Pl,seed,chip,fc,max(px,0.004)); float cav=sst(0.012,-0.045,hC); base*=1-0.50*cav; base*=1+0.16*sst(0.0,0.035,hC); }
    float up=N.z; float grime=sst(0.02,0.50,fbm(q*0.55+11.0,4)+0.24-0.25*chip-0.1*n2); base=mix(base,base*float3(0.58,0.555,0.52),grime*(0.22+0.50*old));
    if(old>0.01&&full){
      float3 lp=in.mat==M_PAVE?P*1.0:q; float2 lw=wor(lp*4.3+0.45*fbm(lp*7.0,3)); float l=sst(0.42,0.22,lw.x)*sst(0.0,0.28,fbm(lp*0.8+3.0,3))*(0.55+0.45*sst(-0.1,0.2,gn(lp*31.0))); float k=fract(sin(floor(lp.x*1.7)+floor(lp.y*1.3)*7.0)*91.7);
      float3 lc=k<0.35?float3(0.55,0.36,0.085):(k<0.7?float3(0.47,0.49,0.41):float3(0.16,0.16,0.145)); base=mix(base,lc*(0.8+0.6*n2+0.2),l*old*0.7*sst(-0.4,0.3,up));
      float ms=sst(0.06,0.26,fbm(lp*1.9+21.0,5)+0.25*vc.y-0.9*hC*2.0-0.10)*sst(0.10,0.70,up+0.35*vc.y); base=mix(base,float3(0.070,0.098,0.024)*(1.0+1.2*n2+1.2*n3),ms*old*0.92); s.rough=mix(s.rough,1.0,ms*old); }
    float wl=sst(1.1,0.15,P.z+0.5*fbm(P*0.8,3)); wet=max(wet*sst(-0.25,0.2,fbm(q*0.7+2.0,3)+0.12),wl); if(full) base=mix(base,base*float3(0.50,0.58,0.38),wl*sst(0.9,0.1,P.z)*0.75);
    s.alb=mix(base,base*float3(0.56,0.55,0.53),wet); s.rough=mix(mix(0.58,0.92,saturate(chip+0.4*grime)),0.15,wet); s.wet=wet;
    if(in.mat==M_GOLD){ float wear=sst(-0.04,0.20,fbm(q*1.7,5)+0.40*chip+0.18*grime-0.06); wear=saturate(wear+0.5*sst(0.25,0.5,fbm(q*9.0,3))); s.f0=mix(float3(0.83,0.60,0.27),float3(0.04),wear); s.alb=mix(float3(0.02,0.014,0.006),mix(float3(0.30,0.17,0.10),base,sst(0.3,0.9,wear)),wear); s.rough=mix(0.34+0.28*saturate(n2+0.5),0.85,wear); }
    if(full&&px<0.40){ float3 o[4]; grad4(o); float e=max(0.0025,px*0.7); float3 gr=0; float k=in.mat==M_GOLD?0.35:1.0; for(int i=0;i<4;i++) gr+=o[i]*stoneH(Pl+o[i]*e*0.577,seed,chip,fc,max(px,0.004)); gr*=0.75/(e*0.577)*0.5774; gr=M3*gr; gr-=N*dot(gr,N); float gl=length(gr); gr*=min(1.0,1.6/max(gl,1e-4)); s.N=normalize(N-gr*k*(1-0.35*wet)*sst(0.24,0.07,px)); }
  } break;
  case M_QUARRY: {
    float cut=vc.x, veg=vc.y; { float3 g=dot(Ng,N)<0?-Ng:Ng; N=normalize(mix(N,g,mix(0.45,1.0,sst(0.2,0.8,cut)))); s.N=N; } float steep=sst(0.75,0.35,abs(N.z));
    float b_=P.z/3.1, bx=(P.x*0.35+P.y*0.94)/8.1+0.37*floor(b_); float tone=fbm(P*0.018,3); float cell=fract(sin(floor(b_)*12.9+floor(bx)*78.2)*437.5);
    float3 cc=mix(float3(0.705,0.690,0.655),float3(0.610,0.555,0.470),saturate(0.38+1.8*tone)); cc*=0.80+0.22*cell*steep+0.30*fbm(P*0.35,full?5:2)+(full?0.18*fbm(P*2.6,4):0.0);
    float st=fbm(float3(P.x*0.42,P.y*0.42,P.z*0.020),5); float stain=sst(0.03,0.36,st+0.16*gn(P*0.02)); cc=mix(cc,cc*float3(0.33,0.30,0.265),stain*steep*0.85); float st2=fbm(float3(P.x*0.3+40.0,P.y*0.3,P.z*0.015),5); cc=mix(cc,cc*float3(0.84,0.53,0.28),sst(0.08,0.38,st2)*steep*0.7);
    float3 wn=P+1.6*float3(gn(P*0.16),gn(P*0.16+7.0),gn(P*0.16+19.0)); float3 qn=wn*float3(1.0,1.0,1.55); float l1=lin(qn*0.135),l2=lin(qn*0.40+11.0),l3=lin(qn*1.15+5.0); float3 nc=mix(float3(0.330,0.318,0.298),float3(0.560,0.540,0.500),saturate(0.5+1.5*fbm(P*0.11,4))); nc*=0.90+0.65*fbm(P*0.35,5)+(full&&px<0.3?0.40*fbm(P*2.3,4)+0.34*fbm(P*11.0,4):0.0); nc*=1+0.45*l1+0.55*l2+0.40*l3; nc=mix(nc,nc*float3(0.42,0.40,0.385),sst(0.0,0.32,fbm(float3(P.xy*0.35,P.z*0.04),5))*0.8*sst(0.9,0.5,N.z)); nc=mix(nc,nc*float3(1.05,0.86,0.66),sst(0.10,0.42,fbm(P*0.06+9.0,4))*0.6);
    float3 b=mix(nc,cc,cut); float hC=0; if(full){ hC=quarryH(P,cut,steep,px); if(cut<0.5&&px<0.22){ b*=1+0.55*lin(qn*3.3+2.0); } }
    float flat=sst(0.55,0.85,N.z); float gv=fbm(P*0.16,5)+0.25*fbm(P*1.4,3); float vm=flat*sst(0.02,0.16,gv+veg*0.5-0.12*cut-0.05); float gn2=fbm(P*0.6,4); float gn3=full&&px<0.1?fbm(P*11.0,3):0.0; float3 vcx=mix(float3(0.080,0.100,0.026),float3(0.235,0.200,0.085),saturate(0.5+1.8*gn2))*(1+1.3*gn3); float3 dust=float3(0.64,0.58,0.48)*(0.9+0.5*fbm(P*1.2,4)); b=mix(b,dust,flat*cut*0.7); b=mix(b,vcx,vm*(1-0.35*cut));
    float shr=(1-flat)*sst(0.16,0.30,fbm(P*0.10+30.0,5)+0.2*gn2+veg*0.10-0.16*cut)*sst(-0.1,0.4,N.z+0.2); b=mix(b,float3(0.055,0.075,0.024)*(1+gn2),shr*0.85);
    float wl=sst(2.0,0.2,P.z+1.2*fbm(P*0.5,4)); s.wet=wl; b=mix(b,b*float3(0.34,0.345,0.30),wl); s.alb=b; s.rough=mix(0.88,0.25,wl);
    if(full){ float3 o[4]; grad4(o); float e=max(0.010,px*0.7); float3 gr=0; for(int i=0;i<4;i++) gr+=o[i]*quarryH(P+o[i]*e*0.577,cut,steep,px); gr*=0.75/(e*0.577)*0.5774; gr-=N*dot(gr,N); gr*=mix(0.95,0.5,vm); float gl=length(gr); gr*=min(1.0,1.7/max(gl,1e-4)); s.N=normalize(N-gr); }
  } break;
  case M_MOUNT: {
    float z=P.z; float n1=fbm(P*0.0035,6); float n5=fbm(P*0.05,4); float st=fbm(float3(P.xy*0.0012,z*0.022)+0.4*n1,5);
    float gul=ridged(P*float3(0.0150,0.0150,0.0024)+0.35*n1,5), gul2=ridged(P*float3(0.052,0.052,0.010)+0.3*n5,4);
    float3 rk=mix(float3(0.170,0.166,0.162),float3(0.385,0.365,0.335),saturate(0.5+1.6*st+0.8*n1)); rk*=0.80+0.35*gul2+0.9*n5;
    rk=mix(rk,rk*float3(0.50,0.48,0.47),sst(0.02,0.30,fbm(float3(P.xy*0.020,z*0.0020),5))*0.7);
    float slope=N.z; float3 Nb=N;
    if(full){ float3 o[4]; grad4(o); float e=max(0.7,px*0.55); float3 gr=0; for(int i=0;i<4;i++){ float3 x=P+o[i]*e*0.577; gr+=o[i]*(4.2*ridged(x*float3(0.0150,0.0150,0.0024)+0.35*n1,5)+3.4*ridged(x*float3(0.052,0.052,0.010)+0.3*n5,4)+0.9*fbm(x*0.23,4)); } gr*=0.75/(e*0.577)*0.5774; gr-=N*dot(gr,N); float gl=length(gr); gr*=min(1.0,1.2/max(gl,1e-4)); Nb=normalize(N-gr*mix(0.45,0.85,sst(0.85,0.55,slope))); }
    float3 scr=float3(0.345,0.330,0.305)*(0.85+0.6*fbm(P*0.12,4)); rk=mix(rk,scr,sst(0.52,0.68,slope)*sst(0.75,0.45,gul)*0.7);
    float treeline=470.0+200.0*fbm(P*0.0016,4); float fo=sst(50.0,-70.0,z-treeline+120.0*n5)*sst(0.48,0.66,slope+0.22*fbm(P*0.006,4)); 
    float ca=0; if(fo>0.01&&full){ float2 w=wor(float3(P.xy*0.12,0.5)); ca=sst(0.85,0.1,w.x); }
    float3 grass=mix(float3(0.070,0.084,0.030),float3(0.185,0.150,0.072),saturate(0.25+sst(350.0,900.0,z)*0.6+1.4*fbm(P*0.008,5)+0.6*n5)); float gm=sst(0.50,0.72,slope+0.22*n1+0.30*n5-0.12*gul2)*sst(1150.0,520.0,z+200.0*n1); 
    float3 b=mix(rk,grass,gm*0.9);
    if(full){ float2 sh=wor(float3(P.xy*0.075,z*0.03)); float dens=sst(1000.0,380.0,z+260.0*n1); float shr=sst(0.34,0.22,sh.x)*step(fract(sin(dot(floor(P.xy*0.075),float2(12.9,78.2)))*437.5),0.15+0.75*dens)*gm; b=mix(b,float3(0.030,0.044,0.018),shr*0.85); }
    b=mix(b,float3(0.026,0.042,0.018)*(0.45+1.4*ca)*(1+0.8*n1),fo);
    float snl=830.0+300.0*fbm(P*0.0012+4.0,5); float sn=sst(-60.0,150.0,z-snl+330.0*fbm(P*0.008,5)+60.0*n5)*sst(0.42,0.56,Nb.z*0.5+slope*0.5+0.22*n5+0.10*(0.5-gul2)); b=mix(b,float3(0.84,0.865,0.91)*(0.94+0.12*n1),sn); 
    s.alb=b; s.rough=0.9; s.N=normalize(mix(Nb,N,sn*0.5)); if(fo>0.01&&full) s.N=normalize(s.N+fo*0.7*float3(gn(P*0.14),gn(P*0.14+9.0),0.0));
  } break;
  case M_BED: { float n=fbm(P*0.35,5); float3 b=mix(float3(0.56,0.53,0.45),float3(0.74,0.71,0.62),saturate(0.5+1.4*n)); b*=0.85+0.5*fbm(P*3.0,4); s.alb=b; } break;
  case M_SILK: {
    float3 col=in.params.xyz; float w=full&&px<0.02?0.06*sin(uv.x*900.0)*sin(uv.y*900.0):0.0; float fold=0.10*fbm(float3(uv*float2(3.0,9.0),seed),4); col*=1+w+fold;
    float band=vc.z; if(in.params.w>1.5){ float ee=uv.x/0.3; ee=min(ee,1-ee); band=max(sst(0.075,0.060,ee),0.7*sst(0.018,0.008,abs(ee-0.115))); col*=0.90+0.35*fbm(float3(uv.x*22.0,uv.y*0.8,seed*5.0),3); } { float er=fbm(float3(uv*float2(60.0,44.0),4.0),4)+0.6*fbm(float3(uv*float2(11.0,8.0),9.0),3); band*=sst(-0.42,0.02,er)*0.86; } col=mix(col,float3(0.66,0.52,0.27),band); if(in.params.w>0.5&&in.params.w<1.5){ float V_=uv.y/1.3; float X_=(uv.x*2-1)*(2.75+0.55*V_), Z_=-7.3*V_+3.4; float jx=0.05*gn(float3(X_*2.2,Z_*2.2,3.0))+0.018*gn(float3(X_*11.0,Z_*11.0,5.0)); float r_=length(float2(X_,Z_))+jx; float an=atan2(Z_,X_); float e_=0.022;
      float em=1-sst(0.0,e_,abs(r_-1.55)-0.15); em=max(em,1-sst(0.0,e_,abs(r_-1.03)-0.042)); float ad=abs(fract(an/(PI/6)+0.5)-0.5)*(PI/6)*r_; em=max(em,(1-sst(0.0,e_,ad+0.6*jx-0.050-0.02*(2.35-r_)))*step(1.80,r_)*step(r_,2.36+2*jx)); em=max(em,1-sst(0.030,0.034,V_)); em=max(em,sst(0.955,0.959,V_));
      float wear=fbm(float3(X_*7.0,Z_*7.0,4.0),5)+0.7*fbm(float3(X_*1.3,Z_*1.3,9.0),3)+0.05*sin(X_*150.0)*sin(Z_*150.0); em*=sst(-0.40,0.10,wear)*0.82;
      col=in.params.xyz; float pn=uv.x*10.0; float sm=abs(fract(pn)-0.5)*2; float pid=fract(sin(floor(pn+0.5)*7.1)*91.3); col*=0.90+0.17*pid; col*=1+0.36*fbm(float3(X_*0.9,Z_*0.5,7.0),5)+0.10*fbm(float3(X_*26.0,Z_*2.0,1.0),3); col=mix(col,col*float3(1.18,1.10,1.02)+0.018,sst(0.0,0.4,fbm(float3(X_*0.6,Z_*0.35,2.0),4))*0.6); col=mix(col,float3(0.60,0.49,0.27)*(0.9+0.3*wear),em);
      col=mix(col,col*float3(0.60,0.55,0.50),sst(0.08,0.42,fbm(float3(X_*1.7,Z_*0.45,3.0),5)+0.30*sst(0.75,1.0,V_))*0.65); float seam=sst(0.968,0.990,sm); float reef=max(sst(0.0055,0.002,abs(V_-0.20)),sst(0.0055,0.002,abs(V_-0.34))); col*=1-0.34*max(seam,reef);
      if(full){ float wr=fbm(float3(X_*1.1+0.5*Z_,Z_*0.35,6.0),5); float wr2=fbm(float3(X_*1.1+0.5*Z_+0.06,Z_*0.35,6.0),5); float wc=gn(float3(X_*9.0,Z_*1.2,8.0)); s.N=normalize(N+float3(1,1,0)*(wr2-wr)*2.6+0.13*float3(wc,gn(float3(X_*3.0,Z_*9.0,4.0)),0)); } } col=mix(col,float3(dot(col,float3(0.35,0.5,0.15))),0.22); s.alb=col*0.58; s.tr=col*0.34; s.rough=0.42; s.f0=float3(0.05);
    if(full&&!(in.params.w>0.5&&in.params.w<1.5)){ float hx=fbm(float3(uv*float2(26.0,5.0),seed*9.0),3); s.N=normalize(N+0.14*float3(hx,gn(float3(uv*40.0,2.0)),0)); }
  } break;
  case M_CLOTH: { float3 col=in.params.xyz*(1-0.85*vc.y); float n=fbm(Pl*float3(5,5,2.0)+seed*9.0,4); float n2=fbm(Pl*27.0,3); col*=1+0.42*n+0.34*n2; col=mix(col,col*float3(1.25,1.12,0.98)+0.012,sst(0.05,0.4,fbm(Pl*2.3+seed*5.0,4))*0.5); 
    float hem=sst(0.50,0.06,Pl.z+0.22*fbm(Pl*7.0,3)); col=mix(col,float3(0.105,0.088,0.066)*(1+n2),hem*0.62); col=mix(col,col*0.62+float3(0.030,0.024,0.014),vc.z*0.8);
    float nv=saturate(abs(dot(N,rd))); s.alb=col+(col*0.45+0.016)*pow(1-nv,3.0); s.tr=col*in.params.w; s.rough=0.92; s.f0=float3(0.015);
    if(full&&px<0.03){ float3 w2=Pl*float3(1.0,1.0,1.0); float a1=sin((w2.x+w2.y*0.3)*1150.0+6.0*n2),a2=sin(w2.z*1150.0+5.0*n); float wv=px<0.0035?1.0:0.0; s.N=normalize(N+wv*0.20*float3(a1,0.3*a1,a2)+0.30*float3(gn(Pl*17.0),gn(Pl*17.0+5.0),gn(Pl*17.0+9.0))+0.26*float3(gn(Pl*71.0),gn(Pl*71.0+5.0),gn(Pl*71.0+9.0))); s.alb*=1+wv*0.16*a1*a2; } } break;
  case M_WOOD: { float3 q=Pl*float3(1.0,14.0,14.0)+seed*9.0; float n=fbm(q,5); float gr=fbm(Pl*float3(2.0,60.0,60.0),3); float3 b=mix(float3(0.17,0.095,0.050),float3(0.40,0.25,0.14),saturate(0.5+1.3*n)); b*=1+0.5*gr; b*=in.params.xyz; float pl=abs(fract(Pl.z*5.5)-0.5)*2; b*=1-0.55*sst(0.10,0.0,pl)*in.params.w; s.alb=b; s.rough=0.42; s.N=normalize(N+0.12*float3(0,gn(q*2.0),gn(q*2.0+3.0))); } break;
  case M_LEAF: { float3 col=in.params.xyz; float v=fract(seed*17.3+vc.x*3.1); col*=0.62+0.75*v; col*=mix(0.45,1.0,vc.y); s.alb=col; s.tr=col*float3(1.1,1.25,0.6)*0.5; s.rough=0.6; } break;
  case M_GRASS:{ float3 col=mix(in.params.xyz*0.55,in.params.xyz*float3(1.25,1.15,0.9),uv.y); float k=fract(seed*31.7+vc.x*7.0); col=mix(col,float3(0.42,0.34,0.14),k*0.55*uv.y); if(vc.z>0.5) { col=in.params.w<0.5?float3(0.86,0.80,0.72):(in.params.w<1.5?float3(0.80,0.20,0.07):float3(0.85,0.55,0.08)); } s.alb=col; s.tr=col*0.6; s.rough=0.5; } break;
  case M_BIRD: { float3 col=mix(float3(0.82,0.80,0.77),float3(0.035),vc.x); col=mix(col,float3(0.75,0.30,0.05),vc.z); s.alb=col; s.tr=col*0.30*vc.y; s.rough=0.8; } break;
  case M_MATTE: s.alb=in.params.xyz; s.rough=in.params.w; break;
  case M_BRONZE: { float n=fbm(Pl*9.0+seed,4); float pa=sst(0.0,0.3,n+0.05); s.f0=mix(float3(0.72,0.45,0.22),float3(0.04),pa*0.75); s.alb=mix(float3(0.02),float3(0.14,0.25,0.20),pa*0.75); s.rough=mix(0.28,0.7,pa); } break;
  case M_FLUFF: s.alb=float3(0.75,0.70,0.60); s.tr=float3(0.95,0.85,0.65); s.rough=0.9; break;
  case M_LAMP: s.alb=float3(0.6,0.4,0.2); s.em=in.params.xyz*in.params.w; break;
  case M_SOIL: { float n=fbm(P*2.5,5); float3 b=mix(float3(0.17,0.13,0.085),float3(0.33,0.27,0.19),saturate(0.5+1.5*n)); float ms=sst(0.0,0.25,fbm(P*1.3+7.0,4)); b=mix(b,float3(0.075,0.10,0.028)*(1.0+1.3*gn(P*30.0)),ms*0.8); s.alb=b; s.rough=0.95; s.N=normalize(N+0.5*float3(gn(P*14.0),gn(P*14.0+5.0),0)); } break;
  case M_FALL: { float H_=in.params.x, y=max(uv.y*H_,0.01), x=(uv.x-0.5)*in.params.y; float ph=t-sqrt(2*y/8.6); float k=uv.y; 
    float sway=0.35*k*gn(float3(ph*0.9,y*0.02,seed*7.0)); float xs=x+sway; 
    float n1=fbm(float3(xs*1.1,ph*2.3,seed*9.0),3), n2=fbm(float3(xs*3.6+n1,ph*6.0,seed*5.0),4), n3=fbm(float3(xs*13.0,ph*15.0,seed*3.0),3);
    float ed=1-abs(uv.x*2-1); float core=sst(0.0,0.55+0.25*k,ed+0.55*n1+0.35*n2); float al=sst(-0.10-0.05*(1-k),0.34+0.22*k,n1*0.9+n2*0.95+n3*0.55+mix(0.36,0.02,sst(0.0,0.75,k)));
    s.alpha=saturate(al*core*mix(0.95,0.60,k))*sst(1.0,0.93,k); float sh=0.80+0.35*n2+0.25*n3; s.alb=float3(0.80,0.83,0.85)*saturate(sh); s.tr=float3(0.50,0.53,0.55)*saturate(sh); s.rough=0.7; s.N=normalize(N+1.1*float3(n2,n3,0.4*n1)); } break;
  default: break; }
  return s;
}

// ---------------------------------------------------------------- tracing helpers
inline bool shadowed(thread Ctx&c,float3 o,float3 d,float mx,uint mask){
  ray r; r.origin=o; r.direction=d; r.min_distance=0.001; r.max_distance=mx;
  intersector<triangle_data,instancing> it; it.accept_any_intersection(true); it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque);
  return it.intersect(r,c.as,mask).type!=intersection_type::none;
}
struct Hit { float t; bool ok; float3 P,Pl,N,Ng; float4 vc; float2 uv; uint id; float3x3 M3; };
inline Hit trace(thread Ctx&c,float3 o,float3 d,float mn,float mx,uint mask){
  ray r; r.origin=o; r.direction=d; r.min_distance=mn; r.max_distance=mx;
  intersector<triangle_data,instancing> it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque);
  auto h=it.intersect(r,c.as,mask); Hit H; H.ok=h.type!=intersection_type::none; if(!H.ok){ H.t=mx; return H; }
  H.t=h.distance; H.id=h.instance_id; device const Inst&in=c.G[H.id]; uint k=in.iOff+3*h.primitive_id; 
  device const Vtx&a=c.V[in.vOff+c.I[k]],&b=c.V[in.vOff+c.I[k+1]],&e=c.V[in.vOff+c.I[k+2]];
  float2 bc=h.triangle_barycentric_coord; float w=1-bc.x-bc.y; float3 pa=a.p,pb=b.p,pe=e.p;
  float3 pl=pa*w+pb*bc.x+pe*bc.y; float3 nl=float3(a.n)*w+float3(b.n)*bc.x+float3(e.n)*bc.y; float3 ng=cross(pb-pa,pe-pa);
  float3 c0=float3(in.r0.x,in.r1.x,in.r2.x),c1=float3(in.r0.y,in.r1.y,in.r2.y),c2=float3(in.r0.z,in.r1.z,in.r2.z);
  float3x3 cof=float3x3(cross(c1,c2),cross(c2,c0),cross(c0,c1));
  H.Ng=normalize(cof*ng); float3 Ns=cof*nl; H.N=dot(Ns,Ns)>1e-20?normalize(Ns):H.Ng;
  if(dot(H.N,H.Ng)<0&&in.mat!=M_LEAF) H.Ng=-H.Ng;
  H.P=o+d*h.distance; H.Pl=pl*in.sc.xyz; H.vc=unpack_unorm4x8_to_float(a.c)*w+unpack_unorm4x8_to_float(b.c)*bc.x+unpack_unorm4x8_to_float(e.c)*bc.y;
  H.uv=float2(as_type<half2>(a.uv))*w+float2(as_type<half2>(b.uv))*bc.x+float2(as_type<half2>(e.uv))*bc.y;
  H.M3=float3x3(c0/max(1e-6,length(c0)),c1/max(1e-6,length(c1)),c2/max(1e-6,length(c2)));
  return H;
}
inline float3 cosS(float3 n,float2 x){ float s=n.z<0?-1:1; float a=-1/(s+n.z),b=n.x*n.y*a; float3 t=float3(1+s*n.x*n.x*a,s*b,-s*n.x),bt=float3(b,s+n.y*n.y*a,-n.y); float r=sqrt(x.x),ph=2*PI*x.y; return normalize(t*(r*cos(ph))+bt*(r*sin(ph))+n*sqrt(max(0.0,1-x.x))); }
inline float3 ggxH(float3 n,float3 v,float a,float2 x){ // VNDF
  float s=n.z<0?-1:1; float aa=-1/(s+n.z),b=n.x*n.y*aa; float3 t=float3(1+s*n.x*n.x*aa,s*b,-s*n.x),bt=float3(b,s+n.y*n.y*aa,-n.y);
  float3 V=float3(dot(v,t),dot(v,bt),dot(v,n)); float3 Vh=normalize(float3(a*V.x,a*V.y,V.z)); float l=Vh.x*Vh.x+Vh.y*Vh.y; float3 T1=l>0?float3(-Vh.y,Vh.x,0)/sqrt(l):float3(1,0,0),T2=cross(Vh,T1);
  float r=sqrt(x.x),ph=2*PI*x.y,t1=r*cos(ph),t2=r*sin(ph),ss=0.5*(1+Vh.z); t2=(1-ss)*sqrt(1-t1*t1)+ss*t2; float3 Nh=T1*t1+T2*t2+Vh*sqrt(max(0.0,1-t1*t1-t2*t2)); float3 H=normalize(float3(a*Nh.x,a*Nh.y,max(0.0,Nh.z))); return t*H.x+bt*H.y+n*H.z; }
inline float G1(float c,float a){ return 2*c/(c+sqrt(a*a+(1-a*a)*c*c)); }
inline float3 schl(float3 f0,float c){ return f0+(1-f0)*pow(saturate(1-c),5.0); }
inline float3 ggxEval(float3 n,float3 v,float3 l,float a,float3 f0){ float nl=dot(n,l),nv=dot(n,v); if(nl<=0||nv<=0) return 0; float3 h=normalize(v+l); float nh=saturate(dot(n,h)); float d=nh*nh*(a*a-1)+1; float D=a*a/(PI*d*d); return schl(f0,saturate(dot(v,h)))*(D*G1(nl,a)*G1(nv,a)/(4*nv)); } // includes cos

inline float cloudSh(constant Uni&u,float3 P){ float r=length(P.xy); if(r<620) return 1; float3 q=P+u.sunDir.xyz*((2600.0-P.z)/u.sunDir.z); float n=fbm(float3(q.xy/4300.0+float2(0.35,1.9),4.4),4); float v=mix(0.10,1.0,sst(-0.02,0.15,n+0.035)); return mix(1.0,v,sst(620.0,1500.0,r)); }
struct Out { float3 L,alb,N; float z; };
inline Out radiance(thread Ctx&c,float3 ro,float3 rd,thread Rng&g){
  Out R; R.L=0; R.alb=1; R.N=0; R.z=1e5; float3 thr=1,fogT=1; bool spec=true, aov=false, uw=false; float3 sd=c.u.sunDir.xyz; float3 SE=c.u.sunE.xyz; float travelled=0;
  int alphaSkips=0; float mn=0.001;
  const int MAXD=5; int diff=0;
  for(int depth=0;depth<MAXD;depth++){
    float tp=1e9; if(!uw&&rd.z<-1e-5&&ro.z>0) tp=-ro.z/rd.z;
    float far=uw?40.0:min(tp,45000.0);
    Hit h=trace(c,ro,rd,mn,far,spec?(1u|2u|8u):(1u)); mn=0.001;
    float tE=h.ok?h.t:far; bool water=!uw&&!h.ok&&tp<45000.0;
    if(!uw&&(spec||diff<=1)){ float3 T; float3 A=fog(c,ro,rd,tE,g,T,spec); R.L+=thr*A; thr*=T; if(spec) fogT*=T; }
    if(!h.ok&&!water&&!uw){ 
      float3 e=env(c,rd,spec); if(depth==0||spec){ float cs=dot(rd,sd); float ca=cos(0.0052); if(depth==0&&cs>ca){ float ld=sqrt(saturate(1-(1-cs)/(1-ca))); e+=SE*900.0*(0.4+0.6*ld); } }
      R.L+=thr*e; if(!aov){ R.alb=1; R.N=0; aov=true; } break; }
    if(uw){
      // ---- underwater segment
      float3 ex=WA+WS; float3 Tw=exp(-ex*tE); float depthM=max(0.0,-(ro.z+rd.z*tE*0.5)); float3 Ed=(SE*sd.z*(1-fresW(sd.z))+c.u.amb.xyz*PI*0.93);
      float3 ins=WS/ex*Ed/(4*PI)*2.6*exp(-WA*min(depthM,6.0)*0.6); R.L+=thr*ins*(1-Tw); thr*=Tw;
      if(!h.ok){ if(!aov){ R.alb=float3(0.3,0.6,0.6); R.N=float3(0,0,1); } break; }
      device const Inst&in=c.G[h.id]; float3 N=faceforward(h.N,rd,h.Ng); if(dot(N,rd)>0) N=-N; Surf s=shade(c,in,h.P,h.Pl,N,h.Ng,rd,h.vc,h.uv,travelled+tE,true,h.M3); 
      if(!aov){ R.alb=mix(float3(0.5),s.alb,Tw)*fogT; R.N=s.N; aov=true; }
      float dz=max(0.02,-h.P.z); float3 lw=-refract(-sd,float3(0,0,1),1/1.333); float tl=dz/lw.z; float ca=caustic(h.P.xy+lw.xy*tl,c.u.misc2.x,sst(0.0,1.2,dz)*(1-0.55*sst(2.5,7.0,dz)));
      float3 So=h.P+h.Ng*(dot(h.Ng,rd)>0?-0.02:0.02); bool sh=shadowed(c,So,lw,tl,1u)||shadowed(c,So+lw*tl,sd,3000,1u|4u);
      float Tin=1-fresW(sd.z); float3 E=sh?float3(0):SE*(Tin*sd.z/lw.z)*saturate(dot(s.N,lw))*exp(-ex*tl)*ca;
      float3 ad=cosS(s.N,r2(g)); bool occ=shadowed(c,So,ad,2.5,1u); E+=(occ?0.15:1.0)*c.u.amb.xyz*PI*exp(-(WA+0.3*WS)*dz*1.2);
      R.L+=thr*s.alb*E/PI; break;
    }
    if(water){
      float3 P=ro+rd*tp; travelled+=tp; float2 sl=slopes(c,P.xy); 
      if(!spec){ float F=fresW(rd.z); float3 body=WS/(WA+WS)*(SE*sd.z*0.5+c.u.amb.xyz*PI)/(4*PI)*1.35; body=mix(body,float3(dot(body,float3(0.3,0.5,0.2))),0.35); R.L+=thr*(1-F)*body; thr*=F; ro=P+float3(0,0,0.002); rd=reflect(rd,normalize(float3(-sl,1))); rd.z=abs(rd.z)+1e-3; rd=normalize(rd); diff++; if(diff>2) break; continue; }
      float3 N=normalize(float3(-sl,1)); float ci=-dot(rd,N); if(ci<0.004){ N=normalize(N-rd*(0.01-ci+0.0)); ci=max(0.004,-dot(rd,N)); }
      float F=fresW(ci); 
      // sun glitter
      { float3 l=sunCone(c.u,r2(g),0.0052); float a=0.011; float3 v=ggxEval(N,-rd,l,a,float3(0.02)); if(max3(v.x,v.y,v.z)>1e-3&&l.z>0){ if(!shadowed(c,P+float3(0,0,0.01),l,6000,1u|4u)) R.L+=thr*min(v*SE,float3(260.0)); } }
      float pr=clamp(F,0.12,0.92); float u=r1(g); if(!aov&&depth==0){ R.z=tp; }
      if(u<pr){ thr*=F/pr; rd=reflect(rd,N); if(rd.z<0.0015){ rd.z=0.0015+0.2*abs(rd.z); } rd=normalize(rd); ro=P+float3(0,0,0.002); }
      else { thr*=(1-F)/(1-pr); float3 t=refract(rd,N,1/1.333); if(t.z>-0.02) t.z=-0.02; rd=normalize(t); ro=P-float3(0,0,0.001); uw=true; }
      continue;
    }
    // ---- surface
    device const Inst&in=c.G[h.id]; travelled+=h.t; float3 Ng=dot(h.Ng,rd)>0?-h.Ng:h.Ng; float3 N=dot(h.N,Ng)<0?-h.N:h.N; 
    if(dot(N,rd)>-0.01) N=normalize(N-rd*(dot(N,rd)+0.02));
    if(in.mat==M_DROP){ // cheap glassy bead
      float ci=saturate(-dot(rd,N)); float F=fresW(ci); float3 rl=reflect(rd,N), rf=refract(rd,N,1/1.333); rf=refract(rf,-float3(0,0,1)*0+normalize(rf-2*dot(rf,N)*N),1.0); rf=normalize(rd-N*0.55); float3 l=env(c,rl,false)*F+env(c,rf.z<0?float3(rf.x,rf.y,0.05):rf,false)*(1-F)*0.92; l+=ggxEval(N,-rd,sd,0.12,float3(0.04))*SE*0.8; l+=SE*pow(saturate(dot(rd,sd)),14.0)*0.10*(1-F); float a=in.params.x; R.L+=thr*l*a; thr*=(1-a); if(!aov){R.alb=0.9;R.N=N;aov=true;} if(a>0.99) break; ro=h.P; mn=0.02; depth--; if(++alphaSkips>5) break; continue; }
    Surf s=shade(c,in,h.P,h.Pl,N,Ng,rd,h.vc,h.uv,travelled,diff==0,h.M3);
    if(s.alpha<1&&r1(g)>s.alpha){ ro=h.P; mn=0.004; depth--; if(++alphaSkips>7) break; continue; }
    if(dot(s.N,rd)>-0.01) s.N=normalize(s.N-rd*(dot(s.N,rd)+0.03));
    if(!aov){ R.alb=mix(float3(1.0),saturate(s.alb+s.tr*0.7+(s.f0.r>0.2?s.f0*0.8:float3(0))),fogT); R.N=s.N; if(depth==0) R.z=h.t; aov=true; }
    R.L+=thr*s.em;
    float3 So=h.P+Ng*max(0.0015,travelled*2e-5); float3 Sb=h.P-Ng*max(0.0015,travelled*2e-5); float3 V=-rd; float a=max(0.02,s.rough*s.rough);
    // sun NEE
    { float3 l=sunCone(c.u,r2(g),0.0050); float nl=dot(s.N,l); bool thin=max3(s.tr.x,s.tr.y,s.tr.z)>0.001; float ngl=dot(Ng,l); float3 f=0; bool front=ngl>0;
      if(front&&nl>0){ f=s.alb/PI*nl+ggxEval(s.N,V,l,a,s.f0); } else if(!front&&thin) f=s.tr/PI*abs(nl);
      if(max3(f.x,f.y,f.z)>1e-5&&!shadowed(c,front?So:Sb,l,9000,1u|4u)){ float3 cc=f*SE*cloudSh(c.u,h.P)*thr; if(diff>0) cc=min(cc,float3(12.0)); R.L+=cc; } }
    // sun mirrored off the water: shimmering light from below
    if(diff==0&&h.P.z<130&&h.P.z>0.05){ float3 l=float3(sd.xy,-sd.z); float nl=dot(s.N,l); bool front=dot(Ng,l)>0; bool thin=max3(s.tr.x,s.tr.y,s.tr.z)>0.001; float3 f=0; if(front&&nl>0) f=s.alb/PI*nl; else if(!front&&thin) f=s.tr/PI*abs(nl);
      if(max3(f.x,f.y,f.z)>1e-4){ float tl=h.P.z/sd.z; float2 jit2=(r2(g)-0.5)*0.03; float3 ld=normalize(l+float3(jit2,0)); float3 o2=front?So:Sb; if(!shadowed(c,o2,ld,tl*0.995,1u)){ float3 W=h.P+l*tl; W.z=0.02; if(!shadowed(c,W,sd,4000,1u|4u)){ float F=fresW(sd.z)*0.8; float foc=caustic(W.xy*float2(1.0/(1+tl*0.05)),c.u.misc2.x,0.85*exp(-tl/40.0)); foc=mix(1.0,foc,exp(-tl*tl/(38.0*38.0))); R.L+=thr*f*SE*F*foc; } } } }
    // continue
    if(depth==MAXD-1) break;
    float3 Fv=schl(s.f0,saturate(dot(s.N,V))); if(s.rough>0.5&&s.f0.r<0.1) Fv*=1-s.rough; float pS=max3(Fv.x,Fv.y,Fv.z); float3 dA=s.alb, tA=s.tr; float lD=dot(dA,float3(0.33)), lT=dot(tA,float3(0.33)); float lS=pS; float tot=lS+(1-pS)*(lD+lT)+1e-5; float u=r1(g)*tot;
    float mxw; 
    if(u<lS){ float3 H=ggxH(s.N,V,a,r2(g)); float3 l=reflect(rd,H); if(dot(l,Ng)<=0) break; float nl=saturate(dot(s.N,l)); thr*=schl(s.f0,saturate(dot(V,H)))*G1(nl,a)*tot/lS*(s.rough>0.5&&s.f0.r<0.1?(1-s.rough):1.0); ro=So; rd=l; diff++; }
    else if(u<lS+(1-pS)*lD){ rd=cosS(s.N,r2(g)); if(dot(rd,Ng)<=0){ rd=rd-2*dot(rd,Ng)*Ng; } thr*=dA*tot/lD; ro=So; diff++; }
    else { rd=-cosS(s.N,r2(g)); if(dot(rd,Ng)>0) rd=rd-2*dot(rd,Ng)*Ng; thr*=tA*tot/lT; ro=Sb; diff++; }
    spec=false; 
    if(diff>=3) { R.L+=thr*c.u.amb.xyz*0.35; break; }
    mxw=max3(thr.x,thr.y,thr.z); if(diff>=2){ float q=saturate(mxw); if(r1(g)>q) break; thr/=max(q,1e-3); }
  }
  return R;
}

kernel void k_render(constant Uni&u [[buffer(0)]], device const Vtx*V [[buffer(1)]], device const uint*I [[buffer(2)]], device const Inst*G [[buffer(3)]], device const Puff*P [[buffer(4)]],
  instance_acceleration_structure as [[buffer(5)]], device float4*acc [[buffer(6)]], device float4*aA [[buffer(7)]], device float4*aN [[buffer(8)]],
  texture2d<float> sky [[texture(0)]], texture2d<float> skyB [[texture(1)]], texture2d_array<float> waves [[texture(2)]], texture2d<float> rip [[texture(3)]], uint2 px [[thread_position_in_grid]]){
  Ctx c{u,V,I,G,P,as,sky,skyB,waves,rip};
  uint W=u.dim.x,H=u.dim.y; uint id=px.y*W+px.x; float3 sL=0,sA=0,sN=0; float sZ=0,sW=0;
  for(uint k=0;k<u.cfg.x;k++){
    Rng g; g.idx=u.dim.w+k; g.seed=hc(hc(px.x,px.y*7919u),u.dim.z); g.d=0;
    float2 j=r2(g); float2 f=float2(j.x<0.5?sqrt(2*j.x)-1:1-sqrt(2-2*j.x), j.y<0.5?sqrt(2*j.y)-1:1-sqrt(2-2*j.y))*0.82; // tent
    float2 q=(float2(px)+0.5+f)/float2(W,H); float3 ro,rd;
    float tt=mix(u.misc2.y,u.misc2.z,r1(g)); tt=tt*u.misc2.w+(1-u.misc2.w)*(float(px.y)+0.5)/float(H);
    if(u.cfg.y==1){ float az=(q.x-0.0)*2*PI, el=(0.5-q.y)*(u.misc.x); ro=u.c0p.xyz; rd=float3(sin(az)*cos(el),cos(az)*cos(el),sin(el)); }
    else { float3 cp=mix(u.c0p.xyz,u.c1p.xyz,tt), cr=normalize(mix(u.c0r.xyz,u.c1r.xyz,tt)), cf=normalize(mix(u.c0f.xyz,u.c1f.xyz,tt)); cr=normalize(cr-cf*dot(cr,cf)); float3 cu=cross(cr,cf);
      float2 s=float2(q.x*2-1,1-q.y*2)*u.misc.xy; float rr=dot(s,s); s*=1.0+0.018*rr; 
      float3 dir=normalize(cf+cr*s.x+cu*s.y); float2 ap=r2(g); float ar=u.misc.z*sqrt(ap.x),an=2*PI*ap.y; float3 fp=cp+dir*(u.misc.w/dot(dir,cf)); ro=cp+cr*(ar*cos(an))+cu*(ar*sin(an)); rd=normalize(fp-ro); }
    Out o=radiance(c,ro,rd,g); float3 L=o.L; if(any(isnan(L))||any(isinf(L))) L=float3(0);
    float m=max3(L.x,L.y,L.z); float cap=6000.0; if(m>cap) L*=cap/m;
    sL+=L; sA+=o.alb; sN+=o.N; sZ+=min(o.z,1e5); sW+=1;
  }
  acc[id]+=float4(sL,sW); aA[id]+=float4(sA,sZ); aN[id]+=float4(sN,0);
}
