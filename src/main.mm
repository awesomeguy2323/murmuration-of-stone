#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <OpenImageDenoise/oidn.h>
#include <vector>
#include <string>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/stat.h>
using std::vector; using std::string;
struct Vtx{ float p[3],n[3]; uint32_t c,uv; };
struct Inst{ simd_float4 r0,r1,r2; uint32_t vOff,iOff,mat,flags; simd_float4 params,sc; };
struct MeshRec{ uint32_t vOff,vCount,iOff,iCount,deform,defOff,pad0,pad1; };
struct StatRec{ float m[12]; uint32_t mesh,mat; float seed; uint32_t flags; float params[4]; float sc[4]; };
struct DynRec{ uint32_t mesh,mat; float seed; uint32_t flags; float scale[3],pad; float params[4]; };
struct Uni{ simd_float4 c0p,c0r,c0u,c0f,c1p,c1r,c1u,c1f,sunDir,sunE,amb,misc,misc2,rip; simd_uint4 dim,cfg; simd_float4 skyP; };
static vector<uint8_t> rd(const string&p,bool must=true){ FILE*f=fopen(p.c_str(),"rb"); if(!f){ if(must){ fprintf(stderr,"missing %s\n",p.c_str()); exit(1);} return {}; } fseek(f,0,SEEK_END); size_t n=ftell(f); rewind(f); vector<uint8_t> v(n); if(n) fread(v.data(),1,n,f); fclose(f); return v; }
static string fr(const char*d,int f){ char b[256]; snprintf(b,256,"data/%s/f%04d.bin",d,f); return b; }
static double now(){ return CFAbsoluteTimeGetCurrent(); }

struct Waves{ int N=512; FFTSetup setup; float L[3]={97,23,5.3f}; float rms[3]={0.0085f,0.0175f,0.0240f}; vector<float> hr[3],hi[3],kx[3],ky[3],om[3]; float sc[3]={1,1,1};
  void init(){ setup=vDSP_create_fftsetup(9,kFFTRadix2); std::mt19937 rng(77); std::normal_distribution<float> nd(0,1);
    float kc[4]={0.0f,2*M_PI/97*70,2*M_PI/23*95,1e9};
    for(int c=0;c<3;c++){ int n=N*N; hr[c].assign(n,0);hi[c].assign(n,0);kx[c].assign(n,0);ky[c].assign(n,0);om[c].assign(n,0);
      for(int y=0;y<N;y++)for(int x=0;x<N;x++){ int i=y*N+x; int a=x<N/2?x:x-N,b=y<N/2?y:y-N; float X=2*M_PI*a/L[c],Y=2*M_PI*b/L[c],k=sqrtf(X*X+Y*Y); kx[c][i]=X;ky[c][i]=Y; om[c][i]=sqrtf(9.81f*k*(1+k*k*7.5e-6f)); float g1=nd(rng),g2=nd(rng);
        if(k<1e-5||a==-N/2||b==-N/2||k<kc[c]||k>=kc[c+1]) continue; float Lw=0.42f; float th=atan2f(Y,X)-0.9f; float ds=0.25f+0.75f*powf(cosf(th*0.5f),4); float P=expf(-1/(k*k*Lw*Lw))/(k*k*k*k)*ds*expf(-k*k*0.004f*0.004f); if(c==0) P+=0.02f*expf(-powf((k-0.75f)/0.35f,2))*ds*0.05f; float s=sqrtf(P*0.5f); hr[c][i]=g1*s;hi[c][i]=g2*s; } }
    for(int c=0;c<3;c++){ vector<float> o; eval(c,3.0f,o); double v=0; for(float f:o) v+=f*f; v=sqrt(v/o.size()); sc[c]=rms[c]/v; } }
  void eval(int c,float t,vector<float>&out){ int n=N*N; vector<float> re(n),im(n); float*pR=re.data(),*pI=im.data(); Waves*W_=this; dispatch_apply(N,DISPATCH_APPLY_AUTO,^(size_t y){ float*R=pR,*I=pI; const float*hr_=W_->hr[c].data(),*hi_=W_->hi[c].data(); for(int x=0;x<N;x++){ int i=y*N+x; int j=((N-y)%N)*N+((N-x)%N); float w=W_->om[c][i]*t,cs=cosf(w),sn=sinf(w); float a=hr_[i]*cs-hi_[i]*sn,b=hr_[i]*sn+hi_[i]*cs; float d=hr_[j]*cs-hi_[j]*sn,e=-(hr_[j]*sn+hi_[j]*cs); float Hr=a+d,Hi=b+e; float X=W_->kx[c][i],Y=W_->ky[c][i];
        // sx=i*X*H ; sy=i*Y*H ; Z=sx+i*sy
        float sxr=-X*Hi,sxi=X*Hr,syr=-Y*Hi,syi=Y*Hr; R[i]=sxr-syi; I[i]=sxi+syr; } });
    DSPSplitComplex s={re.data(),im.data()}; vDSP_fft2d_zip(setup,&s,1,0,9,9,kFFTDirection_Inverse); out.resize(2*n); for(int i=0;i<n;i++){ out[2*i]=re[i]*sc[c]; out[2*i+1]=im[i]*sc[c]; } }
};
int main(int argc,char**argv){ @autoreleasepool{
  int W=960,H=540,spp=16,slices=1,f0=0,f1=1,fs=1; float pano=0; bool dn=true; string out="out/hdr"; bool hasView=false; float vAz=0,vEl=0; float hfov=84; int FPS=30,OFPS=60; float shutter=0.40f; float fogD=5.5e-5f,mist=1.1e-3f; bool quiet=false; float ex=0; float camz=-1; float lens=0.0035f; bool skip=false; float readout=0.0085f; string sppFile; string msFile; double deadline=0,elapsed0=0; string shader="src/rt.metal";
  for(int i=1;i<argc;i++){ string a=argv[i]; auto nx=[&]{ return string(argv[++i]); };
    if(a=="--w")W=stoi(nx()); else if(a=="--h")H=stoi(nx()); else if(a=="--spp")spp=stoi(nx()); else if(a=="--slices")slices=stoi(nx()); else if(a=="--frames"){ string s=nx(); sscanf(s.c_str(),"%d:%d:%d",&f0,&f1,&fs); if(s.find(':')==string::npos) f1=f0+1; } else if(a=="--pano")pano=stof(nx()); else if(a=="--nodn")dn=false; else if(a=="--out")out=nx(); else if(a=="--view"){ hasView=true; sscanf(nx().c_str(),"%f,%f",&vAz,&vEl);} else if(a=="--fov")hfov=stof(nx()); else if(a=="--shutter")shutter=stof(nx()); else if(a=="--fog")fogD=stof(nx()); else if(a=="--mist")mist=stof(nx()); else if(a=="--quiet")quiet=true; else if(a=="--fps")FPS=stoi(nx()); else if(a=="--skip")skip=true; else if(a=="--sppfile")sppFile=nx(); else if(a=="--lens")lens=stof(nx()); else if(a=="--shader")shader=nx(); else if(a=="--msfile")msFile=nx(); else if(a=="--deadline")deadline=stod(nx()); else if(a=="--elapsed")elapsed0=stod(nx()); }
  mkdir(out.c_str(),0755);
  id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q=[dev newCommandQueue]; NSError*e=nil; double T0=now();
  MTLCompileOptions*co=[MTLCompileOptions new]; co.mathMode=MTLMathModeFast; co.languageVersion=MTLLanguageVersion3_1;
  id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader.c_str()] encoding:NSUTF8StringEncoding error:&e] options:co error:&e]; if(!lib){ NSLog(@"%@",e); return 1; }
  id<MTLComputePipelineState> ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_render"] error:&e]; if(!ps){ NSLog(@"%@",e); return 1; }
  if(!quiet) printf("shader %.1fs\n",now()-T0);
  // ---- scene
  auto sb=rd("data/scene.bin"); uint32_t*hd=(uint32_t*)sb.data(); uint32_t nMesh=hd[0],nStat=hd[1],nDyn=hd[2],nV=hd[3],nI=hd[4],nDefV=hd[5]; uint8_t*pp=sb.data()+32; MeshRec*mr=(MeshRec*)pp; pp+=nMesh*sizeof(MeshRec); StatRec*sr=(StatRec*)pp; pp+=nStat*sizeof(StatRec); DynRec*dr=(DynRec*)pp;
  id<MTLBuffer> bV=[dev newBufferWithLength:(size_t)nV*32 options:MTLResourceStorageModeShared], bI=[dev newBufferWithLength:(size_t)nI*4 options:MTLResourceStorageModeShared];
  { FILE*f=fopen("data/verts.bin","rb"); fread(bV.contents,32,nV,f); fclose(f); f=fopen("data/idx.bin","rb"); fread(bI.contents,4,nI,f); fclose(f); }
  Vtx*VV=(Vtx*)bV.contents; uint32_t*II=(uint32_t*)bI.contents;
  if(!quiet) printf("meshes %u static %u dyn %u verts %.2fM tris %.2fM defv %u\n",nMesh,nStat,nDyn,nV/1e6,nI/3e6,nDefV);
  NSMutableArray<id<MTLAccelerationStructure>>*blas=[NSMutableArray array]; vector<MTLPrimitiveAccelerationStructureDescriptor*> pd(nMesh); vector<id<MTLBuffer>> defScr(nMesh); size_t asb=0;
  for(uint32_t m=0;m<nMesh;){ // build in batches
    uint32_t m1=m; size_t tri=0; while(m1<nMesh&&tri<3000000&&m1-m<64){ tri+=mr[m1].iCount/3; m1++; }
    vector<id<MTLAccelerationStructure>> tmp; id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLAccelerationStructureCommandEncoder> en=[cb accelerationStructureCommandEncoder]; id<MTLBuffer> cs=[dev newBufferWithLength:(m1-m)*4 options:MTLResourceStorageModeShared];
    for(uint32_t k=m;k<m1;k++){ MTLAccelerationStructureTriangleGeometryDescriptor*g=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor]; g.vertexBuffer=bV; g.vertexBufferOffset=(size_t)mr[k].vOff*32; g.vertexStride=32; g.vertexFormat=MTLAttributeFormatFloat3; g.indexBuffer=bI; g.indexBufferOffset=(size_t)mr[k].iOff*4; g.indexType=MTLIndexTypeUInt32; g.triangleCount=mr[k].iCount/3; g.opaque=YES;
      MTLPrimitiveAccelerationStructureDescriptor*d=[MTLPrimitiveAccelerationStructureDescriptor descriptor]; d.geometryDescriptors=@[g]; if(mr[k].deform) d.usage=MTLAccelerationStructureUsageRefit; pd[k]=d; MTLAccelerationStructureSizes sz=[dev accelerationStructureSizesWithDescriptor:d]; id<MTLAccelerationStructure> a=[dev newAccelerationStructureWithSize:sz.accelerationStructureSize]; id<MTLBuffer> sc=[dev newBufferWithLength:std::max<size_t>(sz.buildScratchBufferSize,sz.refitScratchBufferSize)+256 options:MTLResourceStorageModePrivate]; if(mr[k].deform) defScr[k]=sc;
      [en buildAccelerationStructure:a descriptor:d scratchBuffer:sc scratchBufferOffset:0]; [en writeCompactedAccelerationStructureSize:a toBuffer:cs offset:(k-m)*4]; tmp.push_back(a); }
    [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error){ NSLog(@"%@",cb.error); return 1; }
    cb=[q commandBuffer]; en=[cb accelerationStructureCommandEncoder]; uint32_t*csz=(uint32_t*)cs.contents;
    for(uint32_t k=m;k<m1;k++){ if(mr[k].deform){ [blas addObject:tmp[k-m]]; asb+=tmp[k-m].size; continue; } id<MTLAccelerationStructure> c=[dev newAccelerationStructureWithSize:csz[k-m]]; [en copyAndCompactAccelerationStructure:tmp[k-m] toAccelerationStructure:c]; [blas addObject:c]; asb+=c.size; }
    [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; m=m1; }
  if(!quiet) printf("BLAS %.0f MB  t=%.1fs\n",asb/1e6,now()-T0);
  const uint32_t MAXP=90000; uint32_t maxInst=nStat+nDyn+MAXP; int particleMesh[4]={0,0,0,0}; { for(int i=0;i<4;i++) particleMesh[i]=hd[6]+i; }
  id<MTLBuffer> bG=[dev newBufferWithLength:(size_t)maxInst*sizeof(Inst) options:MTLResourceStorageModeShared], bD=[dev newBufferWithLength:(size_t)maxInst*sizeof(MTLAccelerationStructureInstanceDescriptor) options:MTLResourceStorageModeShared];
  Inst*G=(Inst*)bG.contents; MTLAccelerationStructureInstanceDescriptor*D=(MTLAccelerationStructureInstanceDescriptor*)bD.contents;
  auto setD=[&](uint32_t i,uint32_t mesh,uint32_t mask){ Inst&g=G[i]; auto&d=D[i]; d.transformationMatrix.columns[0]=MTLPackedFloat3Make(g.r0.x,g.r1.x,g.r2.x); d.transformationMatrix.columns[1]=MTLPackedFloat3Make(g.r0.y,g.r1.y,g.r2.y); d.transformationMatrix.columns[2]=MTLPackedFloat3Make(g.r0.z,g.r1.z,g.r2.z); d.transformationMatrix.columns[3]=MTLPackedFloat3Make(g.r0.w,g.r1.w,g.r2.w); d.options=MTLAccelerationStructureInstanceOptionOpaque; d.mask=mask; d.intersectionFunctionTableOffset=0; d.accelerationStructureIndex=mesh; };
  auto maskOf=[](uint32_t fl){ return fl==1?2u:(fl==2?4u:1u); };
  for(uint32_t i=0;i<nStat;i++){ StatRec&s=sr[i]; Inst&g=G[i]; g.r0=simd_make_float4(s.m[0],s.m[1],s.m[2],s.m[3]); g.r1=simd_make_float4(s.m[4],s.m[5],s.m[6],s.m[7]); g.r2=simd_make_float4(s.m[8],s.m[9],s.m[10],s.m[11]); g.vOff=mr[s.mesh].vOff; g.iOff=mr[s.mesh].iOff; g.mat=s.mat; g.flags=s.flags; g.params=simd_make_float4(s.params[0],s.params[1],s.params[2],s.params[3]); g.sc=simd_make_float4(s.sc[0],s.sc[1],s.sc[2],s.seed); setD(i,s.mesh,maskOf(s.flags)); }
  for(uint32_t i=0;i<nDyn;i++){ DynRec&s=dr[i]; Inst&g=G[nStat+i]; g.vOff=mr[s.mesh].vOff; g.iOff=mr[s.mesh].iOff; g.mat=s.mat; g.flags=s.flags; g.params=simd_make_float4(s.params[0],s.params[1],s.params[2],s.params[3]); g.sc=simd_make_float4(s.scale[0],s.scale[1],s.scale[2],s.seed); }
  // ---- sky
  auto sk=rd("data/sky.raw"); uint32_t SW=((uint32_t*)sk.data())[0],SH=((uint32_t*)sk.data())[1]; float*sh=(float*)(sk.data()+8); simd_float3 sun=simd_make_float3(sh[0],sh[1],sh[2]),sunE=simd_make_float3(sh[3],sh[4],sh[5]); float elMin=sh[6],elMax=sh[7]; const __fp16*spx=(const __fp16*)(sk.data()+40);
  MTLTextureDescriptor*td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:SW height:SH mipmapped:NO]; td.usage=MTLTextureUsageShaderRead; td.storageMode=MTLStorageModeShared; id<MTLTexture> tSky=[dev newTextureWithDescriptor:td]; [tSky replaceRegion:MTLRegionMake2D(0,0,SW,SH) mipmapLevel:0 withBytes:spx bytesPerRow:SW*8];
  int BW=256,BH=64; vector<__fp16> sblur(BW*BH*4); double amb[3]={0,0,0},aw=0; { int dx=SW/BW; for(int y=0;y<BH;y++)for(int x=0;x<BW;x++){ double s[3]={0,0,0}; int n=0; int y0=(int)((double)y*SH/BH),y1=std::max(y0+1,(int)((double)(y+1)*SH/BH)); for(int yy=y0;yy<y1;yy+=2)for(int xx=x*dx;xx<(x+1)*dx;xx+=2){ const __fp16*p=spx+4*((size_t)yy*SW+xx); for(int k=0;k<3;k++) s[k]+=p[k]; n++; } for(int k=0;k<3;k++){ sblur[4*(y*BW+x)+k]=(__fp16)(s[k]/n); } sblur[4*(y*BW+x)+3]=1; double el=elMax-(elMax-elMin)*(y+0.5)/BH; if(el>0){ double w=cos(el); for(int k=0;k<3;k++) amb[k]+=w*s[k]/n; aw+=w; } } }
  td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:BW height:BH mipmapped:NO]; id<MTLTexture> tB=[dev newTextureWithDescriptor:td]; [tB replaceRegion:MTLRegionMake2D(0,0,BW,BH) mipmapLevel:0 withBytes:sblur.data() bytesPerRow:BW*8];
  if(!quiet) printf("sky %ux%u amb %.3f %.3f %.3f sunE %.2f %.2f %.2f\n",SW,SH,amb[0]/aw,amb[1]/aw,amb[2]/aw,sunE.x,sunE.y,sunE.z);
  Waves wv; wv.init(); MTLTextureDescriptor*wd=[MTLTextureDescriptor new]; wd.textureType=MTLTextureType2DArray; wd.pixelFormat=MTLPixelFormatRG32Float; wd.width=wd.height=512; wd.arrayLength=3; wd.usage=MTLTextureUsageShaderRead; wd.storageMode=MTLStorageModeShared; 
  if(![dev supports32BitFloatFiltering]) printf("warn: no float32 filtering\n");
  id<MTLTexture> tW=[dev newTextureWithDescriptor:wd];
  const int RN=1024; td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:RN height:RN mipmapped:NO]; id<MTLTexture> tR=[dev newTextureWithDescriptor:td]; { vector<__fp16> z(RN*RN,0); [tR replaceRegion:MTLRegionMake2D(0,0,RN,RN) mipmapLevel:0 withBytes:z.data() bytesPerRow:RN*2]; }
  auto ripMeta=rd("data/rip/meta.bin",false); float rm[4]={0,0,256,0}; if(ripMeta.size()>=16) memcpy(rm,ripMeta.data(),16);
  // ---- film
  size_t NP=(size_t)W*H; id<MTLBuffer> aC=[dev newBufferWithLength:NP*16 options:MTLResourceStorageModeShared],aA=[dev newBufferWithLength:NP*16 options:MTLResourceStorageModeShared],aN=[dev newBufferWithLength:NP*16 options:MTLResourceStorageModeShared];
  OIDNDevice od=nullptr; OIDNBuffer oc=0,oa=0,on=0,oo=0; OIDNFilter of=0,fa=0,fn=0; if(dn){ od=oidnNewDevice(OIDN_DEVICE_TYPE_METAL); oidnCommitDevice(od); const char*er; if(oidnGetDeviceError(od,&er)!=OIDN_ERROR_NONE){ printf("oidn: %s\n",er); }
    oc=oidnNewBufferWithStorage(od,NP*12,OIDN_STORAGE_HOST);oa=oidnNewBufferWithStorage(od,NP*12,OIDN_STORAGE_HOST);on=oidnNewBufferWithStorage(od,NP*12,OIDN_STORAGE_HOST);oo=oidnNewBufferWithStorage(od,NP*12,OIDN_STORAGE_HOST);
    fa=oidnNewFilter(od,"RT"); oidnSetFilterImage(fa,"albedo",oa,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterImage(fa,"output",oa,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnCommitFilter(fa);
    fn=oidnNewFilter(od,"RT"); oidnSetFilterImage(fn,"normal",on,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterImage(fn,"output",on,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnCommitFilter(fn);
    of=oidnNewFilter(od,"RT"); oidnSetFilterImage(of,"color",oc,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterImage(of,"albedo",oa,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterImage(of,"normal",on,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterImage(of,"output",oo,OIDN_FORMAT_FLOAT3,W,H,0,0,0); oidnSetFilterBool(of,"hdr",true); oidnSetFilterBool(of,"cleanAux",true); oidnSetFilterInt(of,"quality",OIDN_QUALITY_HIGH); oidnCommitFilter(of); const char*er2; if(oidnGetDeviceError(od,&er2)!=OIDN_ERROR_NONE) printf("oidn: %s\n",er2); }
  auto camB=rd("data/camera.bin"); float*cam=(float*)camB.data(); int nCam=(int)(camB.size()/96);
  vector<int> sppV; if(!sppFile.empty()){ FILE*f=fopen(sppFile.c_str(),"r"); int v; while(f&&fscanf(f,"%d",&v)==1) sppV.push_back(v); if(f) fclose(f); }
  vector<double> msV; if(!msFile.empty()){ FILE*f=fopen(msFile.c_str(),"r"); double v; while(f&&fscanf(f,"%lf",&v)==1) msV.push_back(v); if(f) fclose(f); } double gr=1.0,gov=2.3;
  id<MTLAccelerationStructure> tlas=nil; id<MTLBuffer> tscr=nil; size_t tlasCap=0;
  id<MTLBuffer> bP=[dev newBufferWithLength:256*32 options:MTLResourceStorageModeShared];
  if(!quiet) printf("init %.1fs\n",now()-T0);
  for(int f=f0;f<f1;f+=fs){ @autoreleasepool{ double tf=now(); char on_[512]; snprintf(on_,512,"%s/f%04d.hdr16",out.c_str(),f); if(skip){ struct stat st; if(stat(on_,&st)==0&&(size_t)st.st_size==NP*6+8) continue; }
    int gf=f; int fspp=(gf<(int)sppV.size())?sppV[gf]:spp; if(deadline>0&&(int)msV.size()>=f1&&(int)sppV.size()>=f1){ double c=0; int nr=0; for(int j=f;j<f1;j+=fs){ c+=sppV[j]*msV[j]*0.001*gr; nr++; } double av=deadline-elapsed0-(now()-T0)-gov*nr; double k=std::min(1.30,std::max(0.45,av/std::max(c,1e-3))); fspp=std::max(12,(int)lround(fspp*k)); }
    float time=(float)gf/OFPS; double df=(double)gf*FPS/OFPS; int fd=(int)floor(df+1e-6); float tau0=(float)(df-fd); float shD=shutter*FPS/OFPS; float shFrac=(shutter/OFPS)/(shutter/OFPS+readout);
    memset(aC.contents,0,NP*16);memset(aA.contents,0,NP*16);memset(aN.contents,0,NP*16);
    auto d0=rd(fr("dyn",fd),false),d1=rd(fr("dyn",fd+1),false); if(d1.empty()) d1=d0; const float*A0=(const float*)d0.data(),*A1=(const float*)d1.data(); bool hasDyn=d0.size()==(size_t)nDyn*28;
    if(!hasDyn&&nDyn&&!quiet) printf("no dyn data f%d (%zu vs %zu)\n",fd,d0.size(),(size_t)nDyn*28);
    auto v0=rd(fr("def",fd),false),v1=rd(fr("def",fd+1),false); if(v1.empty()) v1=v0; const float*B0=(const float*)v0.data(),*B1=(const float*)v1.data(); bool hasDef=nDefV&&v0.size()==(size_t)nDefV*12;
    auto pb=rd(fr("part",fd),false); uint32_t nP=pb.size()>=4?std::min<uint32_t>(*(uint32_t*)pb.data(),MAXP):0; const float*pf=(const float*)(pb.data()+4);
    auto ub=rd(fr("puff",fd),false); uint32_t nU=ub.size()>=4?std::min<uint32_t>(*(uint32_t*)ub.data(),256):0; if(nU) memcpy(bP.contents,ub.data()+4,nU*32);
    auto rb=rd(fr("rip",fd),false); if(rb.size()==(size_t)RN*RN*2){ if(tau0>1e-4){ auto r2=rd(fr("rip",fd+1),false); if(r2.size()==rb.size()){ __fp16*a=(__fp16*)rb.data();const __fp16*b=(const __fp16*)r2.data(); for(int i=0;i<RN*RN;i++) a[i]=(__fp16)(a[i]*(1-tau0)+b[i]*tau0); } } [tR replaceRegion:MTLRegionMake2D(0,0,RN,RN) mipmapLevel:0 withBytes:rb.data() bytesPerRow:RN*2]; }
    for(int c=0;c<3;c++){ vector<float> o; wv.eval(c,20.0f+time,o); [tW replaceRegion:MTLRegionMake2D(0,0,512,512) mipmapLevel:0 slice:c withBytes:o.data() bytesPerRow:512*8 bytesPerImage:0]; }
    if(hasDef){ // normals once per frame
      dispatch_apply(nMesh,DISPATCH_APPLY_AUTO,^(size_t m){ if(!mr[m].deform) return; const MeshRec&r=mr[m]; vector<float> nn(r.vCount*3,0.f); const float*P=B0+3*(size_t)r.defOff; for(uint32_t k=0;k<r.iCount;k+=3){ uint32_t a=II[r.iOff+k],b=II[r.iOff+k+1],c=II[r.iOff+k+2]; simd_float3 pa={P[3*a],P[3*a+1],P[3*a+2]},pb={P[3*b],P[3*b+1],P[3*b+2]},pc={P[3*c],P[3*c+1],P[3*c+2]}; simd_float3 n=simd_cross(pb-pa,pc-pa); for(uint32_t v:{a,b,c}){ nn[3*v]+=n.x;nn[3*v+1]+=n.y;nn[3*v+2]+=n.z; } } for(uint32_t v=0;v<r.vCount;v++){ float*n=&nn[3*v]; float l=sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2])+1e-12f; Vtx&x=VV[r.vOff+v]; x.n[0]=n[0]/l;x.n[1]=n[1]/l;x.n[2]=n[2]/l; } }); }
    Uni u; memset(&u,0,sizeof u); int cf=std::min(f,nCam-1); float*k0=cam+cf*24,*k1=k0+12; auto v3=[](float*p){ return simd_make_float4(p[0],p[1],p[2],0); };
    u.c0p=v3(k0);u.c0r=v3(k0+3);u.c0u=v3(k0+6);u.c0f=v3(k0+9);u.c1p=v3(k1);u.c1r=v3(k1+3);u.c1u=v3(k1+6);u.c1f=v3(k1+9);
    if(hasView){ float a=vAz*M_PI/180,b=vEl*M_PI/180; u.c0f=simd_make_float4(sinf(a)*cosf(b),cosf(a)*cosf(b),sinf(b),0); u.c0r=simd_make_float4(cosf(a),-sinf(a),0,0); u.c1p=u.c0p;u.c1f=u.c0f;u.c1r=u.c0r; }
    float thx=tanf(hfov*0.5f*M_PI/180); u.misc=simd_make_float4(thx,thx*H/W,lens,38.0f); if(pano>0) u.misc.x=pano*M_PI/180;
    u.sunDir=simd_make_float4(sun,0); u.sunE=simd_make_float4(sunE,0); u.amb=simd_make_float4(amb[0]/aw,amb[1]/aw,amb[2]/aw,fogD); u.rip=simd_make_float4(rm[0],rm[1],rm[2],rm[3]); u.skyP=simd_make_float4(elMin,elMax,650.0f,mist);
    int done=0; double tTl=0,tG=0;
    for(int s=0;s<slices;s++){ int ns=(fspp*(s+1))/slices-(fspp*s)/slices; if(ns==0) continue; float tau=tau0+(s+0.5f)/slices*shD; double ta=now();
      if(hasDyn){ dispatch_apply((nDyn+4095)/4096,DISPATCH_APPLY_AUTO,^(size_t blk){ uint32_t a=blk*4096,b=std::min(nDyn,a+4096); for(uint32_t i=a;i<b;i++){ const float*x=A0+7*(size_t)i,*y=A1+7*(size_t)i; Inst&g=G[nStat+i]; uint32_t mk=maskOf(dr[i].flags); if(x[2]<-500||y[2]<-500){ mk=0; }
            float p[3]; float jump=fabsf(y[0]-x[0])+fabsf(y[1]-x[1])+fabsf(y[2]-x[2]); if(jump>12.f){ if(tau<0.5f) y=x; else x=y; } for(int k=0;k<3;k++) p[k]=x[k]+(y[k]-x[k])*tau; float dq=x[3]*y[3]+x[4]*y[4]+x[5]*y[5]+x[6]*y[6]; float sg=dq<0?-1:1; float qq[4]; float l=0; for(int k=0;k<4;k++){ qq[k]=x[3+k]+(sg*y[3+k]-x[3+k])*tau; l+=qq[k]*qq[k]; } l=1/sqrtf(l+1e-20f); float w=qq[0]*l,X=qq[1]*l,Y=qq[2]*l,Z=qq[3]*l; float sx=dr[i].scale[0],sy=dr[i].scale[1],sz=dr[i].scale[2];
            g.r0=simd_make_float4((1-2*(Y*Y+Z*Z))*sx,2*(X*Y-w*Z)*sy,2*(X*Z+w*Y)*sz,p[0]); g.r1=simd_make_float4(2*(X*Y+w*Z)*sx,(1-2*(X*X+Z*Z))*sy,2*(Y*Z-w*X)*sz,p[1]); g.r2=simd_make_float4(2*(X*Z-w*Y)*sx,2*(Y*Z+w*X)*sy,(1-2*(X*X+Y*Y))*sz,p[2]); setD(nStat+i,dr[i].mesh,mk); } }); }
      else for(uint32_t i=0;i<nDyn;i++){ G[nStat+i].r0=simd_make_float4(1,0,0,0);G[nStat+i].r1=simd_make_float4(0,1,0,0);G[nStat+i].r2=simd_make_float4(0,0,1,-9999); setD(nStat+i,dr[i].mesh,0); }
      uint32_t base=nStat+nDyn; float dtS=tau/FPS;
      for(uint32_t i=0;i<nP;i++){ const float*x=pf+8*(size_t)i; int ty=(int)x[7]&3; float alpha=1; Inst&g=G[base+i]; simd_float3 p={x[0]+x[3]*dtS,x[1]+x[4]*dtS,x[2]+x[5]*dtS}; simd_float3 v={x[3],x[4],x[5]}; float sp=simd_length(v); float r=x[6]; 
        if(ty<=1){ simd_float3 w=sp>1e-3f?v/sp:simd_make_float3(0,0,1); simd_float3 a=fabsf(w.z)<0.9f?simd_make_float3(0,0,1):simd_make_float3(1,0,0); simd_float3 t=simd_normalize(simd_cross(a,w)),b=simd_cross(w,t); float st=1+(ty==0?std::min(sp*0.010f/r*0.5f,3.5f):0.f); 
          g.r0=simd_make_float4(t.x*r,b.x*r,w.x*r*st,p.x);g.r1=simd_make_float4(t.y*r,b.y*r,w.y*r*st,p.y);g.r2=simd_make_float4(t.z*r,b.z*r,w.z*r*st,p.z); }
        else { float an=x[0]*13.7f+x[1]*7.3f+x[2]*3.1f+time*1.2f*((i&1)?1:-1),c=cosf(an),s_=sinf(an),c2=cosf(an*0.7f),s2=sinf(an*0.7f); g.r0=simd_make_float4(c*r,-s_*c2*r,s_*s2*r,p.x);g.r1=simd_make_float4(s_*r,c*c2*r,-c*s2*r,p.y);g.r2=simd_make_float4(0,s2*r,c2*r,p.z); }
        uint32_t mesh=particleMesh[ty]; g.vOff=mr[mesh].vOff;g.iOff=mr[mesh].iOff; g.mat=ty==0?10:(ty==1?0:(ty==2?15:0)); g.flags=0; g.params=simd_make_float4(ty==0?0.55f:0.3f,0,0,0); g.sc=simd_make_float4(r,r,r,fmodf(i*0.6180339f,1)); setD(base+i,mesh,ty==1?1u:8u); (void)alpha; }
      uint32_t nInst=base+nP;
      if(hasDef){ dispatch_apply(nMesh,DISPATCH_APPLY_AUTO,^(size_t m){ if(!mr[m].deform) return; const MeshRec&r=mr[m]; const float*P=B0+3*(size_t)r.defOff,*Q=B1+3*(size_t)r.defOff; for(uint32_t v=0;v<r.vCount;v++){ Vtx&x=VV[r.vOff+v]; for(int k=0;k<3;k++) x.p[k]=P[3*v+k]+(Q[3*v+k]-P[3*v+k])*tau; } }); }
      id<MTLCommandBuffer> cb=[q commandBuffer]; 
      if(hasDef&&(s==0||slices>1)){ id<MTLAccelerationStructureCommandEncoder> en=[cb accelerationStructureCommandEncoder]; for(uint32_t m=0;m<nMesh;m++) if(mr[m].deform){ if(s==0) [en buildAccelerationStructure:blas[m] descriptor:pd[m] scratchBuffer:defScr[m] scratchBufferOffset:0]; else [en refitAccelerationStructure:blas[m] descriptor:pd[m] destination:nil scratchBuffer:defScr[m] scratchBufferOffset:0]; } [en endEncoding]; }
      MTLInstanceAccelerationStructureDescriptor*id_=[MTLInstanceAccelerationStructureDescriptor descriptor]; id_.instancedAccelerationStructures=blas; id_.instanceCount=nInst; id_.instanceDescriptorBuffer=bD; id_.instanceDescriptorType=MTLAccelerationStructureInstanceDescriptorTypeDefault; id_.instanceDescriptorStride=sizeof(MTLAccelerationStructureInstanceDescriptor);
      MTLAccelerationStructureSizes sz=[dev accelerationStructureSizesWithDescriptor:id_]; if(!tlas||sz.accelerationStructureSize>tlasCap){ tlasCap=sz.accelerationStructureSize*1.15; tlas=[dev newAccelerationStructureWithSize:tlasCap]; tscr=[dev newBufferWithLength:sz.buildScratchBufferSize*1.2 options:MTLResourceStorageModePrivate]; }
      id<MTLAccelerationStructureCommandEncoder> en=[cb accelerationStructureCommandEncoder]; [en buildAccelerationStructure:tlas descriptor:id_ scratchBuffer:tscr scratchBufferOffset:0]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error){ NSLog(@"TLAS %@",cb.error); return 1; } tTl+=now()-ta;
      double tb=now(); int left=ns; const int per=2; 
      while(left>0){ int n=std::min(per,left); u.misc2=simd_make_float4((fd+tau)/FPS,(float)s/slices,(float)(s+1)/slices,shFrac); u.dim=simd_make_uint4(W,H,f,done); u.cfg=simd_make_uint4(n,pano>0?1:0,nU,0);
        cb=[q commandBuffer]; id<MTLComputeCommandEncoder> c=[cb computeCommandEncoder]; [c setComputePipelineState:ps]; [c setBytes:&u length:sizeof u atIndex:0]; [c setBuffer:bV offset:0 atIndex:1];[c setBuffer:bI offset:0 atIndex:2];[c setBuffer:bG offset:0 atIndex:3];[c setBuffer:bP offset:0 atIndex:4];[c setAccelerationStructure:tlas atBufferIndex:5];[c setBuffer:aC offset:0 atIndex:6];[c setBuffer:aA offset:0 atIndex:7];[c setBuffer:aN offset:0 atIndex:8]; [c setTexture:tSky atIndex:0];[c setTexture:tB atIndex:1];[c setTexture:tW atIndex:2];[c setTexture:tR atIndex:3];
        for(id<MTLAccelerationStructure> a in blas) [c useResource:a usage:MTLResourceUsageRead];
        [c dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [c endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error){ NSLog(@"render %@",cb.error); return 1; } left-=n; done+=n; }
      tG+=now()-tb; }
    double td0=now(); float*C=(float*)aC.contents,*A=(float*)aA.contents,*N=(float*)aN.contents; vector<float> tmp; const float*res;
    if(dn){ float*pc=(float*)oidnGetBufferData(oc),*pa=(float*)oidnGetBufferData(oa),*pn=(float*)oidnGetBufferData(on),*po=(float*)oidnGetBufferData(oo); for(size_t i=0;i<NP;i++){ float w=1/std::max(C[4*i+3],1.f); for(int k=0;k<3;k++){ pc[3*i+k]=C[4*i+k]*w; pa[3*i+k]=std::min(1.f,std::max(0.f,A[4*i+k]*w)); pn[3*i+k]=N[4*i+k]*w; } }
      oidnExecuteFilter(fa);oidnExecuteFilter(fn);oidnExecuteFilter(of); const char*er; if(oidnGetDeviceError(od,&er)!=OIDN_ERROR_NONE) printf("oidn: %s\n",er); res=po; }
    else { tmp.resize(NP*3); for(size_t i=0;i<NP;i++){ float w=1/std::max(C[4*i+3],1.f); for(int k=0;k<3;k++) tmp[3*i+k]=C[4*i+k]*w; } res=tmp.data(); }
    vector<__fp16> hf(NP*3); for(size_t i=0;i<NP*3;i++) hf[i]=(__fp16)std::min(res[i],60000.f); string tmpn=string(on_)+".tmp"; FILE*fo=fopen(tmpn.c_str(),"wb"); uint32_t wh[2]={(uint32_t)W,(uint32_t)H}; fwrite(wh,4,2,fo); fwrite(hf.data(),2,hf.size(),fo); fclose(fo); rename(tmpn.c_str(),on_);
    if((int)msV.size()>f&&done>0){ double a=1000*tG/done/msV[f]; gr=gr*0.92+a*0.08; gov=gov*0.92+(now()-tf-tG)*0.08; }
    printf("f%04d spp=%d inst=%u part=%u total %.2fs (setup/tlas %.2f gpu %.2f dn %.2f) %.0f ms/spp\n",f,fspp,nStat+nDyn+nP,nP,now()-tf,tTl,tG,now()-td0,1000*tG/std::max(1,done)); fflush(stdout);
  }}
} return 0; }
