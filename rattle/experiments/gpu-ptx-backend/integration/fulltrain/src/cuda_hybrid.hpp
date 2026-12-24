#pragma once
#include "model.hpp"
#include <cstring>
#include <chrono>
#include <limits>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CU_CALL __stdcall
#else
#include <dlfcn.h>
#define CU_CALL
#endif
struct Driver {
 using ptr=uint64_t;using Handle=void*;void* lib=nullptr;Handle ctx=nullptr;
 int (CU_CALL *init)(unsigned)=nullptr;
 int (CU_CALL *devget)(int*,int)=nullptr;
 int (CU_CALL *ctxcreate)(Handle*,unsigned,int)=nullptr;
 int (CU_CALL *ctxdestroy)(Handle)=nullptr;
 int (CU_CALL *modload)(Handle*,const char*)=nullptr;
 int (CU_CALL *modunload)(Handle)=nullptr;
 int (CU_CALL *getfun)(Handle*,Handle,const char*)=nullptr;
 int (CU_CALL *alloc)(ptr*,size_t)=nullptr;
 int (CU_CALL *freefn)(ptr)=nullptr;
 int (CU_CALL *htod)(ptr,const void*,size_t)=nullptr;
 int (CU_CALL *dtoh)(void*,ptr,size_t)=nullptr;
 int (CU_CALL *launch)(Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void**,void**)=nullptr;
 int (CU_CALL *sync)()=nullptr;
 int (CU_CALL *meminfo)(size_t*,size_t*)=nullptr;
 int (CU_CALL *getattr)(int*,int,int)=nullptr;
 template<class F> void sym(F&f,const char*n){
 #ifdef _WIN32
 auto raw=GetProcAddress((HMODULE)lib,n);
 #else
 auto raw=dlsym(lib,n);
 #endif
 req(raw!=nullptr,n);std::memcpy(&f,&raw,sizeof(f));
 }
 static void check(int rc,const char*n){if(rc)throw std::runtime_error(std::string(n)+" CUDA rc="+std::to_string(rc));}
 Driver(){
 #ifdef _WIN32
 lib=(void*)LoadLibraryExA("nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
 #else
 lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
 #endif
 req(lib,"CUDA driver unavailable");sym(init,"cuInit");sym(devget,"cuDeviceGet");sym(ctxcreate,"cuCtxCreate_v2");sym(ctxdestroy,"cuCtxDestroy_v2");sym(modload,"cuModuleLoad");sym(modunload,"cuModuleUnload");sym(getfun,"cuModuleGetFunction");sym(alloc,"cuMemAlloc_v2");sym(freefn,"cuMemFree_v2");sym(htod,"cuMemcpyHtoD_v2");sym(dtoh,"cuMemcpyDtoH_v2");sym(launch,"cuLaunchKernel");sym(sync,"cuCtxSynchronize");sym(meminfo,"cuMemGetInfo_v2");sym(getattr,"cuDeviceGetAttribute");
 check(init(0),"init");int dev=0;check(devget(&dev,0),"device");int maj=0,min=0;check(getattr(&maj,75,dev),"compute major");check(getattr(&min,76,dev),"compute minor");req(maj==7&&min==5,"only tested sm75 allowed");check(ctxcreate(&ctx,0,dev),"context");
 size_t avail,total;check(meminfo(&avail,&total),"meminfo");req(avail>1024ull*1024*1024,"GPU memory admission");
 }
 ~Driver(){if(ctx)ctxdestroy(ctx);
 #ifdef _WIN32
 if(lib)FreeLibrary((HMODULE)lib);
 #else
 if(lib)dlclose(lib);
 #endif
 }
};
struct GPUMixer: Mixer {
 Driver d;Driver::Handle modf=nullptr,modb=nullptr,moda=nullptr,ff=nullptr,fb=nullptr,fa=nullptr;
 Driver::ptr bufs[7]={};static constexpr uint32_t N=49152;
 uint64_t upload=0,download=0,callsf=0,callsb=0,callsa=0;double gpu_wall=0;
 GPUMixer(){
  Driver::check(d.modload(&modf,"dyadic_forward_sm75.cubin"),"forward load");Driver::check(d.getfun(&ff,modf,"dyadic_mixer_f32_t96_w32"),"forward symbol");
  Driver::check(d.modload(&modb,"dyadic_back_sm75.cubin"),"backward load");Driver::check(d.getfun(&fb,modb,"dyadic_backward_f32_t96_w32"),"backward symbol");
  Driver::check(d.modload(&moda,"adamw_sm75.cubin"),"adam load");Driver::check(d.getfun(&fa,moda,"adamw_step_f32_n16800"),"adam symbol");
  for(auto &x:bufs)Driver::check(d.alloc(&x,N*4),"buffer alloc");
 }
 ~GPUMixer(){for(auto x:bufs)if(x)d.freefn(x);if(moda)d.modunload(moda);if(modb)d.modunload(modb);if(modf)d.modunload(modf);}
 void put(int j,const Vec&v){req(v.size()<=N,"GPU write bound");Driver::check(d.htod(bufs[j],v.data(),v.size()*4),"HtoD");upload+=v.size()*4;}
 Vec get(int j,int n){req(n>0&&n<=int(N),"GPU read bound");Vec out(n);Driver::check(d.dtoh(out.data(),bufs[j],n*4),"DtoH");download+=n*4;for(float x:out)req(std::isfinite(x),"nonfinite/incomplete GPU output");return out;}
 void launch(Driver::Handle f,unsigned grid,void**args){auto t=std::chrono::steady_clock::now();Driver::check(d.launch(f,grid,1,1,256,1,1,0,nullptr,args,nullptr),"launch");Driver::check(d.sync(),"sync");gpu_wall+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
 Vec pad(const Vec&v,int b,int t){req(v.size()==size_t(b*t*32)&&b<=16&&t<=96,"pad");Vec p(N,0);for(int j=0;j<b;j++)std::copy_n(v.data()+j*t*32,t*32,p.data()+j*96*32);return p;}
 Vec crop(const Vec&v,int b,int t){Vec p(b*t*32);for(int j=0;j<b;j++)std::copy_n(v.data()+j*96*32,t*32,p.data()+j*t*32);return p;}
 void sentinel(int j,int n){put(j,Vec(n,std::numeric_limits<float>::quiet_NaN()));}
 Vec forward(const Vec&l,const Vec&v,const Vec&m,int b,int t)override{
  put(0,pad(l,b,t));put(1,pad(v,b,t));put(2,pad(m,b,t));sentinel(3,N);uint32_t n=N;
  void*a[]={&bufs[0],&bufs[1],&bufs[2],&bufs[3],&n};launch(ff,192,a);callsf++;
  return crop(get(3,N),b,t);
 }
 void backward(const Vec&l,const Vec&v,const Vec&m,const Vec&du,int b,int t,Vec&dl,Vec&dv,Vec&dg)override{
  put(0,pad(l,b,t));put(1,pad(v,b,t));put(2,pad(m,b,t));put(3,pad(du,b,t));sentinel(4,N);sentinel(5,N);sentinel(6,N);uint32_t n=N;
  void*a[]={&bufs[0],&bufs[1],&bufs[2],&bufs[3],&bufs[4],&bufs[5],&bufs[6],&n};launch(fb,192,a);callsb++;
  dl=crop(get(4,N),b,t);dv=crop(get(5,N),b,t);dg=crop(get(6,N),b,t);
 }
 bool adam(Vec&p,const Vec&g,Vec&m,Vec&v,int step)override{
  put(0,p);put(1,g);put(2,m);put(3,v);sentinel(4,P);sentinel(5,P);sentinel(6,P);
  uint32_t n=P,s=step;float decay=1-.002*.01,beta2=.999,one_beta1=.1,one_beta2=.001,step_size=.002/(1-std::pow(.9,step)),bias2sqrt=std::sqrt(1-std::pow(.999,step)),eps=1e-8;
  void*a[]={&bufs[0],&bufs[1],&bufs[2],&bufs[3],&bufs[4],&bufs[5],&bufs[6],&n,&s,&decay,&beta2,&one_beta1,&one_beta2,&step_size,&bias2sqrt,&eps};launch(fa,66,a);callsa++;
  auto po=get(4,P),mo=get(5,P),vo=get(6,P);for(float z:vo)req(z>=0,"negative GPU moment");p.swap(po);m.swap(mo);v.swap(vo);return true;
 }
};
