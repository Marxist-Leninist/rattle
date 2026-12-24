#pragma once
#include "cuda_hybrid.hpp"
#include <map>
#include <array>
#include <limits>
#include <chrono>
#include <type_traits>
class GPUFull {
 using ptr=Driver::ptr;using Handle=Driver::Handle;
 Driver d;std::vector<ptr> owns;std::vector<Handle> mods;std::map<std::string,Handle> funcs;
 uint64_t HtoD=0,DtoH=0,launches=0,forward_calls=0,back_calls=0,adam_calls=0,allocBytes=0;
 ptr p,m,v,po,mo,vo,dp,pos,train,held,flag;
 ptr z,n,xh,inv,a,lbuf,vbuf,gate,u_pad,u,pr,z1,pn,px,pi,h,ha,ff,z2,fn,fx,fi,logits,dloss,dl;
 ptr dfn,dz2,dh,dpn,dz1tmp,dz1,du,dupad,dlpad,dvpad,dgpad,da,dn,dztmp,dz;
 Handle rattle_f,rattle_b,rattle_a;
 ptr allocate(size_t size){req(size>0&&size<=16*1024*1024,"allocation guard");ptr x;Driver::check(d.alloc(&x,size),"GPU malloc");owns.push_back(x);allocBytes+=size;req(allocBytes<=64ull*1024*1024,"GPU allocation total guard");return x;}
 ptr floats(size_t n){return allocate(n*4);}
 void put(ptr x,const void*data,size_t n){Driver::check(d.htod(x,data,n),"HtoD");HtoD+=n;}
 void get(ptr x,void*data,size_t n){Driver::check(d.dtoh(data,x,n),"DtoH");DtoH+=n;}
 Handle loadmod(const char*f){Handle m=nullptr;Driver::check(d.modload(&m,f),"module load");mods.push_back(m);return m;}
 Handle loadfunc(Handle mod,const char*n){Handle h=nullptr;Driver::check(d.getfun(&h,mod,n),"function load");return h;}
 template<class...Args>void launch(Handle f,uint32_t n,Args...args){req(n>0&&n<=393216,"launch bound");void*a[]={static_cast<void*>(&args)...};Driver::check(d.launch(f,(n+255)/256,1,1,256,1,1,0,nullptr,a,nullptr),"kernel launch");launches++;}
 template<class...Args>void k(const char*name,uint32_t n,Args...args){launch(funcs.at(name),n,args...);}
 void fill(ptr x,uint32_t n,float val){k("fill",n,x,n,val);}
 void lin(ptr x,ptr y,int R,int in,int out,int w,int b){k("linear_f",R*out,x,p,y,uint32_t(R),uint32_t(in),uint32_t(out),uint32_t(w),uint32_t(b));}
 void linb(ptr x,ptr dy,ptr dx,int R,int in,int out,int w,int b){
  k("linear_dx",R*in,dy,p,dx,uint32_t(R),uint32_t(in),uint32_t(out),uint32_t(w));
  k("linear_dp",in*out,x,dy,dp,uint32_t(R),uint32_t(in),uint32_t(out),uint32_t(w));
  if(b>=0)k("linear_db",out,dy,dp,uint32_t(R),uint32_t(out),uint32_t(b));
 }
 void nf(ptr x,ptr y,ptr xhat,ptr i,int R,int w,int b){k("norm_f",R,x,p,y,xhat,i,uint32_t(R),uint32_t(w),uint32_t(b));}
 void nb(ptr xhat,ptr i,ptr dy,ptr dx,int R,int w,int b){k("norm_dx",R,xhat,i,dy,p,dx,uint32_t(R),uint32_t(w));k("norm_dp",32,xhat,dy,dp,uint32_t(R),uint32_t(w),uint32_t(b));}
 void add(ptr a,ptr b,ptr c,int n){k("add2",n,a,b,c,uint32_t(n));}
 public:
 GPUFull(const Vec&weights,const Vec&position,const std::vector<uint8_t>&tr,const std::vector<uint8_t>&he){
  req(weights.size()==P&&position.size()==T*W&&tr.size()==160*B*(T+1)&&he.size()==72*96,"model data geometry");
  Handle neural=loadmod("neural_sm75.cubin");for(auto name:{"embedding","norm_f","norm_dx","norm_dp","linear_f","linear_dx","linear_dp","linear_db","split_mix","crop_mix","pad_grad","join_grad","add2","gelu_f","gelu_b","ce","embed_dp","fill","verify_adam"})funcs[name]=loadfunc(neural,name);
  rattle_f=loadfunc(loadmod("dyadic_forward_sm75.cubin"),"dyadic_mixer_f32_t96_w32");rattle_b=loadfunc(loadmod("dyadic_back_sm75.cubin"),"dyadic_backward_f32_t96_w32");rattle_a=loadfunc(loadmod("adamw_sm75.cubin"),"adamw_step_f32_n16800");
  p=floats(P);m=floats(P);v=floats(P);po=floats(P);mo=floats(P);vo=floats(P);dp=floats(P);pos=floats(T*W);train=allocate(tr.size());held=allocate(he.size());flag=allocate(4);
  put(p,weights.data(),P*4);put(pos,position.data(),T*W*4);put(train,tr.data(),tr.size());put(held,he.data(),he.size());fill(m,P,0);fill(v,P,0);
  z=floats(49152);n=floats(49152);xh=floats(49152);inv=floats(1536);a=floats(147456);lbuf=floats(49152);vbuf=floats(49152);gate=floats(49152);u_pad=floats(49152);u=floats(49152);pr=floats(49152);z1=floats(49152);pn=floats(49152);px=floats(49152);pi=floats(1536);h=floats(98304);ha=floats(98304);ff=floats(49152);z2=floats(49152);fn=floats(49152);fx=floats(49152);fi=floats(1536);logits=floats(393216);dloss=floats(1536);dl=floats(393216);
  dfn=floats(49152);dz2=floats(49152);dh=floats(98304);dpn=floats(49152);dz1tmp=floats(49152);dz1=floats(49152);du=floats(49152);dupad=floats(49152);dlpad=floats(49152);dvpad=floats(49152);dgpad=floats(49152);da=floats(147456);dn=floats(49152);dztmp=floats(49152);dz=floats(49152);
  Driver::check(d.sync(),"startup sync");
 }
 ~GPUFull(){for(auto x:owns)d.freefn(x);for(auto a:mods)d.modunload(a);}
 double run(ptr input,uint32_t b,uint32_t t,bool training,bool suffix){
  req(b>0&&b<=16&&t>0&&t<=96&&(!suffix||t>=32),"GPU input shape");int R=b*t;
  if(training)fill(dp,P,0.f);
  k("embedding",R*W,input,p,pos,z,b,t);nf(z,n,xh,inv,R,NW,NB);
  lin(n,a,R,W,3*W,MW,MB);k("split_mix",49152,a,lbuf,vbuf,gate,b,t);
  fill(u_pad,49152,std::numeric_limits<float>::quiet_NaN());launch(rattle_f,49152,lbuf,vbuf,gate,u_pad,uint32_t(49152));forward_calls++;
  k("crop_mix",R*W,u_pad,u,b,t);lin(u,pr,R,W,W,OW,OB);add(z,pr,z1,R*W);
  nf(z1,pn,px,pi,R,PW,PB);lin(pn,h,R,W,H,UW,UB);k("gelu_f",R*H,h,ha,uint32_t(R*H));lin(ha,ff,R,H,W,DW,DB);add(z1,ff,z2,R*W);
  nf(z2,fn,fx,fi,R,FW,FB);lin(fn,logits,R,W,V,E,-1);
  k("ce",R,logits,input,dl,dloss,b,t,uint32_t(training),uint32_t(suffix));
  if(training){
   linb(fn,dl,dfn,R,W,V,E,-1);nb(fx,fi,dfn,dz2,R,FW,FB);
   linb(ha,dz2,dh,R,H,W,DW,DB);k("gelu_b",R*H,h,dh,uint32_t(R*H));
   linb(pn,dh,dpn,R,W,H,UW,UB);nb(px,pi,dpn,dz1tmp,R,PW,PB);add(dz2,dz1tmp,dz1,R*W);
   linb(u,dz1,du,R,W,W,OW,OB);k("pad_grad",49152,du,dupad,b,t);
   fill(dlpad,49152,std::numeric_limits<float>::quiet_NaN());fill(dvpad,49152,std::numeric_limits<float>::quiet_NaN());fill(dgpad,49152,std::numeric_limits<float>::quiet_NaN());
   launch(rattle_b,49152,lbuf,vbuf,gate,dupad,dlpad,dvpad,dgpad,uint32_t(49152));back_calls++;
   k("join_grad",R*W,dlpad,dvpad,dgpad,da,b,t);linb(n,da,dn,R,W,3*W,MW,MB);
   nb(xh,inv,dn,dztmp,R,NW,NB);add(dz1,dztmp,dz,R*W);k("embed_dp",8192,input,dz,dp,b,t);
  }
  Vec rows(R);get(dloss,rows.data(),rows.size()*4);double loss=0;for(float q:rows){req(std::isfinite(q),"nonfinite GPU loss");loss+=q;}return loss/(suffix?b*32:R);
 }
 double trainstep(int i){req(i>=0&&i<160,"step");return run(train+i*B*(T+1),B,T,true,false);}
 double heldoutstep(int i){req(i>=0&&i+8<=72,"heldout");return run(held+i*96,8,95,false,true);}
 void adam(int step){
  req(step>0&&step<=160,"adam step");float nan=std::numeric_limits<float>::quiet_NaN();fill(po,P,nan);fill(mo,P,nan);fill(vo,P,nan);fill(flag,1,0.f);
  float decay=1-.002*.01,beta2=.999,one_beta1=.1,one_beta2=.001,step_size=.002/(1-std::pow(.9,step)),bias2sqrt=std::sqrt(1-std::pow(.999,step)),eps=1e-8;
  launch(rattle_a,P,p,dp,m,v,po,mo,vo,uint32_t(P),uint32_t(step),decay,beta2,one_beta1,one_beta2,step_size,bias2sqrt,eps);adam_calls++;
  k("verify_adam",P,po,mo,vo,flag,uint32_t(P));uint32_t bad=99;get(flag,&bad,4);req(bad==0,"GPU AdamW outputs invalid/incomplete");std::swap(p,po);std::swap(m,mo);std::swap(v,vo);
 }
 Vec gradient(){Vec x(P);get(dp,x.data(),P*4);return x;}Vec weights(){Vec x(P);get(p,x.data(),P*4);return x;}Vec moment1(){Vec x(P);get(m,x.data(),P*4);return x;}Vec moment2(){Vec x(P);get(v,x.data(),P*4);return x;}
 void metrics(){std::cout<<" fullGPU_Rattle_forward="<<forward_calls<<" fullGPU_Rattle_backward="<<back_calls<<" fullGPU_Rattle_adam="<<adam_calls<<" GPU_all_launches="<<launches<<" HtoD_bytes="<<HtoD<<" DtoH_bytes="<<DtoH<<" GPU_allocated_bytes="<<allocBytes;}
};
