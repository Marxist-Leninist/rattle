#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include <iostream>
#include <numeric>
using Vec=std::vector<float>;
constexpr int W=32,V=256,H=64,B=16,T=96,P=16800;
constexpr int E=0,NW=8192,NB=8224,PW=8256,PB=8288,FW=8320,FB=8352,MW=8384,MB=11456,OW=11552,OB=12576,UW=12608,UB=14656,DW=14720,DB=16768;
static_assert(DB+W==P);
inline void req(bool b,const char*s){if(!b)throw std::runtime_error(s);}
inline Vec linear(const Vec&x,int r,int in,int out,const Vec&p,int w,int b){
 Vec y(r*out);
 for(int j=0;j<r;j++)for(int k=0;k<out;k++){
  float s=0;for(int i=0;i<in;i++)s+=x[j*in+i]*p[w+k*in+i];
  y[j*out+k]=s+(b<0?0:p[b+k]);
 }return y;
}
inline Vec linear_bwd(const Vec&x,const Vec&dy,int r,int in,int out,const Vec&p,Vec&dp,int w,int b){
 Vec dx(r*in,0.f);
 for(int j=0;j<r;j++)for(int k=0;k<out;k++){
  float g=dy[j*out+k];if(b>=0)dp[b+k]+=g;
  for(int i=0;i<in;i++){dp[w+k*in+i]+=g*x[j*in+i];dx[j*in+i]+=g*p[w+k*in+i];}
 }return dx;
}
struct LN{Vec y,xh,inv;};
inline LN norm(const Vec&x,int r,const Vec&p,int w,int b){
 LN a{Vec(r*W),Vec(r*W),Vec(r)};
 for(int j=0;j<r;j++){
  float mean=0,ss=0;for(int c=0;c<W;c++)mean+=x[j*W+c];mean/=W;
  for(int c=0;c<W;c++){float d=x[j*W+c]-mean;ss+=d*d;}
  float inv=1.f/std::sqrt(ss/W+1e-5f);a.inv[j]=inv;
  for(int c=0;c<W;c++){float z=(x[j*W+c]-mean)*inv;a.xh[j*W+c]=z;a.y[j*W+c]=z*p[w+c]+p[b+c];}
 }return a;
}
inline Vec norm_bwd(const LN&a,const Vec&dy,int r,const Vec&p,Vec&dp,int w,int b){
 Vec dx(r*W);
 for(int j=0;j<r;j++){float m1=0,m2=0;
  for(int c=0;c<W;c++){float g=dy[j*W+c],q=g*p[w+c];dp[w+c]+=g*a.xh[j*W+c];dp[b+c]+=g;m1+=q;m2+=q*a.xh[j*W+c];}
  m1/=W;m2/=W;for(int c=0;c<W;c++){float q=dy[j*W+c]*p[w+c];dx[j*W+c]=a.inv[j]*(q-m1-m2*a.xh[j*W+c]);}
 }return dx;
}
inline Vec add(const Vec&a,const Vec&b){req(a.size()==b.size(),"add shape");Vec z(a.size());for(size_t i=0;i<a.size();i++)z[i]=a[i]+b[i];return z;}
inline float gelu(float x){return .5f*x*(1.f+std::erf(x*.7071067811865475f));}
inline float gelu_grad(float x){return .5f*(1.f+std::erf(x*.7071067811865475f))+x*.3989422804014327f*std::exp(-.5f*x*x);}
inline int den(int t){int d=0;for(int s:{1,2,4,8,16,32,64})d+=t>=s;return std::max(1,d);}
struct Mixer {
 virtual ~Mixer()=default;
 virtual Vec forward(const Vec&l,const Vec&v,const Vec&m,int batch,int len)=0;
 virtual void backward(const Vec&l,const Vec&v,const Vec&m,const Vec&du,int batch,int len,Vec&dl,Vec&dv,Vec&dg)=0;
 virtual bool adam(Vec&,const Vec&,Vec&,Vec&,int){return false;}
};
struct CPUMixer: Mixer{
 Vec forward(const Vec&l,const Vec&v,const Vec&m,int batch,int len)override{
  Vec u(batch*len*W);
  for(int b=0;b<batch;b++)for(int t=0;t<len;t++)for(int c=0;c<W;c++){
   int i=(b*len+t)*W+c;float s=0;for(int d:{1,2,4,8,16,32,64})if(d<=t)s+=v[(b*len+t-d)*W+c];
   u[i]=l[i]*(1.f-m[i])+(s/den(t))*m[i];}return u;
 }
 void backward(const Vec&l,const Vec&v,const Vec&m,const Vec&du,int batch,int len,Vec&dl,Vec&dv,Vec&dg)override{
  dl.resize(l.size());dv.resize(l.size());dg.resize(l.size());
  for(int b=0;b<batch;b++)for(int t=0;t<len;t++)for(int c=0;c<W;c++){
   int i=(b*len+t)*W+c;float s=0;for(int d:{1,2,4,8,16,32,64})if(d<=t)s+=v[(b*len+t-d)*W+c];
   float far=s/den(t);dl[i]=du[i]*(1.f-m[i]);float gm=du[i]*far-du[i]*l[i];dg[i]=gm*(1.f-m[i])*m[i];
   float a=0;for(int d:{64,32,16,8,4,2,1})if(t+d<len){int j=(b*len+t+d)*W+c;a+=du[j]*m[j]/den(t+d);}dv[i]=a;
  }
 }
};
struct Model {
 Vec p,pos,m1,m2;Mixer&mix;
 Model(Vec weights,Vec positions,Mixer&backend):p(std::move(weights)),pos(std::move(positions)),m1(P,0.f),m2(P,0.f),mix(backend){req(p.size()==P&&pos.size()==T*W,"model shape");}
 // input each row contains len+1 bytes, final score only last32 targets optional.
 double run(const uint8_t*x,int batch,int len,Vec*gradient,bool suffix=false){
  req(batch>0&&batch<=B&&len>0&&len<=T,"context bounds");int R=batch*len;
  Vec z(R*W);
  for(int b=0;b<batch;b++)for(int t=0;t<len;t++)for(int c=0;c<W;c++)z[(b*len+t)*W+c]=p[E+x[b*(len+1)+t]*W+c]+pos[t*W+c];
  auto n=norm(z,R,p,NW,NB);
  Vec a=linear(n.y,R,W,3*W,p,MW,MB),l(R*W),v(R*W),g(R*W);
  for(int j=0;j<R;j++)for(int c=0;c<W;c++){l[j*W+c]=a[j*3*W+c];v[j*W+c]=a[j*3*W+W+c];g[j*W+c]=1.f/(1.f+std::exp(-a[j*3*W+2*W+c]));}
  Vec u=mix.forward(l,v,g,batch,len);Vec z1=add(z,linear(u,R,W,W,p,OW,OB));
  auto pn=norm(z1,R,p,PW,PB);Vec h=linear(pn.y,R,W,H,p,UW,UB),hact=h;
  for(float&x:hact)x=gelu(x);
  Vec z2=add(z1,linear(hact,R,H,W,p,DW,DB));auto fn=norm(z2,R,p,FW,FB);
  Vec logits=linear(fn.y,R,W,V,p,E,-1);Vec dlogits(gradient?R*V:0);double loss=0;int cnt=0;
  for(int j=0;j<R;j++){
   int b=j/len,t=j%len;if(suffix&&t<len-32)continue;uint8_t target=x[b*(len+1)+t+1];
   auto row=&logits[j*V];float max=*std::max_element(row,row+V),sum=0;for(int k=0;k<V;k++)sum+=std::exp(row[k]-max);
   loss+=double(max)+std::log(sum)-row[target];++cnt;
   if(gradient){for(int k=0;k<V;k++)dlogits[j*V+k]=(std::exp(row[k]-max)/sum-(k==target?1.f:0.f))/R;}
  }
  if(gradient){
   Vec dp(P,0.f);
   auto dfn=linear_bwd(fn.y,dlogits,R,W,V,p,dp,E,-1);auto dz2=norm_bwd(fn,dfn,R,p,dp,FW,FB);
   auto dh=linear_bwd(hact,dz2,R,H,W,p,dp,DW,DB);
   for(size_t i=0;i<dh.size();i++)dh[i]*=gelu_grad(h[i]);
   auto dpn=linear_bwd(pn.y,dh,R,W,H,p,dp,UW,UB);auto dz1=add(dz2,norm_bwd(pn,dpn,R,p,dp,PW,PB));
   auto du=linear_bwd(u,dz1,R,W,W,p,dp,OW,OB);Vec dl,dv,dg;
   mix.backward(l,v,g,du,batch,len,dl,dv,dg);Vec da(R*3*W);
   for(int j=0;j<R;j++)for(int c=0;c<W;c++){da[j*3*W+c]=dl[j*W+c];da[j*3*W+W+c]=dv[j*W+c];da[j*3*W+2*W+c]=dg[j*W+c];}
   auto dn=linear_bwd(n.y,da,R,W,3*W,p,dp,MW,MB);auto dz=add(dz1,norm_bwd(n,dn,R,p,dp,NW,NB));
   for(int b=0;b<batch;b++)for(int t=0;t<len;t++)for(int c=0;c<W;c++)dp[E+x[b*(len+1)+t]*W+c]+=dz[(b*len+t)*W+c];
   *gradient=std::move(dp);
  }return loss/cnt;
 }
 void step(const Vec&dp,int step){
  req(dp.size()==P&&step>0&&step<=160,"step bounds");
  if(mix.adam(p,dp,m1,m2,step))return;
  float decay=1-.002*.01,step_size=.002/(1-std::pow(.9,step)),bc2=std::sqrt(1-std::pow(.999,step));
  for(int j=0;j<P;j++){float x=dp[j];m1[j]+=(x-m1[j])*.1f;m2[j]=m2[j]*.999f+x*x*.001f;p[j]=p[j]*decay-step_size*m1[j]/(std::sqrt(m2[j])/bc2+1e-8f);req(std::isfinite(p[j]),"nonfinite param");}
 }
};
