// CUDA C++ remaining neural model ops. Rattle machine code handles dyadic mixer,
// its backward and AdamW. This CUDA file is not claimed formally proved.
#define G __attribute__((global))
#define D __attribute__((device)) __attribute__((always_inline)) inline
using U=unsigned;
D U gid(){U t,b,d;asm("mov.u32 %0, %%tid.x;":"=r"(t));asm("mov.u32 %0, %%ctaid.x;":"=r"(b));asm("mov.u32 %0, %%ntid.x;":"=r"(d));return b*d+t;}
D float exp1(float x){float y,r;y=x*1.4426950408889634f;asm("ex2.approx.f32 %0, %1;":"=f"(r):"f"(y));return r;}
D float log1(float x){float y;asm("lg2.approx.f32 %0, %1;":"=f"(y):"f"(x));return y*.6931471805599453f;}
D float sqr(float x){return __builtin_sqrtf(x);}
D float erf1(float x){float a=x<0?-x:x;float t=1.f/(1.f+.3275911f*a);float p=(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-.284496736f)*t+.254829592f)*t;float r=1.f-p*exp1(-a*a);return x<0?-r:r;}
D bool dims(U r,U c){return r>0&&r<=1536&&c>0&&c<=256;}
extern "C" G void embedding(const unsigned char*x,const float*p,const float*pos,float*z,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=b*t*32)return;U row=i/32,c=i%32,bb=row/t,tt=row%t;z[i]=p[x[bb*(t+1)+tt]*32+c]+pos[tt*32+c];}
extern "C" G void norm_f(const float*x,const float*p,float*y,float*xh,float*inv,U r,U w,U bias){U j=gid();if(!dims(r,32)||j>=r||w+32>16800||bias+32>16800)return;float mean=0,ss=0;for(U c=0;c<32;c++)mean+=x[j*32+c];mean/=32;for(U c=0;c<32;c++){float a=x[j*32+c]-mean;ss+=a*a;}float q=1.f/sqr(ss/32+1e-5f);inv[j]=q;for(U c=0;c<32;c++){float a=(x[j*32+c]-mean)*q;xh[j*32+c]=a;y[j*32+c]=a*p[w+c]+p[bias+c];}}
extern "C" G void norm_dx(const float*xh,const float*inv,const float*dy,const float*p,float*dx,U r,U w){U j=gid();if(!dims(r,32)||j>=r||w+32>16800)return;float m1=0,m2=0;for(U c=0;c<32;c++){float a=dy[j*32+c]*p[w+c];m1+=a;m2+=a*xh[j*32+c];}m1/=32;m2/=32;for(U c=0;c<32;c++){float a=dy[j*32+c]*p[w+c];dx[j*32+c]=inv[j]*(a-m1-m2*xh[j*32+c]);}}
extern "C" G void norm_dp(const float*xh,const float*dy,float*dp,U r,U w,U bias){U c=gid();if(!dims(r,32)||c>=32||w+32>16800||bias+32>16800)return;float a=0,b=0;for(U j=0;j<r;j++){float g=dy[j*32+c];a+=g*xh[j*32+c];b+=g;}dp[w+c]+=a;dp[bias+c]+=b;}
extern "C" G void linear_f(const float*x,const float*p,float*y,U r,U in,U out,U w,U bias){U i=gid();if(!dims(r,in)||!dims(r,out)||i>=r*out||w+in*out>16800||(bias!=0xffffffffu&&bias+out>16800))return;U j=i/out,k=i%out;float s=0;for(U c=0;c<in;c++)s+=x[j*in+c]*p[w+k*in+c];y[i]=s+(bias==0xffffffffu?0.f:p[bias+k]);}
extern "C" G void linear_dx(const float*dy,const float*p,float*dx,U r,U in,U out,U w){U i=gid();if(!dims(r,in)||!dims(r,out)||i>=r*in||w+in*out>16800)return;U j=i/in,c=i%in;float s=0;for(U k=0;k<out;k++)s+=dy[j*out+k]*p[w+k*in+c];dx[i]=s;}
extern "C" G void linear_dp(const float*x,const float*dy,float*dp,U r,U in,U out,U w){U i=gid();if(!dims(r,in)||!dims(r,out)||i>=in*out||w+in*out>16800)return;U k=i/in,c=i%in;float s=0;for(U j=0;j<r;j++)s+=dy[j*out+k]*x[j*in+c];dp[w+i]+=s;}
extern "C" G void linear_db(const float*dy,float*dp,U r,U out,U bias){U k=gid();if(!dims(r,out)||k>=out||bias+out>16800)return;float s=0;for(U j=0;j<r;j++)s+=dy[j*out+k];dp[bias+k]+=s;}
extern "C" G void split_mix(const float*a,float*l,float*v,float*m,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=49152)return;U bb=i/(96*32),tt=(i/32)%96,c=i%32;if(bb>=b||tt>=t){l[i]=v[i]=m[i]=0;return;}U j=(bb*t+tt)*96+c;l[i]=a[j];v[i]=a[j+32];m[i]=1.f/(1.f+exp1(-a[j+64]));}
extern "C" G void crop_mix(const float*u,float*y,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=b*t*32)return;U row=i/32,c=i%32,bb=row/t,tt=row%t;y[i]=u[(bb*96+tt)*32+c];}
extern "C" G void pad_grad(const float*du,float*out,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=49152)return;U bb=i/(96*32),tt=(i/32)%96,c=i%32;if(bb>=b||tt>=t)out[i]=0;else out[i]=du[(bb*t+tt)*32+c];}
extern "C" G void join_grad(const float*l,const float*v,const float*g,float*a,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=b*t*32)return;U row=i/32,c=i%32,bb=row/t,tt=row%t,j=(bb*96+tt)*32+c;a[row*96+c]=l[j];a[row*96+c+32]=v[j];a[row*96+c+64]=g[j];}
extern "C" G void add2(const float*a,const float*b,float*c,U n){U i=gid();if(n>49152||i>=n)return;c[i]=a[i]+b[i];}
extern "C" G void gelu_f(const float*h,float*y,U n){U i=gid();if(n>98304||i>=n)return;float x=h[i];y[i]=.5f*x*(1.f+erf1(x*.7071067811865475f));}
extern "C" G void gelu_b(const float*h,float*dy,U n){U i=gid();if(n>98304||i>=n)return;float x=h[i];dy[i]*=.5f*(1.f+erf1(x*.7071067811865475f))+x*.3989422804014327f*exp1(-.5f*x*x);}
extern "C" G void ce(const float*y,const unsigned char*x,float*dy,float*rowloss,U b,U t,U train,U suffix){U j=gid();if(b==0||b>16||t==0||t>96||j>=b*t)return;U bb=j/t,tt=j%t;float max=y[j*256];for(U k=1;k<256;k++)if(y[j*256+k]>max)max=y[j*256+k];float sum=0;for(U k=0;k<256;k++)sum+=exp1(y[j*256+k]-max);U target=x[bb*(t+1)+tt+1];rowloss[j]=suffix&&tt<t-32?0.f:max+log1(sum)-y[j*256+target];if(train)for(U k=0;k<256;k++)dy[j*256+k]=(exp1(y[j*256+k]-max)/sum-(k==target?1.f:0.f))/(b*t);}
extern "C" G void embed_dp(const unsigned char*x,const float*dz,float*dp,U b,U t){U i=gid();if(b==0||b>16||t==0||t>96||i>=8192)return;U token=i/32,c=i%32;float s=0;for(U j=0;j<b*t;j++)if(x[(j/t)*(t+1)+j%t]==token)s+=dz[j*32+c];dp[i]+=s;}
extern "C" G void fill(float*x,U n,float value){U i=gid();if(n>393216||i>=n)return;x[i]=value;}
extern "C" G void verify_adam(const float*p,const float*m,const float*v,unsigned*bad,U n){U i=gid();if(n!=16800||i>=n)return;float a=p[i],b=m[i],c=v[i];if(!(a<=3.402823466e38f&&a>=-3.402823466e38f&&b<=3.402823466e38f&&b>=-3.402823466e38f&&c>=0&&c<=3.402823466e38f)){unsigned ignored;asm volatile("atom.global.or.b32 %0, [%1], 1;":"=r"(ignored):"l"(bad):"memory");}}
