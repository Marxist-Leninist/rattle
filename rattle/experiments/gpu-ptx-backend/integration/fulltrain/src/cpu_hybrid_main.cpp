#include "model.hpp"
#include "cuda_hybrid.hpp"
#include "selfguard.hpp"
#include <memory>
#include <array>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <string>
#ifdef _WIN32
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
template<class T>std::vector<T> load(const std::string&n,size_t count){std::ifstream f(n,std::ios::binary);req(bool(f),n.c_str());std::vector<T>x(count);f.read((char*)x.data(),count*sizeof(T));req(f.gcount()==std::streamsize(count*sizeof(T))&&f.peek()==EOF,"file length");return x;}
void save(std::string n,const Vec&v){std::ofstream f(n,std::ios::binary|std::ios::trunc);req(bool(f),"write");f.write((const char*)v.data(),v.size()*4);req(bool(f),"write");}
uint64_t rss(){
 #ifdef _WIN32
 PROCESS_MEMORY_COUNTERS x{};x.cb=sizeof(x);req(GetProcessMemoryInfo(GetCurrentProcess(),&x,sizeof(x))!=0,"memory");return x.PeakWorkingSetSize/1024;
 #else
 struct rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss;
 #endif
}
int main(int argc,char**argv){try{
 if(argc==2 && std::string(argv[1])=="--guard-self-test")return selftest();
 req(argc==5,"mode cpu/hybrid, train file, heldout file, steps 1/160");std::string mode=argv[1];int steps=std::stoi(argv[4]);req((mode=="cpu"||mode=="hybrid")&&(steps==1||steps==160),"args");
 auto t0=std::chrono::steady_clock::now();DeviceGuard guard(mode=="hybrid");std::unique_ptr<Mixer> backend;
 if(mode=="cpu")backend=std::make_unique<CPUMixer>();else backend=std::make_unique<GPUMixer>();
 Model m(load<float>("weights.f32",P),load<float>("pos.f32",T*W),*backend);
 auto x=load<uint8_t>(argv[2],160*B*(T+1));auto held=load<uint8_t>(argv[3],72*96);
 auto t=std::chrono::steady_clock::now();double setup=std::chrono::duration<double>(t-t0).count(),loss0=0,last=0,warm=0;
 for(int i=0;i<steps;i++){guard.check();
  Vec g;last=m.run(x.data()+i*B*(T+1),B,T,&g);if(i==0){loss0=last;if(steps==1)save(mode+"-gradient.f32",g);}m.step(g,i+1);guard.check();
  if(i==15)warm=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
 }
 double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
 save(mode+"-final.f32",m.p);if(steps==1){save(mode+"-adam-m.f32",m.m1);save(mode+"-adam-v.f32",m.m2);}
 std::array<int,3> sizes={32,32,8};std::array<double,3>val{};int off=0;
 for(int k=0;k<3;k++){double sum=0;for(int i=0;i<sizes[k];i+=8){guard.check();sum+=m.run(held.data()+(off+i)*96,8,95,nullptr,true)*8;guard.check();}val[k]=sum/sizes[k]/std::log(2.);off+=sizes[k];}
 std::cout<<std::setprecision(10)<<"mode="<<mode<<" steps="<<steps<<" setup_sec="<<setup<<" train_sec="<<elapsed<<" first16_sec="<<warm<<" bytes_s="<<steps*B*T/elapsed<<" loss0_bpb="<<loss0/std::log(2.)<<" final_bpb="<<last/std::log(2.)<<" held_source="<<val[0]<<" held_release="<<val[1]<<" held_license="<<val[2]<<" held_macro="<<(val[0]+val[1]+val[2])/3<<" peakRSSKiB="<<rss();
 if(auto*g=dynamic_cast<GPUMixer*>(backend.get()))std::cout<<" GPU_calls_forward="<<g->callsf<<" GPU_calls_backward="<<g->callsb<<" GPU_calls_adam="<<g->callsa<<" HtoD_bytes="<<g->upload<<" DtoH_bytes="<<g->download<<" GPU_launch_sync_sec="<<g->gpu_wall;
 std::cout<<" guard_peak_board_MiB="<<guard.peakMiB<<" guard_max_temp_C="<<guard.maxC<<" guard_peak_process_KiB="<<guard.peakKiB<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
