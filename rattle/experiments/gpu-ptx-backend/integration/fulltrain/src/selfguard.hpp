#pragma once
#include <chrono>
#include <cstdint>
#include <set>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <iostream>
struct GuardSnapshot{uint64_t memFreeKiB,processKiB;unsigned boardMiB,gpuUtil,tempC;bool foreign;double elapsed;};
static constexpr uint64_t GIB_KIB=1048576;
inline bool admission(const GuardSnapshot&s){return s.memFreeKiB>=8*GIB_KIB&&s.boardMiB<=256&&s.gpuUtil<=5&&s.tempC<65&&!s.foreign;}
inline bool runtime_guard(const GuardSnapshot&s,bool hybrid){return s.memFreeKiB>=6*GIB_KIB&&s.processKiB<=(hybrid?512ull*1024:64ull*1024)&&s.boardMiB<=1024&&s.tempC<72&&!s.foreign&&s.elapsed<60.0;}
inline int selftest(){
 GuardSnapshot s{8*GIB_KIB,14336,8,0,55,false,0};if(!admission(s)||!runtime_guard(s,false))return 1;
 unsigned n=0;auto bad=[&](GuardSnapshot q,bool a,bool r,bool h=false){if(admission(q)!=a||runtime_guard(q,h)!=r)return false;n++;return true;};
 auto q=s;q.memFreeKiB=8*GIB_KIB-1;if(!bad(q,false,true))return 2;q=s;q.memFreeKiB=6*GIB_KIB-1;if(!bad(q,false,false))return 3;
 q=s;q.boardMiB=257;if(!bad(q,false,true))return 4;q=s;q.boardMiB=1025;if(!bad(q,false,false))return 5;
 q=s;q.tempC=65;if(!bad(q,false,true))return 6;q=s;q.tempC=72;if(!bad(q,false,false))return 7;
 q=s;q.gpuUtil=6;if(!bad(q,false,true))return 8;q=s;q.foreign=true;if(!bad(q,false,false))return 9;
 q=s;q.processKiB=65537;if(!bad(q,true,false))return 10;if(!bad(q,true,true,true))return 11;
 q=s;q.processKiB=512*1024+1;if(!bad(q,true,false,true))return 12;q=s;q.elapsed=60;if(!bad(q,true,false))return 13;
 std::cout<<"SELF_GUARD_PASS cases="<<n<<" startup>=8GiB runtime>=6GiB temp<72C no_foreign_compute no_process_kill\n";return 0;
}
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <shlobj.h>
#include <cstring>
#define NV_CALL __cdecl
class DeviceGuard{
 using Handle=void*;HMODULE lib=nullptr;Handle gpu=nullptr;
 struct Mem{unsigned long long total,free,used;};struct Util{unsigned gpu,memory;};struct Proc{unsigned pid;unsigned long long used;unsigned gi,ci;};
 int(NV_CALL *init)()=nullptr;int(NV_CALL *shutdown)()=nullptr;int(NV_CALL *handle)(unsigned,Handle*)=nullptr;int(NV_CALL *memory)(Handle,Mem*)=nullptr;int(NV_CALL *util)(Handle,Util*)=nullptr;int(NV_CALL *temp)(Handle,unsigned,unsigned*)=nullptr;int(NV_CALL *procs)(Handle,unsigned*,Proc*)=nullptr;int(NV_CALL *name)(Handle,char*,unsigned)=nullptr;
 std::set<unsigned> baseline;bool hybrid;std::chrono::steady_clock::time_point start;
 template<class F> void sym(F&out,const char*n){auto p=GetProcAddress(lib,n);if(!p)throw std::runtime_error(std::string("NVML missing ")+n);std::memcpy(&out,&p,sizeof(out));}
 void chk(int rc,const char*n){if(rc)throw std::runtime_error(std::string("NVML ")+n+" rc="+std::to_string(rc));}
 std::set<unsigned> list(){Proc p[256]{};unsigned n=256;chk(procs(gpu,&n,p),"compute process list");if(n>256)throw std::runtime_error("compute process list overflow");std::set<unsigned> ids;for(unsigned i=0;i<n;i++)ids.insert(p[i].pid);return ids;}
 GuardSnapshot read(bool checkForeign){
  MEMORYSTATUSEX m{};m.dwLength=sizeof(m);if(!GlobalMemoryStatusEx(&m))throw std::runtime_error("host memory");
  PROCESS_MEMORY_COUNTERS r{};r.cb=sizeof(r);if(!GetProcessMemoryInfo(GetCurrentProcess(),&r,sizeof(r)))throw std::runtime_error("process RSS");
  Mem g{};Util u{};unsigned c=0;chk(memory(gpu,&g),"memory");chk(util(gpu,&u),"util");chk(temp(gpu,0,&c),"temperature");
  auto current=list();bool foreign=false;for(auto p:current)if(p!=GetCurrentProcessId()&&!baseline.count(p))foreign=true;
  if(g.total<5ull*1024*1024*1024||g.total>7ull*1024*1024*1024)throw std::runtime_error("unexpected GPU capacity");
  return {m.ullAvailPhys/1024,r.PeakWorkingSetSize/1024,unsigned((g.used+1048575)/1048576),u.gpu,c,checkForeign&&foreign,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()};
 }
 public:
 unsigned peakMiB=0,maxC=0;uint64_t peakKiB=0;
 DeviceGuard(bool h):hybrid(h),start(std::chrono::steady_clock::now()){
  lib=LoadLibraryExA("nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
  if(!lib){char programFiles[MAX_PATH]{};
   if(SUCCEEDED(SHGetFolderPathA(nullptr,CSIDL_PROGRAM_FILES,nullptr,SHGFP_TYPE_CURRENT,programFiles))){
    std::string path=std::string(programFiles)+"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
    lib=LoadLibraryExA(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
   }
  }
  if(!lib)throw std::runtime_error("verified system NVML unavailable");
  sym(init,"nvmlInit_v2");sym(shutdown,"nvmlShutdown");sym(handle,"nvmlDeviceGetHandleByIndex_v2");sym(memory,"nvmlDeviceGetMemoryInfo");sym(util,"nvmlDeviceGetUtilizationRates");sym(temp,"nvmlDeviceGetTemperature");sym(procs,"nvmlDeviceGetComputeRunningProcesses_v3");sym(name,"nvmlDeviceGetName");
  chk(init(),"init");chk(handle(0,&gpu),"handle");char model[96]{};chk(name(gpu,model,sizeof(model)),"name");if(std::string(model).find("RTX 2060")==std::string::npos)throw std::runtime_error("unexpected device");baseline=list();
  if(!SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS)||!SetProcessAffinityMask(GetCurrentProcess(),1))throw std::runtime_error("self CPU affinity/priority");
  auto s=read(false);if(!admission(s))throw std::runtime_error("initial resource admission refused");
  Sleep(1000);s=read(true);if(!admission(s))throw std::runtime_error("second resource admission refused");check();std::cerr<<"SELF_GUARD_ADMITTED memFreeKiB="<<s.memFreeKiB<<" gpuMiB="<<s.boardMiB<<" tempC="<<s.tempC<<" baselineComputePIDs="<<baseline.size()<<"\n";
 }
 ~DeviceGuard(){if(shutdown)shutdown();if(lib)FreeLibrary(lib);}
 void check(){auto s=read(true);peakMiB=std::max(peakMiB,s.boardMiB);maxC=std::max(maxC,s.tempC);peakKiB=std::max(peakKiB,s.processKiB);if(!runtime_guard(s,hybrid))throw std::runtime_error("self guard resource refusal mem="+std::to_string(s.memFreeKiB)+" board="+std::to_string(s.boardMiB)+" temp="+std::to_string(s.tempC)+" foreign="+std::to_string(s.foreign));}
};
#else
class DeviceGuard{public:unsigned peakMiB=0,maxC=0;uint64_t peakKiB=0;explicit DeviceGuard(bool){}void check(){}};
#endif
