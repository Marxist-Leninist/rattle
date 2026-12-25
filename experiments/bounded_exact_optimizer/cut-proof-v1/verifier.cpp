// Independent exact proof checker for cut-proof-v1; no optimization search.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <limits>
struct Error:std::runtime_error{using std::runtime_error::runtime_error;};
static void need(bool x,const char* msg){if(!x)throw Error(msg);}
static uint64_t get(const std::vector<uint8_t>&b,size_t o,unsigned n){need(n<=8&&o<=b.size()&&n<=b.size()-o,"truncated");uint64_t v=0;for(unsigned k=0;k<n;k++)v|=uint64_t(b[o+k])<<(8*k);return v;}
struct Graph {
 int n,k,fix; uint64_t edge[22][22]{}; std::vector<int>order;
 explicit Graph(const std::vector<uint8_t>&b){
  need(b.size()>=6&&b[0]==2,"header");n=b[1];k=b[2];fix=b[3];auto ne=get(b,4,2);
  need(n>=2&&n<=22&&fix<=1&&k<=n-fix&&ne<=231&&b.size()==6+6*ne,"geometry");
  bool seen[22][22]{};uint64_t degree[22]{};
  for(size_t j=0;j<ne;j++){int x=b[6+6*j],y=b[7+6*j];auto w=get(b,8+6*j,4);need(x<y&&y<n&&w<=1000000&&!seen[x][y],"edge");seen[x][y]=true;edge[x][y]=edge[y][x]=w;degree[x]+=w;degree[y]+=w;}
  for(int i=fix;i<n;i++)order.push_back(i);
  std::sort(order.begin(),order.end(),[&](int x,int y){return degree[x]!=degree[y]?degree[x]>degree[y]:x<y;});
 }
 uint64_t score(uint64_t mask)const{uint64_t v=0;for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(((mask>>i)^(mask>>j))&1U)v+=edge[i][j];return v;}
};
struct Check {
 const Graph&g;const std::vector<uint8_t>&p;uint64_t optimum,nodes,pos=0,counts[4]{};
 std::array<int,22>a;
 Check(const Graph&g0,const std::vector<uint8_t>&p0):g(g0),p(p0){
  need(p.size()>=25&&p[0]==0,"result header");optimum=get(p,1,8);auto mask=get(p,9,8);nodes=get(p,17,8);
  need(nodes>=1&&nodes<=250000&&p.size()==25+(nodes+3)/4,"proof length");
  need(!(mask>>g.n)&&(!g.fix||!(mask&1U))&&__builtin_popcountll(mask)==g.k,"incumbent feasibility");
  need(g.score(mask)==optimum,"incumbent objective");
  if(nodes%4)need((p.back()>>(2*(nodes%4)))==0,"padding");
  a.fill(-1);if(g.fix)a[0]=0;
 }
 // Three independently checked combinatorial bounds: each pending crossing edge
 // counted once from either side. Cardinality-constrained top-k relative gains.
 uint64_t upper(unsigned k)const{
  int64_t fixed=0,pending=0,base=0,dsum=0;std::vector<int64_t>d,plus,minus;
  for(int i=0;i<g.n;i++){
   if(a[i]>=0){for(int j=i+1;j<g.n;j++)if(a[j]>=0&&a[j]!=a[i])fixed+=g.edge[i][j];continue;}
   int64_t z0=0,z1=0,u=0;
   for(int j=0;j<g.n;j++){
    auto w=int64_t(g.edge[i][j]);
    if(a[j]==0)z1+=w;else if(a[j]==1)z0+=w;else{u+=w;if(i<j)pending+=w;}
   }
   base+=z0;dsum+=u;d.push_back(z1-z0);plus.push_back(z1-z0+u);minus.push_back(z1-z0-u);
  }
  auto top=[k](std::vector<int64_t> x){need(k<=x.size(),"cardinality");std::partial_sort(x.begin(),x.begin()+k,x.end(),std::greater<int64_t>());return std::accumulate(x.begin(),x.begin()+k,int64_t(0));};
  auto u1=fixed+base+top(d)+pending,u2=fixed+base+top(plus),u3=fixed+base+dsum+top(minus);
  need(u1>=0&&u2>=0&&u3>=0,"arithmetic");
  return uint64_t(std::min({u1,u2,u3}));
 }
 void walk(unsigned depth,unsigned used){
  need(pos<nodes,"missing child");unsigned code=(p[25+pos/4]>>(2*(pos%4)))&3U;pos++;counts[code]++;
  auto rem=g.order.size()-depth;bool possible=used<=unsigned(g.k)&&unsigned(g.k)<=used+rem;
  if(code==0){need(!possible,"false infeasibility");return;}
  need(possible,"uncovered infeasibility");
  if(code==1){need(upper(g.k-used)<=optimum,"false bound");return;}
  if(code==2){need(rem==0,"incomplete leaf");uint64_t mask=0;for(int i=0;i<g.n;i++)if(a[i]==1)mask|=uint64_t(1)<<i;need(g.score(mask)<=optimum,"better feasible leaf");return;}
  need(rem>0,"invalid split");int i=g.order[depth];need(a[i]==-1,"duplicate variable split");
  a[i]=0;walk(depth+1,used);a[i]=1;walk(depth+1,used+1);a[i]=-1;
 }
 void check(){walk(0,0);need(pos==nodes,"extra tree data");}
};
static bool read_frame(std::vector<uint8_t>&v){uint8_t h[4];if(!std::cin.read(reinterpret_cast<char*>(h),4))return false;uint32_t n=uint32_t(h[0])|uint32_t(h[1])<<8|uint32_t(h[2])<<16|uint32_t(h[3])<<24;need(n&&n<=100000,"frame");v.resize(n);return bool(std::cin.read(reinterpret_cast<char*>(v.data()),n));}
int main(){
 std::vector<uint8_t>b,p;
 while(true){try{if(!read_frame(b))return 0;if(!read_frame(p))return 2;Graph g(b);Check c(g,p);c.check();std::cout.put(char(0));std::cout.flush();}
 catch(const std::exception&e){std::cout.put(char(1));std::cout.flush();std::cerr<<e.what()<<"\n";}}
}
