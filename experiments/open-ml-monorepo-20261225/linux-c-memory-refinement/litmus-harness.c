/* Synthetic user-space C11 atomics only. Not kernel spinlock or LKMM implementation. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <sched.h>
#define N 4096
static pthread_barrier_t outer,inner;
static atomic_uint x,y,r0,r1,inside,overlaps,entries;
static int mode;
static void barrier(pthread_barrier_t *b){int e=pthread_barrier_wait(b);assert(e==0||e==PTHREAD_BARRIER_SERIAL_THREAD);}
static void *worker(void *arg){
 uintptr_t id=(uintptr_t)arg;
 for(unsigned it=0;it<N;it++){
  barrier(&outer);
  if(mode<=1){
   if(!id){atomic_store_explicit(&x,1,memory_order_relaxed);if(mode==1)atomic_thread_fence(memory_order_seq_cst);atomic_store_explicit(&r0,atomic_load_explicit(&y,memory_order_relaxed),memory_order_relaxed);}
   else{atomic_store_explicit(&y,1,memory_order_relaxed);if(mode==1)atomic_thread_fence(memory_order_seq_cst);atomic_store_explicit(&r1,atomic_load_explicit(&x,memory_order_relaxed),memory_order_relaxed);}
  }else if(mode==2){
   if(!id){atomic_store_explicit(&x,1,memory_order_relaxed);atomic_store_explicit(&y,1,memory_order_release);}
   else{unsigned a=atomic_load_explicit(&y,memory_order_acquire);unsigned b=atomic_load_explicit(&x,memory_order_relaxed);atomic_store_explicit(&r0,a,memory_order_relaxed);atomic_store_explicit(&r1,b,memory_order_relaxed);}
  }else if(mode==3){
   unsigned exp=0;while(!atomic_compare_exchange_weak_explicit(&x,&exp,1,memory_order_acquire,memory_order_relaxed)){exp=0;sched_yield();}
   if(atomic_fetch_add_explicit(&inside,1,memory_order_relaxed)!=0)atomic_fetch_add_explicit(&overlaps,1,memory_order_relaxed);
   atomic_fetch_add_explicit(&entries,1,memory_order_relaxed);atomic_fetch_sub_explicit(&inside,1,memory_order_relaxed);atomic_store_explicit(&x,0,memory_order_release);
  }else{
   /* Deliberate broken check-then-set, internal barriers force common observation. */
   unsigned observed=atomic_load_explicit(&x,memory_order_relaxed);assert(observed==0);
   barrier(&inner);atomic_store_explicit(&x,1,memory_order_relaxed);
   if(atomic_fetch_add_explicit(&inside,1,memory_order_relaxed)!=0)atomic_fetch_add_explicit(&overlaps,1,memory_order_relaxed);
   atomic_fetch_add_explicit(&entries,1,memory_order_relaxed);barrier(&inner);
   atomic_fetch_sub_explicit(&inside,1,memory_order_relaxed);
  }
  barrier(&outer);
 }
 return NULL;
}
int main(void){
 const char *names[]={"sb_relaxed","sb_seq_cst_fence","mp_release_acquire","cas_lock","split_mutant"};
 for(mode=0;mode<5;mode++){
  pthread_t t[2];assert(!pthread_barrier_init(&outer,NULL,3));assert(!pthread_barrier_init(&inner,NULL,2));
  atomic_store(&overlaps,0);atomic_store(&entries,0);unsigned hist[2][2]={{0}};
  for(uintptr_t j=0;j<2;j++)assert(!pthread_create(&t[j],NULL,worker,(void*)j));
  for(unsigned i=0;i<N;i++){
   atomic_store(&x,0);atomic_store(&y,0);atomic_store(&r0,0);atomic_store(&r1,0);atomic_store(&inside,0);
   barrier(&outer);barrier(&outer);
   if(mode<=2){unsigned a=atomic_load(&r0),b=atomic_load(&r1);assert(a<=1&&b<=1);hist[a][b]++;}
  }
  for(int j=0;j<2;j++)assert(!pthread_join(t[j],NULL));
  unsigned overlap=atomic_load(&overlaps),entry=atomic_load(&entries);
  if(mode==1)assert(hist[0][0]==0);
  if(mode==2)assert(hist[1][0]==0);
  if(mode==3)assert(overlap==0&&entry==2*N);
  if(mode==4)assert(overlap==N&&entry==2*N);
  printf("%s %u %u %u %u %u overlaps=%u entries=%u\n",names[mode],N,hist[0][0],hist[0][1],hist[1][0],hist[1][1],overlap,entry);
  assert(!pthread_barrier_destroy(&inner));assert(!pthread_barrier_destroy(&outer));
 }
 return 0;
}
