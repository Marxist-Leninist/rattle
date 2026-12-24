// SPDX-License-Identifier: Apache-2.0
//! Host parameter packing for the existing CUDA Driver API. Device pointer liveness is a caller responsibility.
use std::{ffi::c_void,marker::PhantomData};
#[repr(C)]
pub struct DyadicArgs {pub local:u64,pub value:u64,pub mix:u64,pub out:u64,pub n:u32}
pub struct Prepared<'a>{pub grid:u32,pub params:[*mut c_void;5],_live:PhantomData<&'a mut DyadicArgs>}
impl DyadicArgs {
 pub fn prepare(&mut self, capacity:[u64;4])->Option<Prepared<'_>> {
  if self.n==0||self.n>3145728||self.n%3072!=0{return None;}
  let bytes=self.n as u64*4;let ptr=[self.local,self.value,self.mix,self.out];let mut end=[0u64;4];
  for i in 0..4 {if ptr[i]==0||ptr[i]%4!=0||capacity[i]<bytes{return None;}end[i]=ptr[i].checked_add(bytes)?;for j in 0..i{if ptr[i]<end[j]&&ptr[j]<end[i]{return None;}}}
  Some(Prepared{grid:self.n/256,params:[(&mut self.local as *mut u64).cast(),(&mut self.value as *mut u64).cast(),(&mut self.mix as *mut u64).cast(),(&mut self.out as *mut u64).cast(),(&mut self.n as *mut u32).cast()],_live:PhantomData})
 }
}
#[cfg(test)] mod tests{use super::*;fn make()->DyadicArgs{DyadicArgs{local:4096,value:1048576,mix:2097152,out:3145728,n:49152}}
#[test] fn abi(){let cap=[196608;4];let mut a=make();let p=a.prepare(cap).unwrap();assert_eq!(p.grid,192);unsafe{assert_eq!(*(p.params[2] as *const u64),2097152);assert_eq!(*(p.params[4] as *const u32),49152);}let mut a=make();a.n=0;assert!(a.prepare(cap).is_none());let mut a=make();a.n=49151;assert!(a.prepare(cap).is_none());let mut a=make();a.n=3145729;assert!(a.prepare(cap).is_none());let mut a=make();a.out=a.value+4;assert!(a.prepare(cap).is_none());let mut a=make();a.local+=1;assert!(a.prepare(cap).is_none());let mut a=make();a.out=u64::MAX-3;assert!(a.prepare(cap).is_none());let mut a=make();assert!(a.prepare([196607,196608,196608,196608]).is_none());}}
