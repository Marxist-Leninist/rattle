#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Structural audit of one pinned dyadic PTX lowering; not an operational proof of PTX/JIT."""
import pathlib,sys
D=(1,2,4,8,16,32,64)

def audit(s):
 lines=[x.strip() for x in s.splitlines() if x.strip()]
 start=lines.index('ld.param.u32 %r0, [n];')
 expected=['ld.param.u32 %r0, [n];','setp.eq.u32 %p0, %r0, 0;','@%p0 bra EXIT;', 'setp.ge.u32 %p0, %r0, 3145729;','@%p0 bra EXIT;','rem.u32 %r1, %r0, 3072;','setp.ne.u32 %p0, %r1, 0;','@%p0 bra EXIT;','mov.u32 %r2, %ctaid.x;','setp.ge.u32 %p0, %r2, 12288;','@%p0 bra EXIT;','mov.u32 %r3, %tid.x;','mad.lo.u32 %r4, %r2, 256, %r3;','setp.ge.u32 %p0, %r4, %r0;','@%p0 bra EXIT;','div.u32 %r5, %r4, 32;','rem.u32 %r5, %r5, 96;']
 expected += [f'ld.param.u64 %rd{i}, [{p}_ptr];' for i,p in enumerate(('local','value','mix','out'))]
 expected += ['mul.wide.u32 %rd4, %r4, 4;','mov.u32 %r6, 0;','mov.f32 %f0, 0f00000000;']
 for d in D:
  expected += [f'setp.lt.u32 %p0, %r5, {d};',f'@%p0 bra D{d};',f'sub.u32 %r7, %r4, {d*32};','mul.wide.u32 %rd5, %r7, 4;','add.u64 %rd6, %rd1, %rd5;','ld.global.f32 %f1, [%rd6];','add.rn.f32 %f0, %f0, %f1;','add.u32 %r6, %r6, 1;',f'D{d}:']
 expected += ['setp.ne.u32 %p0, %r6, 0;','@%p0 bra DIVIDE;','mov.u32 %r6, 1;','DIVIDE:','cvt.rn.f32.s32 %f2, %r6;','div.rn.f32 %f0, %f0, %f2;','add.u64 %rd6, %rd0, %rd4;','ld.global.f32 %f3, [%rd6];','add.u64 %rd6, %rd2, %rd4;','ld.global.f32 %f4, [%rd6];','mov.f32 %f5, 0f3f800000;','sub.rn.f32 %f5, %f5, %f4;','mul.rn.f32 %f3, %f3, %f5;','mul.rn.f32 %f0, %f0, %f4;','add.rn.f32 %f0, %f3, %f0;','add.u64 %rd6, %rd3, %rd4;','st.global.f32 [%rd6], %f0;','EXIT:','ret;','}']
 prefix=['.version 7.5','.target sm_75','.address_size 64','.visible .entry dyadic_mixer_f32_t96_w32(',' .param .u64 local_ptr,',' .param .u64 value_ptr,',' .param .u64 mix_ptr,',' .param .u64 out_ptr,',' .param .u32 n',')','.reqntid 256, 1, 1','{','.reg .pred %p<1>;','.reg .u32 %r<8>;','.reg .u64 %rd<7>;','.reg .f32 %f<6>;']
 assert lines[:start]==[x.strip() for x in prefix] and lines[start:]==expected,'unexpected ABI/lowering'
 checks=0
 for b in (0,1,15,1023):
  for t in range(96):
   for w in range(32):
    i=(b*96+t)*32+w
    for d in D:
     if d<=t:assert 0<=i-d*32<i and i-d*32==(b*96+t-d)*32+w and (i-d*32)//3072==b and (i-d*32)%32==w
     checks+=1
 for b in range(1,1025):assert (b*3072)//256==b*12
 return checks

if __name__=='__main__':
 s=pathlib.Path(sys.argv[1]).read_text();print('PTX structural exact; index cases',audit(s),'grid cases 1024')
 for a,b in [('sub.u32 %r7, %r4, 32;','sub.u32 %r7, %r4, 0;'),('setp.lt.u32 %p0, %r5, 64;','setp.lt.u32 %p0, %r5, 63;'),('mul.rn.f32 %f0, %f0, %f4;','add.rn.f32 %f0, %f0, %f4;')]:
  assert a in s
  try:audit(s.replace(a,b,1))
  except AssertionError:pass
  else:raise RuntimeError('mutant accepted')
 print('3/3 structural mutants rejected')
