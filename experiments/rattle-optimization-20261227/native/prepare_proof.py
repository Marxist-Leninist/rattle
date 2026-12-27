#!/usr/bin/env python3
"""Generate standalone strict Rattle guard/index/emission contracts for two proposals."""
import hashlib,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
BASE=Path('/workspace/scratch/7b93f2ef8056/n8192/base')
spec=json.loads((P/'gemm_specs.json').read_text());slots=[s for k in spec['kernels'] for s in k['slots']]
assert len(slots)==416 and [k['n_slots'] for k in spec['kernels']]==[208,208]
source='''// SPDX-License-Identifier: Apache-2.0
// Bounded native GEMM scalar contracts and exact SASS emitter.
// These contracts do not claim complete NVIDIA instruction-level refinement.
#![dialect(Rattle)]
#![targets("x86_64-linux")]
ghost { from RattleIntegers.Integer use negative };

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_admit(batch:i64,m:i64,k:i64,n:i64,ta:i64,tb:i64,threads:i64) -> i64
    ensures exact_admission {
       ((result ≡ pos 0) ⊎ (result ≡ pos 1))
       × (result ≡ pos 1 → (pos 1 ≤ℤ batch × batch ≤ℤ pos 8
          × pos 1 ≤ℤ m × m ≤ℤ pos 128 × pos 1 ≤ℤ k × k ≤ℤ pos 128
          × pos 1 ≤ℤ n × n ≤ℤ pos 128 × pos 0 ≤ℤ ta × ta ≤ℤ pos 1
          × pos 0 ≤ℤ tb × tb ≤ℤ pos 1 × ((threads ≡ pos 128) ⊎ (threads ≡ pos 256))))
    }
{
    if batch < 1 {return 0;} if batch > 8 {return 0;}
    if m < 1 {return 0;} if m > 128 {return 0;}
    if k < 1 {return 0;} if k > 128 {return 0;}
    if n < 1 {return 0;} if n > 128 {return 0;}
    if ta < 0 {return 0;} if ta > 1 {return 0;}
    if tb < 0 {return 0;} if tb > 1 {return 0;}
    if threads == 128 {return 1;}
    if threads == 256 {return 1;}
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_index(b:i64,r:i64,c:i64,rows:i64,cols:i64,trans:i64) -> i64
    ensures exact_index {
      (pos 0 ≤ℤ b × b ≤ℤ pos 7 × pos 1 ≤ℤ rows × rows ≤ℤ pos 128
       × pos 1 ≤ℤ cols × cols ≤ℤ pos 128 × pos 0 ≤ℤ r × r +ℤ pos 1 ≤ℤ rows
       × pos 0 ≤ℤ c × c +ℤ pos 1 ≤ℤ cols × pos 0 ≤ℤ trans × trans ≤ℤ pos 1)
      → ((pos 0 ≤ℤ result × result ≤ℤ pos 131071)
         × (trans ≡ pos 0 → result ≡ b *ℤ (rows *ℤ cols) +ℤ r *ℤ cols +ℤ c)
         × (trans ≡ pos 1 → result ≡ b *ℤ (rows *ℤ cols) +ℤ c *ℤ rows +ℤ r))
    }
{
    if b < 0 {return -1;} if b > 7 {return -1;}
    if rows < 1 {return -1;} if rows > 128 {return -1;}
    if cols < 1 {return -1;} if cols > 128 {return -1;}
    if r < 0 {return -1;} if r >= rows {return -1;}
    if c < 0 {return -1;} if c >= cols {return -1;}
    if trans < 0 {return -1;} if trans > 1 {return -1;}
    let base:i64=b * (rows * cols);
    if trans == 0 {return base + r * cols + c;}
    base + c * rows + r
}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_grid(count:i64,threads:i64) -> i64
    ensures exact_grid {
       (pos 1 ≤ℤ count × count ≤ℤ pos 131072 × ((threads ≡ pos 128) ⊎ (threads ≡ pos 256)))
       → (pos 1 ≤ℤ result × result ≤ℤ pos 1024
          × count ≤ℤ result *ℤ threads
          × (result -ℤ pos 1) *ℤ threads +ℤ pos 1 ≤ℤ count)
    }
{
    if count < 1 {return -1;} if count > 131072 {return -1;}
    if threads == 128 {return (count + 127) / 128;}
    if threads == 256 {return (count + 255) / 256;}
    -1
}
'''
for name,ty,fn in [('ALL_LO','u64',lambda s:s[0]),('ALL_HI_BODY','u64',lambda s:s[1]&((1<<41)-1)),('ALL_CTRL24','u32',lambda s:s[1]>>41)]:
    lines=['    '+', '.join(f'0x{fn(s):016x}' for s in slots[i:i+4])+',' for i in range(0,len(slots),4)]
    source+=f'\nconst {name}: [{ty}; 416] = [\n'+'\n'.join(lines)+'\n];\n'
old=(BASE/'rattle_gpu_fp32_softmax_v2.rt').read_text()
start=old.index('#[total]\nfn write_slot_le');end=old.index('#[unsafe(no_mangle)]',start)
source+=old[start:end].replace('6400','3328').replace('400','208')
source+='''
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_emit_text(kernel_id:i64,out_buf:&mut [u8;3328]) -> u64
    ensures exact_emitted_len {
       (kernel_id ≡ pos 0 → result ≡ 3328) × (kernel_id ≡ pos 1 → result ≡ 3328)
    }
{
    let mut base:usize=0; let mut len:usize=0;
    if kernel_id == 0 {base=0;len=208;}
    else if kernel_id == 1 {base=208;len=208;}
    else {return 0;}
    let mut i:usize=0;
    'loop_emit: while i < len {
        write_slot_le(out_buf,i,ALL_LO[base+i],ALL_HI_BODY[base+i],ALL_CTRL24[base+i]);
        i=i+1;
    }
    (len as u64)*16
}
'''
start=old.index('#[unsafe(no_mangle)]',old.index('// 10. Strict BAR.SYNC'))
end=old.index('#[total]\npub fn main()',start)
source+=old[start:end]+'\n#[total]\npub fn main() {}\n'
(P/'rattle_gemm_native.rt').write_text(source)
oldtheory=(BASE/'GpuFp32SoftmaxV2Theory.antt').read_text()
start=oldtheory.index('  mul-mono-l :');end=oldtheory.index('  -- 5-stage warp',start)
theory='''-- Exact natural-number row-major and transposed addressing lemmas.
from Prim.Native.Nat use suc, zero, ℕ, ◌<◌
from std.Path use refl, subst, subst⁻¹, ◌≡◌
mod _ where
  from Prim.Native.Nat use ◌+◌, ◌-◌, ◌*◌, ◌≤◌
'''+oldtheory[start:end]+'''
  abbrev pub row-major : ℕ → ℕ → ℕ → ℕ → ℕ → ℕ → ℕ
  row-major B R C b r c = b * (R * C) + r * C + c

  pub thm-row-major-in-bounds : (B R C b r c : ℕ)
      → b < B → r < R → c < C → row-major B R C b r c < B * (R * C)
  thm-row-major-in-bounds B R C b r c hb hr hc =
      let inner = thm-batch-offset-in-bounds R C r c hr hc in
      let outer = thm-batch-offset-in-bounds B (R * C) b (r * C + c) hb inner in
      omega

  pub thm-transpose-local-offset : (R C r c : ℕ)
      → r < R → c < C → c * R + r < C * R
  thm-transpose-local-offset R C r c hr hc = thm-batch-offset-in-bounds C R c r hc hr

  pub thm-thread128-index : (block lane : ℕ) → lane < 128 → block * 128 + lane < (block + 1) * 128
  thm-thread128-index block lane hl = omega
  pub thm-thread256-index : (block lane : ℕ) → lane < 256 → block * 256 + lane < (block + 1) * 256
  thm-thread256-index block lane hl = omega
  pub thm-thread128-injective : (b1 b2 l1 l2 : ℕ)
      → l1 < 128 → l2 < 128 → b1 * 128 + l1 ≡ b2 * 128 + l2 → (b1 ≡ b2) × (l1 ≡ l2)
  thm-thread128-injective b1 b2 l1 l2 h1 h2 he = (omega,omega)
  pub thm-thread256-injective : (b1 b2 l1 l2 : ℕ)
      → l1 < 256 → l2 < 256 → b1 * 256 + l1 ≡ b2 * 256 + l2 → (b1 ≡ b2) × (l1 ≡ l2)
  thm-thread256-injective b1 b2 l1 l2 h1 h2 he = (omega,omega)
'''
(P/'GemmNativeTheory.antt').write_text(theory)
builder=(BASE/'build_gpu_fp32_softmax_v2.py').read_text()
builder=builder.replace('rattle_gpu_fp32_softmax_v2','rattle_gemm_native').replace('rattle_sm75_emit_softmax_v2_text','rattle_gemm_emit_text')
builder=builder.replace('GpuFp32SoftmaxV2Theory','GemmNativeTheory').replace('smax_v2','gemm')
builder=builder.replace('s.base + s.len ≤ 2296','s.base + s.len ≤ 416').replace('s.len ≤ 400','s.len ≤ 208')
builder=builder.replace('C.c_uint8 * 6400','C.c_uint8 * 3328').replace('extracted_sass_v2_specs.json','gemm_specs.json')
builder=builder.replace('rattle_v2_','rattle_gemm_').replace('rattle_emitted_v2_meta.json','rattle_gemm_emitted_meta.json')
builder=builder.replace('ALL 12','ALL 2').replace('all 12','all 2').replace('12/12','2/2')
builder=builder.replace('GPU IEEE-754 FP32 Multi-Regime\nSoftmax v2 & Direct sm_75 SASS Emitter Library','bounded native GEMM guard/index library\nand Direct sm_75 SASS Emitter Library')
(P/'build_gemm_native.py').write_text(builder)
receipt={'schema':'rattle-gemm-proof-source-v1','source_scope':'strict scalar geometry/index/grid contracts and bounded byte emitter; AnTT indexing geometry. No complete SASS floating-point arithmetic refinement claim.',
 'slots_total':416,'slots_per_candidate':208,'buffer_bytes':3328,
 'files':{n:{'bytes':(P/n).stat().st_size,'sha256':hashlib.sha256((P/n).read_bytes()).hexdigest()} for n in ['rattle_gemm_native.rt','GemmNativeTheory.antt','build_gemm_native.py','gemm_specs.json']}}
(P/'proof_source_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
