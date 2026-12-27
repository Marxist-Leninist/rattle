#!/usr/bin/env python3
"""Append one isolated candidate without changing any original SASS word."""
import argparse, hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument("--base",type=Path,default=ROOT/"base")
ap.add_argument("--out",type=Path,default=ROOT/"candidate")
args=ap.parse_args()
BASE=args.base; OUT=args.out
original=(BASE/"rattle_gpu_fp32_softmax_v2.rt").read_text()
specs=json.loads((BASE/"extracted_sass_v2_specs.json").read_text())
candidate=json.loads((OUT/"candidate_specs.json").read_text())
assert candidate["id"]==12 and candidate["n_slots"]==640 and candidate["text_bytes"]==10240
oldslots=[s for k in specs["kernels"] for s in k["slots"]]
assert len(oldslots)==2296
allslots=oldslots+candidate["slots"]
arrays={"ALL_LO":(0,lambda s:s[0]),"ALL_HI_BODY":(1,lambda s:s[1]&((1<<41)-1)),"ALL_CTRL24":(2,lambda s:s[1]>>41)}
source=original
for name,(idx,fn) in arrays.items():
    pattern=rf"const {name}: \[(u64|u32); 2296\] = \[(.*?)\n\];"
    m=re.search(pattern,source,re.S); assert m
    values=[int(v,16) for v in re.findall(r"0x[0-9a-f]+",m.group(2))]
    assert values==[fn(s) for s in oldslots],name
    width=6 if idx==2 else 16
    lines=["    "+", ".join(f"0x{fn(s):0{width}x}" for s in allslots[j:j+4])+"," for j in range(0,len(allslots),4)]
    declaration=f"const {name}: [{m.group(1)}; {len(allslots)}] = [\n"+"\n".join(lines)+"\n];"
    source=source[:m.start()]+declaration+source[m.end():]
source=source.replace("&mut [u8; 6400]","&mut [u8; 10240]").replace("slot_idx < 400","slot_idx < 640")
source=source.replace("× (kernel_id ≡ pos 11 → result ≡ 3200)","× (kernel_id ≡ pos 11 → result ≡ 3200)\n        × (kernel_id ≡ pos 12 → result ≡ 10240)")
needle="    else if kernel_id == 11 { base = 2096; len = 200; }"
assert source.count(needle)==1
source=source.replace(needle,needle+"\n    else if kernel_id == 12 { base = 2296; len = 640; }")
guard='''
// Experimental opt-in guard. Flags represent host-checked tensor properties;
// this scalar contract does not independently prove the caller's tensor facts.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_sm75_n8192_admit(
    n: i64, b: i64, input_aligned16: i64, output_aligned16: i64,
    causal: i64, contiguous: i64, nonaliasing: i64
) -> i64
    ensures exact_admission {
        ((result ≡ pos 0) ⊎ (result ≡ pos 1))
        × (result ≡ pos 1 → (n ≡ pos 8192 × pos 1 ≤ℤ b × b ≤ℤ pos 128
             × input_aligned16 ≡ pos 1 × output_aligned16 ≡ pos 1
             × causal ≡ pos 0 × contiguous ≡ pos 1 × nonaliasing ≡ pos 1))
        × ((n ≡ pos 8192 × pos 1 ≤ℤ b × b ≤ℤ pos 128
             × input_aligned16 ≡ pos 1 × output_aligned16 ≡ pos 1
             × causal ≡ pos 0 × contiguous ≡ pos 1 × nonaliasing ≡ pos 1) → result ≡ pos 1)
    }
{
    if n != 8192 { return 0; }
    if b < 1 { return 0; }
    if b > 128 { return 0; }
    if input_aligned16 != 1 { return 0; }
    if output_aligned16 != 1 { return 0; }
    if causal != 0 { return 0; }
    if contiguous != 1 { return 0; }
    if nonaliasing != 1 { return 0; }
    1
}

'''
source=source.replace("#[total]\npub fn main()",guard+"#[total]\npub fn main()")
source="// ISOLATED N8192 EXPERIMENT: original IDs0..11 and selector unchanged; ID12 opt-in only.\n"+source
(OUT/"rattle_gpu_fp32_softmax_v2.rt").write_text(source)
theory=(BASE/"GpuFp32SoftmaxV2Theory.antt").read_text()
needle="  pub thm-blk256-v4-4096-injective"
extra='''  -- Isolated exact N8192 candidate: eight float4 vectors per thread.
  pub thm-blk256-v4-8192-coverage : (t tid k : ℕ)
      → t < 8 → tid < 256 → k < 4 → t * 1024 + tid * 4 + k < 8192
  thm-blk256-v4-8192-coverage t tid k ht htid hk = omega

  -- Admission caps B at128: row-element arithmetic stays below2^20,
  -- and byte offsets below2^22; both fit the PTX u32 row arithmetic.
  pub thm-n8192-admitted-element-offset : (b c : ℕ)
      → b < 128 → c < 8192 → b * 8192 + c < 1048576
  thm-n8192-admitted-element-offset b c hb hc = omega

  pub thm-n8192-admitted-byte-offset : (b c : ℕ)
      → b < 128 → c < 8192 → 4 * (b * 8192 + c) < 4194304
  thm-n8192-admitted-byte-offset b c hb hc = omega

'''
assert theory.count(needle)==1
theory=theory.replace(needle,extra+needle)
(OUT/"GpuFp32SoftmaxV2Theory.antt").write_text(theory)
builder=(BASE/"build_gpu_fp32_softmax_v2.py").read_text()
builder=builder.replace("s.base + s.len ≤ 2296","s.base + s.len ≤ 2936").replace("s.len ≤ 400","s.len ≤ 640")
builder=builder.replace("C.c_uint8 * 6400","C.c_uint8 * 10240").replace("12/12","13/13")
builder=builder.replace("ALL 12","ALL 13").replace("all 12","all 13")
(OUT/"build_gpu_fp32_softmax_v2.py").write_text(builder)
specs["kernels"].append(candidate); specs["total_slots"]=len(allslots)
specs["candidate_execution_status"]="offline assembled only; original smoke records apply exclusively to original twelve kernels"
(OUT/"extracted_sass_v2_specs.json").write_text(json.dumps(specs,indent=2)+"\n")
# Production selector text is byte-identical, including its old N8192 fallback.
def selector(s): return s[s.index('pub extern "C" fn rattle_sm75_dispatch_regime'):s.index('// 9. ')] if '// 9. ' in s else s[s.index('pub extern "C" fn rattle_sm75_dispatch_regime'):s.index('const ALL_LO')]
assert selector(source)==selector(original)
receipt={"schema":"n8192-emitter-derivation-v1","original_slots":2296,"appended_slots":640,"total_slots":2936,"buffer_bytes":10240,"original_twelve_sass_exact":True,"production_selector_exact":True,"backward_exact":True,"new_theory_lemmas":3,"new_scalar_admission_guard":True,"gpu_execution":False,
    "files":{n:{"bytes":(OUT/n).stat().st_size,"sha256":hashlib.sha256((OUT/n).read_bytes()).hexdigest()} for n in ["rattle_gpu_fp32_softmax_v2.rt","GpuFp32SoftmaxV2Theory.antt","build_gpu_fp32_softmax_v2.py","extracted_sass_v2_specs.json"]}}
(OUT/"emitter_derivation.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))
