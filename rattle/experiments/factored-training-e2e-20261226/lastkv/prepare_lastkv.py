#!/usr/bin/env python3
"""Add a checked interface; --corrected also repairs final FADD/store scheduling."""
from pathlib import Path
import hashlib
import re
import sys
B=Path(__file__).resolve().parent
corrected='--corrected' in sys.argv
S=B/('stage_corrected' if corrected else 'stage');S.mkdir(exist_ok=True)
raw=(B/'inputs/source/lastkv_main.rt').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='c43064eb1cb8cf38dadb6fe98b065392b5e3468151233f003c1e3ecf72eabd2a'
source=raw.decode()
body=source.split('    } else if mode == 4 {',1)[1].split('    } else {',1)[0]
calls=re.findall(r'emit_insn\((.*)\);',body)
assert len(calls)==9
if corrected:
 assert calls[-1]=='fadd_neg_word(0x7221, 9, 9, 4, 0),top_word(0x000fc8, 0x0000000000)'
 calls[-1]=calls[-1].replace('0x000fc8','0x000fde')
src=source.replace('//! Emits 4 complete','//! Emits 5 complete')
src=src.replace('#![targets("x86_64-linux")]','''#![targets("x86_64-linux")]
ghost { from std.List use List, [], ◌∷◌ };
ghost { from Rattle.native_sass_fp32.specs.LastKVSm75 use LastKVFullSpec };
ghost { from Rattle.native_sass_fp32.specs.SassFullIsaV2 use sm75_imm_word, sm75_const_word, sm75_fadd_neg_word, sm75_top_word };
''',1)
for expression,postcondition in [
 ('op + rd * 65536 + rs * 16777216 + imm * 4294967296','sm75_imm_word op rd rs imm'),
 ('op + rd * 65536 + rs * 16777216 + (c_bytes / 4) * 1099511627776','sm75_const_word op rd rs c_bytes'),
 ('op + rd * 65536 + rs * 16777216 + rs2 * 4294967296 + neg_rs2 * 9223372036854775808','sm75_fadd_neg_word op rd rs rs2 neg_rs2'),
 ('control * 1099511627776 + body','sm75_top_word control body')]:
 old='{ '+expression+' }';assert src.count(old)==1
 src=src.replace(old,'    ensures exact_word { result ≡ '+postcondition+' }\n'+old)
old='''fn emit_insn(lo: u64, hi: u64)
{
    emit_u64(lo);
    emit_u64(hi);
}'''
new='''fn emit_insn(lo: u64, hi: u64)
{
    // The imported writer proves every byte, length, and untouched-byte frame.
    let mut bytes = [0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let _end = ai_kernel_bytes::write_instruction(&mut bytes, 0, lo, hi);
    emit_bytes(&bytes);
}'''
assert src.count(old)==1;src=src.replace(old,new)
params=',\n    '.join(f'lo{i}: u64, hi{i}: u64' for i in range(9))
pairs=' ∷ '.join(f'(lo{i}, hi{i})' for i in range(9))+' ∷ []'
emits='\n'.join(f'    emit_insn(lo{i}, hi{i});' for i in range(9))
arglines=',\n        '.join(calls)
wrapper=f'''// Exact supplied instruction semantics, including the full bounds guard.
// Instruction buffer serialization uses the checked byte library.
// Stdio side effects and physical execution remain independently checked.
#[total]
fn emit_verified_lastkv_body(
    {params},
)
    requires {{ LastKVFullSpec ({pairs}) }}
{{
{emits}
}}
#[total]
fn emit_lastkv_body()
{{
    emit_verified_lastkv_body(
        {arglines});
}}

'''
src=src.replace('#[total]\nfn emit_fp32_kernel_cubin(mode: u64)',wrapper+'#[total]\nfn emit_fp32_kernel_cubin(mode: u64)',1)
assert src.count(body)==1
label='corrects final FADD/store stall to15; all arithmetic words unchanged' if corrected else 'retains the published mode4 instruction words'
src=src.replace(body,'\n        // The checked wrapper '+label+'.\n        emit_lastkv_body();\n',1)
(S/'lastkv_checked.rt').write_text(src)
for name in ['SassFullIsaV2.antt','GpuSfuAndDotContracts.antt','GpuFp32RoundingContracts.antt']:
 text=(B.parent/'rattle_gpu_extension/deliverable'/name).read_text()
 (S/name).write_text(text.replace('Rattle.rattle_gpu_full_isa_elf.','Rattle.native_sass_fp32.'))
spec=(B.parent/'rattle_gpu_extension/deliverable/SwiGLUSm75.antt').read_text()
spec=spec.replace('Rattle.rattle_gpu_full_isa_elf.','Rattle.native_sass_fp32.')
spec=spec.replace('SwiGLUFullSpec','LastKVFullSpec').replace('swiglu','lastkv')
spec=spec.replace('sm75_imm_word, sm75_const_word, sm75_top_word,','sm75_imm_word, sm75_const_word, sm75_fadd_neg_word, sm75_top_word,')
spec=spec.replace('262127','4066').replace(') 20',') 17')
spec=spec.replace('prog 14','prog 11').replace('prog 10','prog 7').replace('prog 9','prog 6').replace('prog 6 14','prog 6 11')
head='''-- SPDX-License-Identifier: Apache-2.0
-- Exact normalized two-page mix: two separately rounded FMUL then FADD.
-- No SFU operation; inherited machine quantified over arbitrary SfuSpec.
'''
spec=head+spec[spec.index('use Prim.Native.Nat'):]
comment=spec.index('-- ABI:');body_start=spec.index('abbrev pub body_lastkv')
spec=spec[:comment]+'''-- ABI: (out*, x*, z*, a:f32, b:f32, n:u32).
-- Inputs are normalized page outputs; a,b are host-computed stable page masses.
-- One thread writes one output; tid >= n exits before either load or store.
'''+spec[body_start:]
words=[]
for call in calls:
 m=re.fullmatch(r'(imm_word|const_word|fadd_neg_word)\((.*?)\),\s*top_word\((.*?)\)',call)
 assert m,call
 vals=[int(x.strip(),0) for x in m[2].split(',')]
 ctrl=[int(x.strip(),0) for x in m[3].split(',')]
 words.append('(sm75_'+m[1]+' '+' '.join(map(str,vals))+', sm75_top_word '+' '.join(map(str,ctrl))+')')
newbody='body_lastkv =\n    '+'\n  ∷ '.join(words)+'\n  ∷ []\n\n'
start=spec.index('body_lastkv =');end=spec.index('abbrev pub lastkv_fp32')
spec=spec[:start]+newbody+spec[end:]
start=spec.index('abbrev pub lastkv_fp32');end=spec.index('pub thm-lastkv-full')
spec=spec[:start]+'''abbrev pub lastkv_fp32 : SfuSpec → Float → Float → Float → Float → Float
lastkv_fp32 sfu x z a b =
    F.add binary32 (F.mul binary32 x a) (F.mul binary32 z b)

'''+spec[end:]
(S/'LastKVSm75.antt').write_text(spec)
(S/'SpecLib.antt').write_text('''from RattleGenerated.Prelude use ThisTarget
mod specs ⦃this_target : ThisTarget⦄ where
pub mod GpuFp32RoundingContracts
pub mod GpuSfuAndDotContracts
pub mod SassFullIsaV2
pub mod LastKVSm75
''')
(S/'Lib.antt').write_text('''from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from Rattle.native_sass_fp32.specs.SassFullIsaV2 use transport_body_spec
from Rattle.native_sass_fp32.specs.LastKVSm75 use LastKVFullSpec, body_lastkv, lastkv-full-witness
from Rattle.native_sass_fp32.crate.needs use emit_lastkv_body-emit_verified_lastkv_body-requires-goal
pub from native.List use lengths as default_tactic
pub emit_lastkv_body-emit_verified_lastkv_body-requires {𝓁} : emit_lastkv_body-emit_verified_lastkv_body-requires-goal {𝓁}
emit_lastkv_body-emit_verified_lastkv_body-requires known =
    transport_body_spec LastKVFullSpec {ys = body_lastkv} grind_qf lastkv-full-witness
''')
print('checked_source_sha256',hashlib.sha256((S/'lastkv_checked.rt').read_bytes()).hexdigest())
