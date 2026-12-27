# GROUND TRUTH — NVIDIA listings versus the bytes of the corpus

2026-12-27, claude-code-verify-20261226. Corpus: `tcb/corpus` (78 distinct cubins, manifest.json). Decoder and checks:
`tcb/oracle/oracle.py`, specification `tcb/spec/SPEC.md`. Raw evidence: `tcb/spec/tools/dump/*.json`, generated
listings `tcb/spec/nvdisasm/*.hex.txt`. Every number below was produced by the scripts in `tcb/spec/tools/` on geth.

## 1 Sources and tools

**No CUDA toolkit on geth's PATH** (`which nvdisasm cuobjdump ptxas` finds nothing). Two kinds of NVIDIA output were used:

1. **Listings found on geth** (made earlier by other agents with NVIDIA tools; 543 instruction lines, 14 kernels, all
   2,984-byte `rgpu_tensor_f32` cubins). They are bound to corpus cubins by the SHA-256 recorded next to them (receipt
   JSON, README, the cubin stored in the same directory). Search: every `*nvdisasm*`, `*cuobjdump*`, `*.sass`,
   `*disasm*`, `*disassembly*` file under /mnt/geth-vol1, /opt/sg-private and /var/tmp, plus JSON receipts with
   embedded listings. Most hits are x86 disassembly (`leaf_disassembly.txt`, Rattle `.disassembly` files) and were not
   used. A whole-volume grep for SASS text (`R1, c[0x0][0x28]`) did not finish within its 900 s limit and produced no
   further hits before it stopped; listings outside the paths named here may therefore exist.
2. **nvdisasm 12.8.90 listings generated in this work** for all 78 corpus files (`nvdisasm -hex`, CPU only, output in
   `tcb/spec/nvdisasm/`). The binary is the copy already extracted by another agent at
   `/var/tmp/dot-sm75-lane-refinement.A508Yn/nvdisasm-oracle/extracted/usr/local/cuda-12.8/bin/nvdisasm` (read only,
   not modified). Its provenance was verified before running it: `gpgv --keyring nvidia.gpg InRelease` → "Good
   signature from cudatools <cudatools@nvidia.com>", key EB693B3035CD5710E231E123A4B469963BF863CC (NVIDIA's
   published CUDA repository key 3bf863cc); SHA-256 of Packages.gz (8bd7e58c…) equals the InRelease entry;
   Packages.gz lists cuda-nvdisasm-12-8 12.8.90-1 with SHA-256 0c4b84ce…, equal to the .deb; the binary inside the
   .deb (dpkg-deb) and the extracted binary both hash to 250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073.
   For the 26 ABI-8 files (ptxas 13.2 format and the Rattle-synthesized files) nvdisasm 12.8 warns "Disassembling Std Elf to Old format … switching to
   Std format" and "Dataflow analysis disabled"; it still decodes every word and every byte matches (below).

ptxas `-v` info lines recorded by the studies were used for the metadata locations (section 3).

## 2 Instruction words: listing lines against bytes

### 2.1 Listings found on geth

| listing found on geth | kind / how bound to the cubin | cubin | lines | low words byte-equal | high words byte-equal |
|---|---|---|---|---|---|
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/nvdisasm-oracle/disassembly/rgpu_axpby_f32.txt` | nvdisasm-hex (dot ORACLE.json binds cubin sha) | 3487c71db563 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/ORACLE.json#rgpu_axpby_f32` | ORACLE.json slot table (derived from the same nvdisasm run) | 3487c71db563 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/nvdisasm-oracle/disassembly/rgpu_mul_add_f32.txt` | nvdisasm-hex (dot ORACLE.json binds cubin sha) | 63ecca1350ee (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/ORACLE.json#rgpu_mul_add_f32` | ORACLE.json slot table (derived from the same nvdisasm run) | 63ecca1350ee (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/nvdisasm-oracle/disassembly/rgpu_relu_axpby_f32.txt` | nvdisasm-hex (dot ORACLE.json binds cubin sha) | 22d8070f3e23 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/ORACLE.json#rgpu_relu_axpby_f32` | ORACLE.json slot table (derived from the same nvdisasm run) | 22d8070f3e23 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/nvdisasm-oracle/disassembly/rgpu_sqdiff_f32.txt` | nvdisasm-hex (dot ORACLE.json binds cubin sha) | 2960b9610a45 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/var/tmp/dot-sm75-lane-refinement.A508Yn/ORACLE.json#rgpu_sqdiff_f32` | ORACLE.json slot table (derived from the same nvdisasm run) | 2960b9610a45 (rattle-gpu-swiglu-20261226) | 24 | 24 | 24 |
| `/mnt/geth-vol1/astra-lastkv-qualification-20261226/inputs/control/static-candidate.nvdisasm` | nvdisasm-hex (README binds sha da777ff9...) | da777ff982bf (astra-lastkv-qualification-20261226) | 24 | 24 | 24 |
| `/mnt/geth-vol1/astra-lastkv-qualification-20261226/device/corrected_passed/out/mode4.nvdisasm.txt` | nvdisasm plain (cubin beside listing) | e7bf2d251cf4 (astra-lastkv-qualification-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/astra-lastkv-qualification-20261226/device/original_rejected/out/rejected_mode4.nvdisasm.txt` | nvdisasm plain (cubin beside listing) | da777ff982bf (astra-lastkv-qualification-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/nvdisasm_receipt.json#gelu_tanh` | nvdisasm -c plain (receipt binds sha) | a628a39b8628 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/gelu_tanh.nvdisasm.txt` | nvdisasm plain (file named after kernel; receipt binds sha) | a628a39b8628 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/nvdisasm_receipt.json#silu_bwd` | nvdisasm -c plain (receipt binds sha) | 69383103221f (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/silu_bwd.nvdisasm.txt` | nvdisasm plain (file named after kernel; receipt binds sha) | 69383103221f (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/nvdisasm_receipt.json#softcap_tanh` | nvdisasm -c plain (receipt binds sha) | c115ff3808f2 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/softcap_tanh.nvdisasm.txt` | nvdisasm plain (file named after kernel; receipt binds sha) | c115ff3808f2 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/nvdisasm_receipt.json#softplus` | nvdisasm -c plain (receipt binds sha) | 12338219cc7b (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/softplus.nvdisasm.txt` | nvdisasm plain (file named after kernel; receipt binds sha) | 12338219cc7b (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/nvdisasm_receipt.json#kl_div` | nvdisasm -c plain (receipt binds sha) | 4767f90c0bd1 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/agy-rattle-sass-ai-20261226/gpu_results/kl_div.nvdisasm.txt` | nvdisasm plain (file named after kernel; receipt binds sha) | 4767f90c0bd1 (agy-rattle-sass-ai-20261226) | 24 | 0 | 0 |
| `/opt/sg-private/rattle-gpu-swiglu-20261226/out/swiglu.nvdisasm.txt` | nvdisasm plain (gpu_results.json binds swiglu sha) | 71ea1ddbe75a (rattle-gpu-swiglu-20261226) | 24 | 0 | 0 |
| `/mnt/geth-vol1/codex-gpu-moments-xKwKfu/final/results/live.json#disassembly` | partial nvdisasm lines with low word (live.json binds sha) | 00017864dc3a (codex-gpu-moments-xKwKfu) | 10 | 10 | 0 |
| `/mnt/geth-vol1/codex-huber-sm75.Gb268XyT/final/results/live.json#disassembly` | partial nvdisasm lines with low word (live.json binds sha) | 3cdd88b4d1e5 (codex-huber-sm75.Gb268XyT) | 5 | 5 | 0 |

All 231 listed low words and 216 listed high words are byte-identical to the corpus `.text` at the listed offsets.
Comparing the 543 found lines with the nvdisasm 12.8.90 text at the same offsets: 541 are identical; 2 (rowdot
`live.json`) print a branch target as a number (`BRA 0xa0`) where nvdisasm 12.8.90 prints a label (`.L_x_0` at 0xa0);
the target is the same.

### 2.2 Generated nvdisasm 12.8.90 listings

168 kernels, 25,520 instruction words: every word has a listing line and both 64-bit halves printed by nvdisasm
equal the bytes (0 mismatches, 0 unlisted words). 3,367 words (all in ptxas-reference files) are not whitelisted
forms; 22,153 words (all 6,296 direct-SASS words and 15,857 ptxas-reference words) decode to whitelisted forms.

### 2.3 Field rules checked against every listed instance

For every whitelisted word with a listing line (found or generated), each operand printed by nvdisasm was parsed
(registers, RZ, predicates and `!`, `c[bank][offset]`, immediates including float32 values and `-INF`, memory
operands `[Ra.X4+0xNN]`, branch labels resolved to offsets, B registers, special registers, PLOP3/LOP3 LUTs) and
compared with the value decoded from the bits by the SPEC layouts:

| comparison | result |
|---|---|
| field Bar | ok 146 |
| field Bd | ok 538 |
| field Bs | ok 269 |
| field Cbank/Coff | ok 2476 |
| field Clamp | ok 330 |
| field G(guard) | ok 22153 |
| field I | ok 5620 |
| field Lane | ok 330 |
| field Lut | ok 1310 |
| field Lut1|Lut1h | ok 149 |
| field Lut2 | ok 149 |
| field Pb | ok 149 |
| field Pc | ok 149 |
| field Pd | ok 3801 |
| field Pq | ok 2151 |
| field Ps | ok 5870 |
| field Ra | ok 14283 |
| field Rb | ok 8019 |
| field Rc | ok 8130 |
| field Rd | ok 16128 |
| field SR | ok 333 |
| field Sh | ok 76 |
| field T | ok 1514 |
| field lit:PR | ok 22 |
| field lit:SRZ | ok 59 |
| field mem(Ra,Moff) | ok 2290 |
| found-listing hex | hi match 216, lo match 231 |
| found-listing words | ok 543 |
| generated-listing words | ok 22153 |
| unknown-form words | ptxas 3367 |

**Disagreements: none.** (The `found-listing words` row counts each found line once per source; the same word can be in
two found sources, e.g. dot's ORACLE.json slot table and its nvdisasm text.)

Field positions (all relative to the 128-bit word, bit 0 = least significant bit of byte 0):

* opcode bits [0,12) (for ALU forms bits [9,12) select the operand shape: 0x2.. register B and C, 0x4.. imm32 as C
  with register B moved to [64,72), 0x6.. cbank as C, 0x8.. imm32 as B, 0xa.. cbank as B); guard predicate [12,15),
  guard negation bit 15 (7 = PT); Rd [16,24); Ra [24,32); Rb [32,40); Rc [64,72); RZ = 255.
* imm32 [32,64) (also float32 for FP forms); cbank word offset [40,54) (byte offset = 4·value; bits 38–39 are 0 in
  every cbank word and are fixed by the forms), cbank number [54,59) (always 0 in direct-SASS code).
* predicate destinations [81,84) and [84,87); predicate source [87,90) with negation bit 90 (IADD3 carry predicates
  and ISETP/FSETP combine predicates sit in the same positions; when they are not printed they are fixed by the form).
  ISETP/FSETP comparison [76,80), boolean op [74,76), `.U32` = bit 73 clear; FTZ bit 80; FADD negate-B bit 63,
  negate-A bit 72; MUFU function [74,78); memory size code [73,76) (4 = 32, 5 = 64, 6 = 128 bit), `.E` bit 72.
* LDG/STG/LDS/STS 24-bit address offset [40,64) (two's complement; ptxas files print negative offsets `[R6+-0x8]`),
  STS/LDS `.X4` bit 78; SHFL lane [53,58), clamp [40,53), mode [58,60); LEA shift [75,80); LOP3 LUT [72,80); PLOP3
  sources [87,91), [77,81), [68,72) and LUT = bits[64,67) + 8·bits[72,77); S2R special register [72,80)
  (SR_TID.X = 0x21, SR_CTAID.X = 0x25); BSSY/BSYNC B register [16,20), BMOV B register [24,28).
* branch offset [34,82): 48-bit two's complement, byte offset = 4·value relative to the next instruction; bits 32–33 are
  modifiers (`BRA.DIV` = bit 33). RET.REL.NODEC's target field points at the kernel start (`` `(kernel)``).
* bits [104,128) are the scheduling region. Bits 105–108 stall, 109 yield, 110–112 write barrier, 113–115 read barrier,
  116–121 wait mask, 122–125 reuse (the LastKV correction changed byte 1901 = bits 104–111 of slot 14 from stall 4 to 15,
  consistent with stall at [105,109)). Bit 104 is set in 33 words, all hand-written direct-SASS words with control value
  0xfef (stall 7, yield, no barriers); nvdisasm never shows it; ptxas never sets it. Bits 126–127 are 0 in all 25,520
  words.

### 2.4 Fields per opcode (direct-SASS words)

| op12 | direct-SASS words | found-listing lines | field: distinct values in direct-SASS words (FREE fields in bold) |
|---|---|---|---|
| 0x202 | 99 | 0 | **G[12,16)**: 4; **Rd[16,24)**: 25; **Rb[32,40)**: 14 |
| 0x208 | 176 | 0 | **G[12,16)**: 5; **Rd[16,24)**: 29; **Ra[24,32)**: 23; **Rb[32,40)**: 26; **Ps[87,91)**: 9 |
| 0x209 | 217 | 6 | G[12,16): 1; **Rd[16,24)**: 26; **Ra[24,32)**: 26; **Rb[32,40)**: 25; Ps[87,91): 1 |
| 0x20b | 246 | 0 | **G[12,16)**: 4; **Pd[81,84)**: 7; Pq[84,87): 1; **Ra[24,32)**: 25; **Rb[32,40)**: 2; **Ps[87,91)**: 9 |
| 0x20c | 160 | 0 | G[12,16): 1; **Pd[81,84)**: 7; Pq[84,87): 1; **Ra[24,32)**: 27; **Rb[32,40)**: 9; **Ps[87,91)**: 3 |
| 0x210 | 15 | 0 | **G[12,16)**: 2; **Rd[16,24)**: 5; **Ra[24,32)**: 3; **Rb[32,40)**: 4; Rc[64,72): 1 |
| 0x211 | 15 | 0 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 3; **Rb[32,40)**: 2; **Sh[75,80)**: 4 |
| 0x212 | 4 | 0 | **G[12,16)**: 2; **Pd[81,84)**: 2; **Rd[16,24)**: 3; **Ra[24,32)**: 3; **Rb[32,40)**: 3; **Rc[64,72)**: 2; **Lut[72,80)**: 3; Ps[87,91): 1 |
| 0x219 | 3 | 0 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 2; **Rb[32,40)**: 2; **Rc[64,72)**: 3 |
| 0x220 | 267 | 16 | **G[12,16)**: 7; **Rd[16,24)**: 29; **Ra[24,32)**: 26; **Rb[32,40)**: 34 |
| 0x221 | 614 | 20 | **G[12,16)**: 11; **Rd[16,24)**: 40; **Ra[24,32)**: 42; **Rb[32,40)**: 38 |
| 0x223 | 151 | 3 | **G[12,16)**: 9; **Rd[16,24)**: 16; **Ra[24,32)**: 25; **Rb[32,40)**: 22; **Rc[64,72)**: 14 |
| 0x224 | 114 | 0 | **G[12,16)**: 3; **Rd[16,24)**: 25; **Ra[24,32)**: 3; **Rb[32,40)**: 2; **Rc[64,72)**: 15 |
| 0x227 | 30 | 0 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 2; **Rb[32,40)**: 6; **Rc[64,72)**: 3 |
| 0x305 | 15 | 0 | G[12,16): 1; **Rd[16,24)**: 2; **Rb[32,40)**: 2 |
| 0x306 | 2 | 0 | G[12,16): 1; **Rd[16,24)**: 2; Rb[32,40): 1 |
| 0x308 | 201 | 22 | **G[12,16)**: 7; **Rd[16,24)**: 32; **Rb[32,40)**: 20 |
| 0x348 | 10 | 0 | G[12,16): 1; **Rb[32,40)**: 5 |
| 0x355 | 92 | 0 | G[12,16): 1; Rd[16,24): 1; **Bs[24,28)**: 2 |
| 0x381 | 209 | 40 | **G[12,16)**: 9; **Rd[16,24)**: 21; **Ra[24,32)**: 20; **Moff[40,64)**: 2 |
| 0x386 | 126 | 24 | **G[12,16)**: 8; **Ra[24,32)**: 11; **Moff[40,64)**: 2; **Rb[32,40)**: 16 |
| 0x388 | 33 | 0 | **G[12,16)**: 4; **Ra[24,32)**: 7; **Moff[40,64)**: 2; **Rb[32,40)**: 13 |
| 0x389 | 10 | 0 | G[12,16): 1; Pd[81,84): 1; **Rd[16,24)**: 5; **Ra[24,32)**: 5; **Rb[32,40)**: 5; **Rc[64,72)**: 5 |
| 0x423 | 5 | 0 | **G[12,16)**: 3; **Rd[16,24)**: 3; **Ra[24,32)**: 4; **Rc[64,72)**: 4; **I[32,64)**: 2 |
| 0x424 | 175 | 0 | **G[12,16)**: 3; **Rd[16,24)**: 24; Ra[24,32): 1; Rc[64,72): 1; **I[32,64)**: 8 |
| 0x621 | 10 | 9 | G[12,16): 1; **Rd[16,24)**: 3; **Ra[24,32)**: 4; Coff[40,54): 1; Cbank[54,59): 1 |
| 0x623 | 3 | 4 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 2; **Rc[64,72)**: 2; Coff[40,54): 1; Cbank[54,59): 1 |
| 0x624 | 31 | 0 | G[12,16): 1; **Rd[16,24)**: 6; Ra[24,32): 1; Rc[64,72): 1; **Coff[40,54)**: 5; Cbank[54,59): 1 |
| 0x625 | 238 | 63 | **G[12,16)**: 5; **Rd[16,24)**: 14; **Ra[24,32)**: 14; **Rc[64,72)**: 15; **Coff[40,54)**: 4; Cbank[54,59): 1 |
| 0x802 | 232 | 22 | G[12,16): 1; **Rd[16,24)**: 26; **I[32,64)**: 34 |
| 0x803 | 16 | 0 | G[12,16): 1; **Rd[16,24)**: 5; Ra[24,32): 1; **I[32,64)**: 6 |
| 0x805 | 28 | 0 | G[12,16): 1; **Rd[16,24)**: 7 |
| 0x807 | 2 | 0 | G[12,16): 1; **Rd[16,24)**: 2; Ra[24,32): 1; **I[32,64)**: 2; Ps[87,91): 1 |
| 0x808 | 84 | 0 | G[12,16): 1; **Rd[16,24)**: 13; **Ra[24,32)**: 15; **I[32,64)**: 2; **Ps[87,91)**: 8 |
| 0x809 | 14 | 6 | G[12,16): 1; **Rd[16,24)**: 3; **Ra[24,32)**: 4; **I[32,64)**: 2; **Ps[87,91)**: 2 |
| 0x80a | 2 | 0 | G[12,16): 1; Rd[16,24): 1; Ra[24,32): 1; I[32,64): 1; Ps[87,91): 1 |
| 0x80b | 59 | 0 | **G[12,16)**: 2; **Pd[81,84)**: 7; Pq[84,87): 1; **Ra[24,32)**: 16; I[32,64): 1; **Ps[87,91)**: 5 |
| 0x80c | 26 | 0 | G[12,16): 1; **Pd[81,84)**: 6; Pq[84,87): 1; **Ra[24,32)**: 10; **I[32,64)**: 5; **Ps[87,91)**: 2 |
| 0x810 | 212 | 0 | **G[12,16)**: 4; **Rd[16,24)**: 23; **Ra[24,32)**: 17; **I[32,64)**: 39; Rc[64,72): 1 |
| 0x812 | 43 | 0 | G[12,16): 1; **Pd[81,84)**: 5; **Rd[16,24)**: 15; **Ra[24,32)**: 12; **I[32,64)**: 11; **Rc[64,72)**: 2; **Lut[72,80)**: 4; Ps[87,91): 1 |
| 0x817 | 2 | 0 | G[12,16): 1; Rd[16,24): 1; Ra[24,32): 1; I[32,64): 1; Ps[87,91): 1 |
| 0x819 | 54 | 0 | **G[12,16)**: 2; **Rd[16,24)**: 14; **Ra[24,32)**: 9; **I[32,64)**: 6; **Rc[64,72)**: 8 |
| 0x81c | 27 | 0 | G[12,16): 1; **Pd[81,84)**: 5; Pq[84,87): 1; **Ps[87,91)**: 6; **Pb[77,81)**: 6; **Pc[68,72)**: 2; **Lut1[64,67)**: 2; **Lut1h[72,77)**: 4 |
| 0x820 | 146 | 0 | **G[12,16)**: 10; **Rd[16,24)**: 18; **Ra[24,32)**: 18; I[32,64): 1 |
| 0x823 | 2 | 0 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 2; I[32,64): 1; Rc[64,72): 1 |
| 0x824 | 17 | 0 | **G[12,16)**: 2; **Rd[16,24)**: 5; **Ra[24,32)**: 4; **I[32,64)**: 5; **Rc[64,72)**: 3 |
| 0x825 | 138 | 0 | **G[12,16)**: 9; **Rd[16,24)**: 21; **Ra[24,32)**: 13; I[32,64): 1; **Rc[64,72)**: 9 |
| 0x918 | 256 | 91 | G[12,16): 1 |
| 0x919 | 114 | 44 | G[12,16): 1; **Rd[16,24)**: 10; SR[72,80): 2 |
| 0x941 | 92 | 0 | G[12,16): 1; **Bd[16,20)**: 2 |
| 0x944 | 46 | 0 | G[12,16): 1; **T[34,82)**: 20 |
| 0x945 | 92 | 0 | G[12,16): 1; **Bd[16,20)**: 2; **T[34,82)**: 24 |
| 0x947 | 265 | 24 | **G[12,16)**: 14; **Ps[87,91)**: 2; **T[34,82)**: 49 |
| 0x948 | 14 | 0 | G[12,16): 1; I[32,64): 1 |
| 0x94d | 151 | 46 | **G[12,16)**: 10; **Ps[87,91)**: 2 |
| 0x950 | 11 | 0 | G[12,16): 1; **Ra[24,32)**: 3; **T[34,82)**: 6 |
| 0x984 | 33 | 0 | **G[12,16)**: 5; **Rd[16,24)**: 14; **Ra[24,32)**: 7; **Moff[40,64)**: 2 |
| 0xa02 | 52 | 26 | G[12,16): 1; **Rd[16,24)**: 5; **Coff[40,54)**: 4; Cbank[54,59): 1 |
| 0xa07 | 2 | 0 | G[12,16): 1; **Rd[16,24)**: 2; Ra[24,32): 1; **Coff[40,54)**: 2; Cbank[54,59): 1; Ps[87,91): 1 |
| 0xa09 | 6 | 2 | G[12,16): 1; **Rd[16,24)**: 2; Ra[24,32): 1; **Coff[40,54)**: 2; Cbank[54,59): 1; **Ps[87,91)**: 2 |
| 0xa0c | 208 | 22 | G[12,16): 1; **Pd[81,84)**: 7; Pq[84,87): 1; **Ra[24,32)**: 20; **Coff[40,54)**: 7; Cbank[54,59): 1; **Ps[87,91)**: 2 |
| 0xa10 | 36 | 0 | **G[12,16)**: 4; **Rd[16,24)**: 7; **Ra[24,32)**: 6; **Coff[40,54)**: 3; Cbank[54,59): 1; Rc[64,72): 1 |
| 0xa17 | 15 | 0 | G[12,16): 1; **Rd[16,24)**: 6; **Ra[24,32)**: 4; **Coff[40,54)**: 2; Cbank[54,59): 1; Ps[87,91): 1 |
| 0xa20 | 17 | 23 | G[12,16): 1; **Rd[16,24)**: 4; **Ra[24,32)**: 3; **Coff[40,54)**: 2; Cbank[54,59): 1 |
| 0xa23 | 7 | 8 | G[12,16): 1; **Rd[16,24)**: 2; **Ra[24,32)**: 2; **Coff[40,54)**: 2; Cbank[54,59): 1; **Rc[64,72)**: 5 |
| 0xa24 | 136 | 22 | **G[12,16)**: 3; **Rd[16,24)**: 15; **Ra[24,32)**: 7; **Coff[40,54)**: 5; Cbank[54,59): 1; **Rc[64,72)**: 11 |
| 0xb06 | 13 | 0 | G[12,16): 1; **Rd[16,24)**: 4; Coff[40,54): 1; Cbank[54,59): 1 |
| 0xb1d | 34 | 0 | G[12,16): 1; Bar[54,58): 1 |
| 0xf89 | 321 | 0 | G[12,16): 1; Pd[81,84): 1; **Rd[16,24)**: 30; **Ra[24,32)**: 33; **Lane[53,58)**: 5; Clamp[40,53): 1 |

### 2.5 Per form

`found-listing words` > 0 means confidence A in SPEC table 10.3; otherwise B (generated nvdisasm 12.8.90 only).
28 forms are A, 90 forms are B. Several forms are printed under nvdisasm pseudo-op names that depend on operand values
(for example IMAD with RZ sources is printed `IMAD.MOV.U32`, with a power-of-two immediate `IMAD.SHL.U32`); the
canonical name drops `.MOV`, `.SHL` and `.IADD`. Each form maps to exactly one canonical mnemonic.

| id | form | found-listing words | nvdisasm 12.8.90 words (direct / ptxas) | printed mnemonics (nvdisasm pseudo-op names) |
|---|---|---|---|---|
| 0 | `MOV [202]` | 0 | 99 / 248 | MOV 347 |
| 1 | `FSEL [208]` | 0 | 176 / 134 | FSEL 310 |
| 2 | `FMNMX [209]` | 6 | 217 / 0 | FMNMX 217 |
| 3 | `FSETP.GT.AND [20b]` | 0 | 4 / 144 | FSETP.GT.AND 148 |
| 4 | `FSETP.NE.AND [20b]` | 0 | 241 / 0 | FSETP.NE.AND 241 |
| 5 | `FSETP.NEU.FTZ.AND [20b]` | 0 | 1 / 31 | FSETP.NEU.FTZ.AND 32 |
| 6 | `ISETP.LT.U32.AND [20c]` | 0 | 18 / 0 | ISETP.LT.U32.AND 18 |
| 7 | `ISETP.NE.U32.AND [20c]` | 0 | 19 / 34 | ISETP.NE.U32.AND 53 |
| 8 | `ISETP.NE.AND [20c]` | 0 | 11 / 160 | ISETP.NE.AND 171 |
| 9 | `ISETP.GE.U32.AND [20c]` | 0 | 110 / 33 | ISETP.GE.U32.AND 143 |
| 10 | `ISETP.GE.AND [20c]` | 0 | 1 / 80 | ISETP.GE.AND 81 |
| 11 | `ISETP.GE.U32.OR [20c]` | 0 | 1 / 0 | ISETP.GE.U32.OR 1 |
| 12 | `IADD3 [210]#1` | 0 | 7 / 57 | IADD3 64 |
| 13 | `IADD3 [210]#2` | 0 | 8 / 29 | IADD3 37 |
| 14 | `LEA [211]` | 0 | 15 / 61 | LEA 76 |
| 15 | `LOP3.LUT [212]` | 0 | 4 / 147 | LOP3.LUT 151 |
| 16 | `SHF.L.U32 [219]` | 0 | 1 / 33 | SHF.L.U32 34 |
| 17 | `SHF.R.U32.HI [219]` | 0 | 2 / 66 | SHF.R.U32.HI 68 |
| 18 | `FMUL [220]` | 16 | 263 / 619 | FMUL 882 |
| 19 | `FMUL.FTZ [220]` | 0 | 4 / 22 | FMUL.FTZ 26 |
| 20 | `FADD [221]#1` | 11 | 338 / 908 | FADD 1246 |
| 21 | `FADD [221]#2` | 0 | 133 / 92 | FADD 225 |
| 22 | `FADD.FTZ [221]#1` | 0 | 1 / 12 | FADD.FTZ 13 |
| 23 | `FADD.FTZ [221]#2` | 0 | 2 / 0 | FADD.FTZ 2 |
| 24 | `FADD [221]#3` | 9 | 136 / 101 | FADD 237 |
| 25 | `FADD.FTZ [221]#3` | 0 | 1 / 0 | FADD.FTZ 1 |
| 26 | `FADD.FTZ [221]#4` | 0 | 3 / 80 | FADD.FTZ 83 |
| 27 | `FFMA [223]` | 3 | 149 / 612 | FFMA 761 |
| 28 | `FFMA.RM [223]` | 0 | 1 / 31 | FFMA.RM 32 |
| 29 | `FFMA.RP [223]` | 0 | 1 / 31 | FFMA.RP 32 |
| 30 | `IMAD.U32 [224]` | 0 | 91 / 386 | IMAD.MOV.U32 477 |
| 31 | `IMAD [224]#1` | 0 | 4 / 234 | IMAD 168, IMAD.MOV 70 |
| 32 | `IMAD [224]#2` | 0 | 19 / 189 | IMAD.MOV 208 |
| 33 | `IMAD.HI.U32 [227]` | 0 | 30 / 111 | IMAD.HI.U32 141 |
| 34 | `F2I.FTZ.U32.TRUNC.NTZ [305]` | 0 | 15 / 59 | F2I.FTZ.U32.TRUNC.NTZ 74 |
| 35 | `I2F.U32.RP [306]` | 0 | 2 / 0 | I2F.U32.RP 2 |
| 36 | `MUFU.EX2 [308]` | 9 | 152 / 82 | MUFU.EX2 234 |
| 37 | `MUFU.LG2 [308]` | 6 | 4 / 3 | MUFU.LG2 7 |
| 38 | `MUFU.RCP [308]` | 7 | 43 / 198 | MUFU.RCP 241 |
| 39 | `MUFU.RSQ [308]` | 0 | 2 / 22 | MUFU.RSQ 24 |
| 40 | `WARPSYNC [348]` | 0 | 10 / 0 | WARPSYNC 10 |
| 41 | `BMOV.32.CLEAR [355]` | 0 | 92 / 177 | BMOV.32.CLEAR 269 |
| 42 | `LDG.E.SYS [381]` | 40 | 129 / 926 | LDG.E.SYS 1055 |
| 43 | `LDG.E.64.SYS [381]` | 0 | 2 / 7 | LDG.E.64.SYS 9 |
| 44 | `LDG.E.128.SYS [381]` | 0 | 78 / 52 | LDG.E.128.SYS 130 |
| 45 | `STG.E.SYS [386]` | 24 | 64 / 303 | STG.E.SYS 367 |
| 46 | `STG.E.64.SYS [386]` | 0 | 2 / 1 | STG.E.64.SYS 3 |
| 47 | `STG.E.128.SYS [386]` | 0 | 60 / 13 | STG.E.128.SYS 73 |
| 48 | `STS [388]#1` | 0 | 18 / 139 | STS 157 |
| 49 | `STS [388]#2` | 0 | 15 / 6 | STS 21 |
| 50 | `SHFL.BFLY [389]` | 0 | 10 / 0 | SHFL.BFLY 10 |
| 51 | `FFMA [423]` | 0 | 5 / 79 | FFMA 84 |
| 52 | `IMAD.U32 [424]` | 0 | 175 / 260 | IMAD.MOV.U32 435 |
| 53 | `FADD [621]#1` | 6 | 3 / 0 | FADD 3 |
| 54 | `FADD [621]#2` | 2 | 1 / 1 | FADD 2 |
| 55 | `FADD.FTZ [621]` | 1 | 6 / 0 | FADD.FTZ 6 |
| 56 | `FFMA [623]` | 4 | 2 / 0 | FFMA 2 |
| 57 | `FFMA.FTZ [623]` | 0 | 1 / 0 | FFMA.FTZ 1 |
| 58 | `IMAD.U32 [624]` | 0 | 31 / 125 | IMAD.MOV.U32 156 |
| 59 | `IMAD.WIDE.U32 [625]` | 63 | 238 / 657 | IMAD.WIDE.U32 895 |
| 60 | `MOV [802]` | 22 | 232 / 220 | MOV 452 |
| 61 | `P2R [803]` | 0 | 16 / 6 | P2R 22 |
| 62 | `CS2R [805]` | 0 | 28 / 31 | CS2R 59 |
| 63 | `SEL [807]` | 0 | 2 / 32 | SEL 34 |
| 64 | `FSEL [808]` | 0 | 84 / 0 | FSEL 84 |
| 65 | `FMNMX [809]` | 6 | 13 / 0 | FMNMX 13 |
| 66 | `FMNMX.FTZ [809]` | 0 | 1 / 0 | FMNMX.FTZ 1 |
| 67 | `FSET.BF.NE.AND [80a]` | 0 | 2 / 0 | FSET.BF.NE.AND 2 |
| 68 | `FSETP.EQ.OR [80b]` | 0 | 8 / 0 | FSETP.EQ.OR 8 |
| 69 | `FSETP.NE.AND [80b]` | 0 | 34 / 0 | FSETP.NE.AND 34 |
| 70 | `FSETP.EQU.OR [80b]` | 0 | 1 / 0 | FSETP.EQU.OR 1 |
| 71 | `FSETP.NEU.AND [80b]` | 0 | 16 / 0 | FSETP.NEU.AND 16 |
| 72 | `ISETP.LE.U32.OR [80c]` | 0 | 10 / 34 | ISETP.LE.U32.OR 44 |
| 73 | `ISETP.GT.U32.AND [80c]` | 0 | 2 / 118 | ISETP.GT.U32.AND 120 |
| 74 | `ISETP.GE.U32.AND [80c]` | 0 | 14 / 331 | ISETP.GE.U32.AND 345 |
| 75 | `IADD3 [810]` | 0 | 212 / 1003 | IADD3 1215 |
| 76 | `LOP3.LUT [812]` | 0 | 43 / 1116 | LOP3.LUT 1159 |
| 77 | `IMNMX.U32 [817]` | 0 | 2 / 0 | IMNMX.U32 2 |
| 78 | `SHF.L.U32 [819]` | 0 | 20 / 133 | SHF.L.U32 153 |
| 79 | `SHF.R.U32.HI [819]` | 0 | 34 / 212 | SHF.R.U32.HI 246 |
| 80 | `PLOP3.LUT [81c]` | 0 | 27 / 122 | PLOP3.LUT 149 |
| 81 | `FMUL [820]` | 0 | 146 / 76 | FMUL 222 |
| 82 | `FFMA [823]` | 0 | 2 / 0 | FFMA 2 |
| 83 | `IMAD.U32 [824]` | 0 | 5 / 375 | IMAD.SHL.U32 340, IMAD.U32 40 |
| 84 | `IMAD [824]#1` | 0 | 10 / 194 | IMAD 140, IMAD.IADD 64 |
| 85 | `IMAD [824]#2` | 0 | 2 / 25 | IMAD.IADD 27 |
| 86 | `IMAD.WIDE.U32 [825]` | 0 | 138 / 163 | IMAD.WIDE.U32 301 |
| 87 | `NOP [918]` | 91 | 256 / 398 | NOP 654 |
| 88 | `S2R [919]#1` | 22 | 58 / 110 | S2R 168 |
| 89 | `S2R [919]#2` | 22 | 56 / 109 | S2R 165 |
| 90 | `BSYNC [941]` | 0 | 92 / 177 | BSYNC 269 |
| 91 | `CALL.REL.NOINC [944]` | 0 | 46 / 69 | CALL.REL.NOINC 115 |
| 92 | `BSSY [945]` | 0 | 92 / 177 | BSSY 269 |
| 93 | `BRA [947]` | 24 | 251 / 812 | BRA 1063 |
| 94 | `BRA.DIV [947]` | 0 | 14 / 0 | BRA.DIV 14 |
| 95 | `WARPSYNC [948]` | 0 | 14 / 0 | WARPSYNC 14 |
| 96 | `EXIT [94d]` | 46 | 151 / 495 | EXIT 646 |
| 97 | `RET.REL.NODEC [950]` | 0 | 11 / 42 | RET.REL.NODEC 53 |
| 98 | `LDS.U [984]#1` | 0 | 18 / 394 | LDS.U 412 |
| 99 | `LDS.U [984]#2` | 0 | 15 / 48 | LDS.U 63 |
| 100 | `MOV [a02]` | 26 | 52 / 124 | MOV 176 |
| 101 | `SEL [a07]` | 0 | 2 / 0 | SEL 2 |
| 102 | `FMNMX [a09]` | 2 | 2 / 0 | FMNMX 2 |
| 103 | `FMNMX.FTZ [a09]` | 0 | 4 / 0 | FMNMX.FTZ 4 |
| 104 | `ISETP.LT.U32.AND [a0c]` | 0 | 38 / 30 | ISETP.LT.U32.AND 68 |
| 105 | `ISETP.NE.U32.AND [a0c]` | 0 | 17 / 92 | ISETP.NE.U32.AND 109 |
| 106 | `ISETP.GE.U32.AND [a0c]` | 22 | 153 / 216 | ISETP.GE.U32.AND 369 |
| 107 | `IADD3 [a10]#1` | 0 | 10 / 23 | IADD3 33 |
| 108 | `IADD3 [a10]#2` | 0 | 26 / 40 | IADD3 66 |
| 109 | `IMNMX.U32 [a17]` | 0 | 15 / 0 | IMNMX.U32 15 |
| 110 | `FMUL [a20]` | 23 | 13 / 19 | FMUL 32 |
| 111 | `FMUL.FTZ [a20]` | 0 | 4 / 0 | FMUL.FTZ 4 |
| 112 | `FFMA [a23]` | 8 | 4 / 0 | FFMA 4 |
| 113 | `FFMA.FTZ [a23]` | 0 | 3 / 0 | FFMA.FTZ 3 |
| 114 | `IMAD [a24]` | 22 | 136 / 375 | IMAD 511 |
| 115 | `I2F.U32.RP [b06]` | 0 | 13 / 0 | I2F.U32.RP 13 |
| 116 | `BAR.SYNC [b1d]` | 0 | 34 / 112 | BAR.SYNC 146 |
| 117 | `SHFL.BFLY [f89]` | 0 | 321 / 9 | SHFL.BFLY 330 |

## 3 Metadata locations against ptxas `-v` info

| ptxas info source | cubin | kernel | regs (log/ELF) | bars | smem | cmem[0] | frame | result |
|---|---|---|---|---|---|---|---|---|
| `agy-rattle-gpu-fp32-softmax-20261226/extracted_sass_specs.json#fwd` | df1053634ff2 (direct) | rattle_online_softmax_fwd | 20/20 | 1/1 | 64/64 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-20261226/extracted_sass_specs.json#bwd` | 46a1ff11f901 (direct) | rattle_softmax_bwd_vjp | 27/27 | 1/1 | 32/32 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r0_subwarp8_v4` | bfd51d1640bf (direct) | rattle_sm75_fwd_subwarp8_v4 | 18/18 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r1_subwarp16_v4` | d809f4e6203f (direct) | rattle_sm75_fwd_subwarp16_v4 | 30/30 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r2_warp32_v4_256` | 80d38daf64e8 (direct) | rattle_sm75_fwd_warp32_v4_256 | 30/30 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r3_warp32_v4_512` | e175e3647e6c (direct) | rattle_sm75_fwd_warp32_v4_512 | 42/42 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r4_blk256_v4_4096` | deb2c3778cb2 (direct) | rattle_sm75_fwd_blk256_v4_4096 | 46/46 | 1/1 | 32/32 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#fwd_r5_stream_online` | 33cfe407da2b (direct) | rattle_sm75_fwd_stream_online_v2 | 21/21 | 1/1 | 64/64 | 380/380 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r0_subwarp8_v4` | 87ad26b5782a (direct) | rattle_sm75_bwd_subwarp8_v4 | 20/20 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r1_subwarp16_v4` | 7c524431a2c0 (direct) | rattle_sm75_bwd_subwarp16_v4 | 32/32 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r2_warp32_v4_256` | 303ff69f13d3 (direct) | rattle_sm75_bwd_warp32_v4_256 | 32/32 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r3_warp32_v4_512` | 558204f0a93b (direct) | rattle_sm75_bwd_warp32_v4_512 | 56/56 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r4_blk256_v4_4096` | 952f9640b818 (direct) | rattle_sm75_bwd_blk256_v4_4096 | 56/56 | 1/1 | 32/32 | 384/384 | 0/0 | ok |
| `agy-rattle-gpu-fp32-softmax-v2-20261227/extracted_sass_v2_specs.json#bwd_r5_stream_v2` | fac3d28d2323 (direct) | rattle_sm75_bwd_stream_v2 | 27/27 | 1/1 | 32/32 | 384/384 | 0/0 | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_forward_32` | 6dc42a09a4ee (direct) | rattle_forward_32 | 14/14 | - | - | - | - | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_backward_32` | 7cd5e83fe661 (direct) | rattle_backward_32 | 16/16 | - | - | - | - | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_joint_32` | 11eddc82bcfb (direct) | rattle_joint_32 | 15/15 | - | - | - | - | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_forward_small` | 5f7bd7f3163a (direct) | rattle_forward_small | 18/18 | - | - | - | - | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_backward_small` | e8a6b91ef0ea (direct) | rattle_backward_small | 18/18 | - | - | - | - | ok |
| `codex-sm75-audit-20261227-0017/small_profiles.json#rattle_joint_small` | 4ccb2b72833c (direct) | rattle_joint_small | 20/20 | - | - | - | - | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | verify_adam | 10/10 | 0/0 | 0/0 | 388/388 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | fill | 8/8 | 0/0 | 0/0 | 368/368 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | embed_dp | 24/24 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | ce | 24/24 | 0/0 | 0/0 | 400/400 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | gelu_b | 17/17 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | gelu_f | 17/17 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | add2 | 12/12 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | join_grad | 18/18 | 0/0 | 0/0 | 392/392 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | pad_grad | 10/10 | 0/0 | 0/0 | 376/376 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | crop_mix | 10/10 | 0/0 | 0/0 | 376/376 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | split_mix | 15/15 | 0/0 | 0/0 | 392/392 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | linear_db | 30/30 | 0/0 | 0/0 | 380/380 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | linear_dp | 28/28 | 0/0 | 0/0 | 392/392 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | linear_dx | 28/28 | 0/0 | 0/0 | 392/392 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | linear_f | 27/27 | 0/0 | 0/0 | 396/396 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | norm_dp | 32/32 | 0/0 | 0/0 | 388/388 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | norm_dx | 30/30 | 0/0 | 0/0 | 400/400 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | norm_f | 64/64 | 0/0 | 0/0 | 404/404 | 0/0 | ok |
| `dot-dyadic-device-bench.wdik67/standalone/gpu-only-v1/ptxas.log` | 44f8d214eb61 (ptxas) | embedding | 12/12 | 0/0 | 0/0 | 392/392 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_cs_f16 | 20/20 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_cs_bf16 | 20/20 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_cs_f32 | 26/26 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_f16 | 20/20 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_bf16 | 20/20 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec8_f32 | 26/26 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec4_f16 | 16/16 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec4_bf16 | 16/16 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec4_f32 | 18/18 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_vec2_f32 | 14/14 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_byte1_f16 | 10/10 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_byte1_bf16 | 10/10 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_ptxas.log` | bdcebc09195c (ptxas) | rattle_sign4_byte1_f32 | 8/8 | 0/0 | 0/0 | 372/372 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemm_b4_smem_r2_xor | 45/45 | 1/1 | 4608/4608 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemm_b4_smem_r2_fma | 44/44 | 1/1 | 4608/4608 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemv_smem_r2_xor | 31/31 | 1/1 | 1152/1152 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemm_b4_xor | 58/58 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemm_b4_fma | 59/59 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemv_vec8_xor_4acc | 36/36 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemv_xor | 56/56 | 0/0 | 0/0 | 384/384 | 0/0 | ok |
| `agy-bink-sign4-gpu-20261224.TqfZVk/artifacts/sign4_fused_ptxas.log` | f55475e50eb5 (ptxas) | rattle_sign4_gemv_fma | 56/56 | 0/0 | 0/0 | 384/384 | 0/0 | ok |

60 of 60 records agree (20 direct-SASS kernels, 40 ptxas-reference kernels): register count = `sh_info(.text.K) >> 24`
(also = EIATTR_REGCOUNT; nvdisasm prints it as `SHI_REGISTERS`); barrier count = `sh_flags(.text.K) >> 20` in ABI 7
(nvdisasm `SHF_BARRIERS=1` on the 19 kernels that use BAR.SYNC) and EIATTR_NUM_BARRIERS (0x4c, BVAL) in ABI 8 (the
softmax fwd kernel's "used 1 barriers" is NUM_BARRIERS = 1 with `.text` flags 0x6); smem = size of `.nv.shared.K`;
cmem[0] = size of `.nv.constant0.K` = 0x160 + parameter bytes; stack frame = EIATTR_FRAME_SIZE of the entry symbol.

Register count against the highest register touched: in all 76 kernels whose words all decode (58 direct-SASS, 18
ptxas-reference), `regcount = max_reg_used + 3` exactly (with the operand widths of 2.6). SPEC check 708 requires at
least this slack.

## 4 File layout

All 78 files: header; section contents packed in section-index order from byte 64, each at
`alignup(previous end, sh_addralign)` with zero padding (NOBITS sections take no bytes; several `.nv.shared.*` share one
offset); section header table at `alignup(end, 8)`; program header table immediately after it; end of file right
after the program headers. Section order observed: null, .shstrtab, .strtab, .symtab, .debug_frame, [notes], .nv.info,
.nv.info.K…, .nv.callgraph, .nv.rel.action, .rel.debug_frame, [.nv.constant3], .nv.constant0.K/.nv.constant2.K…,
.text.K…, .nv.shared.K…; all `sh_addr` are 0.

Program headers: PT_PHDR (R+X, the header table), PT_LOAD R+X covering exactly the SHF_ALLOC PROGBITS sections
(constant banks and code), an extra PT_LOAD R+W with file size 0 and memory size = sum of all `.nv.shared` sizes when
shared memory exists (15 files), and a final PT_LOAD R+X of the header table again (the 12 Rattle-synthesized files
follow the same layout). All vaddr/paddr are 0, alignment 8.

Notes (ABI 8 only, 14 ptxas-scaffold files; the 12 Rattle-synthesized files carry their own tool strings "rattle",
"Rattle-O3 sm_75", "rattle-tcb", "-arch sm_75 -m 64 " in a 104-byte tkinfo note): `.note.nv.tkinfo` (168 bytes; name "NVIDIA Corp", type 2000, descriptor = u32 2, u32 0,
four u32 offsets into a string pool holding "ptxas", "Cuda compilation tools, release 13.2, V13.2.86",
"Build cuda_13.2.r13.2/compiler.37953736_0", "-v  -O 3 -arch sm_75 ") and `.note.nv.cuinfo` (32 bytes; type 1000,
descriptor u16 2, u16 0x4b = SM 75, u32 0x84 = CUDA 13.2, equal to every kernel's EIATTR_CUDA_API_VERSION).

String tables: ptxas keeps names of sections it removed (`.symtab_shndx`, `.nv.prototype`, `.rela.debug_frame`,
`.rel.nv.constant0.K`, `.nv.shared.K` when there is no shared memory); those bytes are never referenced.

Symbols: null; SECTION symbols (LOCAL, name = section name) for .text.K, .nv.constant0.K, .debug_frame, .nv.callgraph,
.nv.rel.action, .nv.shared.K, notes, constant banks 2/3; internal subroutines `$__internal_N_$__cuda_sm…` as LOCAL FUNC
(6 direct-SASS files) or WEAK FUNC (12 ptxas files), placed **below** `sh_info` of `.symtab` together with the locals;
kernel entries GLOBAL FUNC with `st_other = 0x10` (STO_CUDA_ENTRY), value 0, size = `.text.K` size; OBJECT symbols
only in `.nv.constant3` (ptxas files).

## 5 Relocations and `.debug_frame`

Only `.rel.debug_frame` exists; every entry is type 2 (R_CUDA_64, 8 bytes) against a kernel entry symbol, unsorted.
`.debug_frame` holds DWARF64 records: one CIE at offset 0 for the kernel; per internal function an extra CIE (whose
CFA program embeds one relocated 8-byte address with addend 0) and an FDE whose CIE pointer is that CIE's offset. Each
FDE's initial location (record offset + 20) is relocated against the kernel symbol with an in-place addend equal to the
function's offset (0 for the kernel itself); the address range equals the internal function's `st_size`, and for the
kernel the distance to its first internal function (its whole size when it has none). `.nv.rel.action` (16 bytes) and
`.nv.callgraph` (four `(0, −1…−4)` entries) are byte-identical in all 66 NVIDIA-scaffold files, including files with
calls; the 12 Rattle-synthesized files have neither, and no `.debug_frame`/`.rel.debug_frame` either.

## 6 `.nv.info` attributes found

Format byte 4 = size-prefixed payload, 3 = 16-bit value in the header, 2 = 8-bit value plus a zero pad byte; no
format-1 records. Global `.nv.info`: REGCOUNT 0x2f (one per kernel, value = sh_info >> 24), FRAME_SIZE 0x11 (one per
function including internal ones, always 0), MIN_STACK_SIZE 0x12 (per kernel, sometimes per internal function, often
duplicated with the same value — 81 duplicate pairs; always 0). Per kernel: SW_WAR 0x36 = 1; CUDA_API_VERSION 0x37
∈ {0x7c, 0x80, 0x81, 0x84}; PARAM_CBANK 0x0a = (section symbol of .nv.constant0.K, offset 0x160, size); CBANK_PARAM_SIZE
0x19 (HVAL); KPARAM_INFO 0x17 per parameter (index 0, ordinal, offset, flags 0x1f000 + size·2^18, sizes 4 and 8 only,
916 records, listed in descending ordinal order in all 168 kernels); MAXREG_COUNT 0x1b = 0xff; EXIT_INSTR_OFFSETS 0x1c = every EXIT
offset; optional REQNTID 0x10 (256,1,1 or 32,1,1), CRS_STACK_SIZE 0x1e = 0, COOP_GROUP_INSTR_OFFSETS 0x28 with
COOP_GROUP_MASK_REGIDS 0x29 (one word per listed instruction: 0xffffffff, or 0x05000003 / 0x0500000d in two ptxas
files), INT_WARP_WIDE_INSTR_OFFSETS 0x31 (2 ptxas files); ABI 8 only: NUM_BARRIERS 0x4c (BVAL 1 when BAR is used),
unknown 0x5f (HVAL 0) and unknown 0x66 (u32 3). COOP_GROUP_INSTR_OFFSETS lists every SHFL outside internal functions
plus every CALL to an internal shfl-sync routine, and nothing else (all 22 direct-SASS kernels that have it).

## 6.1 Register widths (def-use corroboration)

| operand component | def-use evidence (linear scan of every fully decodable kernel) |
|---|---|
| CS2R [805] Rd dst upper R+1 | NOT read before overwrite/end 28 |
| IMAD.WIDE.U32 [625] Rd dst upper R+1 | read later 270 |
| IMAD.WIDE.U32 [825] Rc src upper R+1 | written earlier 138 |
| IMAD.WIDE.U32 [825] Rd dst upper R+1 | read later 138 |
| LDG.E.128.SYS [381] Ra src upper R+1 | written earlier 78 |
| LDG.E.128.SYS [381] Rd dst upper R+1 | read later 78 |
| LDG.E.128.SYS [381] Rd dst upper R+2 | read later 78 |
| LDG.E.128.SYS [381] Rd dst upper R+3 | read later 78 |
| LDG.E.64.SYS [381] Ra src upper R+1 | written earlier 5 |
| LDG.E.64.SYS [381] Rd dst upper R+1 | read later 5 |
| LDG.E.SYS [381] Ra src upper R+1 | written earlier 144 |
| RET.REL.NODEC [950] Ra src upper R+1 | written earlier 11 |
| STG.E.128.SYS [386] Ra src upper R+1 | written earlier 72 |
| STG.E.128.SYS [386] Rb src upper R+1 | written earlier 64 |
| STG.E.128.SYS [386] Rb src upper R+2 | written earlier 64 |
| STG.E.128.SYS [386] Rb src upper R+3 | written earlier 64 |
| STG.E.64.SYS [386] Ra src upper R+1 | written earlier 2 |
| STG.E.64.SYS [386] Rb src upper R+1 | written earlier 2 |
| STG.E.SYS [386] Ra src upper R+1 | written earlier 76 |

Every 64- and 128-bit operand of IMAD.WIDE, LDG/STG `.E` addresses and `.64`/`.128` data is corroborated (the upper
registers are written before use or read after definition). CS2R's upper register is never read before being
overwritten (15 instances), and the RET pair's upper register is only "written earlier" by unrelated instructions; no
kernel has either as its maximum register, so ptxas register counts cannot discriminate. Both are counted as 2 registers
(conservative; lower confidence).

## 7 Disagreements, anomalies and gaps

* **Task list versus build files.** The task named `dot-dyadic-device-bench*` as a direct-SASS study; its build script
  runs `ptxas -v -arch=sm_75 neural.ptx` (probe.cubin likewise comes from probe.ptx), so both cubins are
  ptxas-reference. `dot-sakana-subword-k32*/rattle_gpu_k16.cubin` is ptxas output of Rattle-emitted PTX
  (`/var/tmp/rattle-gpu-dblock-k16-20261225/rattle_cuda.py`); only its `rgpu_*` cubins (= swiglu modes 0–3) are direct
  SASS.
* **Corpus grew during the work.** The 12 softmax-v2 cubins (`agy-rattle-gpu-fp32-softmax-v2-20261227/out/cubins`,
  written 00:36) appeared after the first scan and were added by a second scan; copies under release folders of other
  studies are listed as extra sources only.
* **Rattle-synthesized scaffolds (found by the third scan, 01:36).** The 12 cubins in
  `agy-rattle-gpu-tcb-elimination-20261227/out/rattle_zero_scaffold_cubins` (ELF built from scratch by the Rattle
  function `rattle_elf64_build_sm75_cubin`; `.text` byte-identical to the 12 softmax-v2 kernels; a GTX 1650 run is
  recorded by that study) are direct SASS but are **not accepted** (code 305). They omit `.debug_frame`,
  `.rel.debug_frame`, `.nv.callgraph` and `.nv.rel.action`, and differ from every NVIDIA-produced file in five further
  places: ABI-8 identification with the barrier count in the `.text` flags (0x100006, the ABI-7 rule) and no
  EIATTR_NUM_BARRIERS (4 kernels); EIATTR_CRS_STACK_SIZE with an 8-byte payload (0x10, 0x40) where all 58
  NVIDIA-produced instances have one u32 = 0; `.nv.shared` flags 0x3 (SHF_INFO_LINK missing while sh_info names the
  kernel; 4 kernels); no COOP_GROUP_INSTR_OFFSETS/MASK_REGIDS although every kernel has SHFL instructions (ptxas lists
  all of them); CALL instructions whose targets have no FUNC symbol and no FDE (4 kernels). nvdisasm 12.8.90 decodes
  them (it prints the CALL targets as anonymous labels). Whether the driver uses the missing or changed metadata is not
  known; the empirical GPU run shows it tolerated them for those launches. These are reported as deviations, not
  hidden; no check was relaxed.
* **Known defective kernel accepted.** `da777ff982bf` (original LastKV mode 4) was rejected on the GPU because of a
  stall field; it passes every check (scheduling is out of scope).
* **Superseded build.** `46abf5f3705c` is codex-huber run 3; the published Huber cubin is run 4 (`3cdd88b4d1e5`).
* **dot_cubins provenance.** `173a24ffa7c0` and `408e3117afe9` are "Dot's committed direct-SASS" cubins according to the
  softmax README; the emitting program is not on geth.
* **Lower-confidence items.** CS2R and RET widths (6.1); local-memory opcodes 0x183/0x187 (no instance anywhere);
  EIATTR 0x5f/0x66 (unnamed by nvdisasm 12.8.90); the 90 forms seen only in generated listings (confidence B).
* No listing, found or generated, disagrees with the bytes or with the decoder.
