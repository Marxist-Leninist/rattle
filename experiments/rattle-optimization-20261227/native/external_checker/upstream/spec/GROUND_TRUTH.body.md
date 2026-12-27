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

<<GT_LISTINGS>>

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

<<GT_FIELDSTATS>>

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

<<GT_FIELDS>>

### 2.5 Per form

`found-listing words` > 0 means confidence A in SPEC table 10.3; otherwise B (generated nvdisasm 12.8.90 only).
28 forms are A, 90 forms are B. Several forms are printed under nvdisasm pseudo-op names that depend on operand values
(for example IMAD with RZ sources is printed `IMAD.MOV.U32`, with a power-of-two immediate `IMAD.SHL.U32`); the
canonical name drops `.MOV`, `.SHL` and `.IADD`. Each form maps to exactly one canonical mnemonic.

<<GT_FORMS>>

## 3 Metadata locations against ptxas `-v` info

<<GT_PTXAS>>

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

<<GT_WIDTHS>>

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
