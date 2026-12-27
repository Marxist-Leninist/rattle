# SPEC — exact checks for NVIDIA sm_75 cubins emitted by direct-SASS Rattle programs

Version 1, 2026-12-27. Owner of this file: claude-code-verify-20261226 (tcb/spec). Reference implementation:
`tcb/oracle/oracle.py` (Python 3 standard library, `python3 -I`). Evidence: `tcb/spec/GROUND_TRUTH.md`.
Generated tables in sections 10.2, 10.3 and 12 come from `tcb/spec/tools/gen_spec_tables.py`; everything else is
hand-written and the oracle is a direct transcription of it.

The checker is a total function `check(B, L) -> code` over a byte string `B[0..L)`. Code 0 means accept. A
second function `fact(B, L, which) -> integer` (section 11) reports facts about accepted files.

## 0 Conventions

* All arithmetic is over the natural numbers ℕ. No value wraps. Where a condition is written `a + b <= c` an
  implementation with bounded integers must evaluate it without overflow (for example as `a <= c and b <= c - a`);
  the oracle uses unbounded Python integers. Every quantity read from the file is at most 2^64 − 1.
* `u8(o)`, `u16(o)`, `u32(o)`, `u64(o)` read little-endian unsigned integers at byte offset `o` of `B`. A check never
  reads outside `B[0..L)`: each read is guarded by an earlier check in the evaluation order (noted where it matters).
* `alignup(x, a) = a * ceil(x / a)` for `a >= 1`.
* A *string at offset o of a table* is the byte sequence from `o` up to (not including) the first 0 byte. String
  comparisons are byte-exact.
* An instruction word is 16 bytes at byte offset `off` of a `.text` section; `lo = u64(off)`, `hi = u64(off + 8)`,
  `w = lo + 2^64 * hi`, and `bits(p, n) = floor(w / 2^p) mod 2^n` (bit 0 is the least significant bit of byte 0).
* "R" registers: field value 255 is RZ (reads zero, writes discarded) and touches no register.
* Codes other than 0 and 1 are three digits `Gnn` (`G` = group). The first failing check in the evaluation order (section 1) determines
  the code. Within one numbered check, all failing elements yield the same code, so the order of elements only matters
  between different checks; every step below states its loop nesting.
* Resource bounds that keep the checker free of dynamic memory: `L <= 65536`; at most 256 sections; at most 4096
  symbols; at most 4096 instruction words in total (65536 / 16); `.nv.info` records are bounded by section sizes;
  the largest nested loop is the pairwise relocation check (at most 4096 · 4095 / 2 pairs).

## 1 Evaluation order

1. Code 1 (size bound).
2. Group 1xx in id order.
3. Group 2xx: 201; then for each section index i = 1 … shnum−1 the checks 202, 203, 204, 205, 206, 207, 208 in that
   order; then 209; then 210 over the padding gaps in increasing file order.
4. Group 3xx in the order written in section 5 (it is numeric order).
5. Group 4xx in the order written in section 6.
6. Group 5xx in the order written in section 7.
7. Group 6xx in the order written in section 8.
8. Group 8xx in id order.
9. Group 7xx: for each `.text.K` section in increasing section index, the checks 701 … 715 in numeric order, each
   check scanning the instruction words in increasing offset.

Group 8xx is evaluated before group 7xx so that every structural check (groups 1–6 and 8) has run before the
instruction-level checks; a ptxas-built kernel that uses instruction forms outside the whitelist therefore receives
705 only if it is structurally sound.

## 2 Size bound

| id | definition | why | corpus |
|---|---|---|---|
| 1 | `L > 65536` | bounded checker; all direct-SASS cubins are at most 10,272 bytes | 2 ptxas-reference files (102,688 and 106,720 bytes) receive code 1 |

## 3 Group 1xx — ELF header (bytes 0..63)

Let `abi = B[8]` once 106 has passed. `e_phoff = u64(32)`, `e_shoff = u64(40)`, `e_flags = u32(48)`,
`e_phnum = u16(56)`, `e_shnum = u16(60)`, `e_shstrndx = u16(62)`.

| id | definition (fails when false) | why |
|---|---|---|
| 101 | `L >= 64` | the ELF64 header is 64 bytes |
| 102 | `B[0..4) = 7F 45 4C 46` | ELF magic |
| 103 | `B[4] = 2` | ELFCLASS64; the CUDA driver only loads 64-bit cubins |
| 104 | `B[5] = 1` | little-endian |
| 105 | `B[6] = 1` | EV_CURRENT |
| 106 | `(B[7], B[8]) ∈ {(0x33, 7), (0x41, 8)}` | CUDA OS/ABI. ABI 7 is the ptxas 12.x format (52 corpus files), ABI 8 the ptxas 13.2 format (14 ptxas-scaffold files: softmax v1 fwd/bwd and the 12 softmax-v2 kernels, plus the 12 Rattle-synthesized tcb-elimination files); fields that differ between the two are conditioned on `abi` below |
| 107 | `B[9..16)` all 0 | ELF padding |
| 108 | `u16(16) = 2` | ET_EXEC: the driver loads linked images |
| 109 | `u16(18) = 190` | EM_CUDA |
| 110 | `u32(20) ∈ {0x7c, 0x80, 0x81}` if `abi = 7`; `= 1` if `abi = 8` | e_version; ABI 7 stores the toolkit version (12.4/12.8/12.9), ABI 8 stores 1 |
| 111 | `u64(24) = 0` | e_entry is unused for cubins |
| 112 | `e_flags = 0x004b054b` if `abi = 7`; `= 0x06004b04` if `abi = 8` | SM 75 + virtual SM 75 + 64-bit address + unified texture mode; nvdisasm prints `EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM75 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM75)`. The checker only accepts sm_75 |
| 113 | `u16(52) = 64` | e_ehsize |
| 114 | `u16(54) = 56` | e_phentsize |
| 115 | `u16(58) = 64` | e_shentsize |
| 116 | `2 <= e_shnum <= 256` | bounded loops; at least the null section and one more |
| 117 | `3 <= e_phnum <= 4` | the corpus layout (section 9): PHDR, LOAD, optional shared LOAD, LOAD |
| 118 | `1 <= e_shstrndx < e_shnum` | section-name table index |
| 119 | `e_shoff >= 64`, `e_shoff mod 8 = 0`, `e_shoff <= L` and `64·e_shnum <= L − e_shoff` | section header table inside the file |
| 120 | `e_phoff = e_shoff + 64·e_shnum` | ptxas layout: program headers immediately follow the section headers |
| 121 | `L = e_phoff + 56·e_phnum` | the program headers end the file; no trailing bytes |

All 78 corpus files pass 101–121 except the 2 files that already failed code 1.

## 4 Group 2xx — section header table and file layout

Section header i (i < e_shnum) is the 64 bytes at `e_shoff + 64·i`: `sh_name = u32(+0)`, `sh_type = u32(+4)`,
`sh_flags = u64(+8)`, `sh_addr = u64(+16)`, `sh_offset = u64(+24)`, `sh_size = u64(+32)`, `sh_link = u32(+40)`,
`sh_info = u32(+44)`, `sh_addralign = u64(+48)`, `sh_entsize = u64(+56)`. NOBITS means `sh_type = 8`.
Define `end_0 = 64` and, after section i has passed 202–208, `end_i = sh_offset_i + (sh_size_i if not NOBITS else 0)`.

| id | definition (fails when false) | why |
|---|---|---|
| 201 | the 64 bytes of section header 0 are all 0 | SHN_UNDEF entry |
| 202 | `sh_type ∈ {1, 2, 3, 7, 8, 9, 0x70000000, 0x70000001, 0x7000000b}` | PROGBITS, SYMTAB, STRTAB, NOTE, NOBITS, REL, CUDA_INFO, CUDA_CALLGRAPH, CUDA_RELOCINFO: the only types in the corpus |
| 203 | `sh_addr = 0` | cubin sections are not pre-linked to addresses |
| 204 | `sh_addralign ∈ {1, 4, 8, 16, 128}` | observed alignments; `.text` must be 128 (307) |
| 205 | `sh_entsize = 24` for SYMTAB, 16 for REL, 8 for CUDA_CALLGRAPH and CUDA_RELOCINFO, 0 for every other type | record sizes |
| 206 | not NOBITS: `sh_offset <= L` and `sh_size <= L − sh_offset`; NOBITS: `sh_offset <= L` | contents inside the file |
| 207 | `sh_entsize = 0` or `sh_size mod sh_entsize = 0` | whole records |
| 208 | `sh_offset_i = alignup(end_{i−1}, sh_addralign_i)` | canonical ptxas layout: contents are packed in section-index order from byte 64 with only alignment padding. Implies that contents do not overlap each other or the ELF header, and lets later checks use one linear pass |
| 209 | `e_shoff = alignup(end_{shnum−1}, 8)` | the section header table follows the last section's contents |
| 210 | every padding byte is 0: the bytes `[end_{i−1}, sh_offset_i)` for i = 1 … shnum−1 and `[end_{shnum−1}, e_shoff)` | no hidden data outside sections |

Corpus: all 76 files that reach group 2 pass (including the 12 Rattle-synthesized files); layout facts in GROUND_TRUTH.md section 4.

## 5 Group 3xx — string tables, section roles, symbol table

Let `SH` be section `e_shstrndx`.

| id | definition (fails when false) | why |
|---|---|---|
| 301 | `SH.sh_type = 3`, `SH.sh_size >= 1`, the first and the last byte of `SH` are 0 | every name is then a terminated string inside `SH` |
| 302 | for i = 0 … shnum−1: `sh_name_i < SH.sh_size`; `name_i` = string at `SH.sh_offset + sh_name_i` | section names |
| 303 | for i = 1 … shnum−1: `name_i` has a role (below) | only known sections |
| 304 | for all i < j (i, j ≥ 1): `name_i ≠ name_j` | unique names (implies at most one of each exact role and one companion per kernel) |
| 305 | each of `.shstrtab .strtab .symtab .debug_frame .rel.debug_frame .nv.info .nv.callgraph .nv.rel.action` exists (checked in this order); then `name_{e_shstrndx} = ".shstrtab"`; then at least one `.text.` section exists | mandatory sections, present in all 66 files whose scaffold comes from ptxas. The 12 Rattle-synthesized files (tcb-elimination study) have none of `.debug_frame`, `.rel.debug_frame`, `.nv.callgraph`, `.nv.rel.action` and fail here (section 13) |
| 306 | `abi = 8`: both `.note.nv.tkinfo` and `.note.nv.cuinfo` exist; `abi = 7`: neither exists | the two ABIs |
| 307 | for i = 1 … shnum−1: the attributes of section i equal the row of its role in table 5.1 | the loader and nvdisasm interpret sections by type, flags, link and info |
| 308 | for each `.text.K` (increasing index): sections `.nv.info.K` and `.nv.constant0.K` exist | each kernel needs its attribute section and constant bank 0 |
| 309 | `.strtab` size ≥ 1, first and last byte 0 | symbol names are terminated strings |
| 310 | `nsym = size(.symtab) / 24` satisfies `1 <= nsym <= 4096` | bounded loops |
| 311 | `1 <= sh_info(.symtab) <= nsym` | index of the first global symbol |
| 312 | symbol 0 is 24 zero bytes | STN_UNDEF |
| 313–319 | for k = 1 … nsym−1, the checks 313, 314, 315, 316 and then the one of 317/318/319 that matches the type | see table 5.2 |
| 320 | for each `.text.K` (increasing index): with `e = sh_info(.text.K) mod 2^24`: `1 <= e < nsym`, symbol e is FUNC with `st_other = 0x10` and `st_shndx = ` this section, and exactly one symbol in 1 … nsym−1 is FUNC with `st_other = 0x10` and `st_shndx = ` this section | the driver finds the kernel through this symbol; its index is also referenced by REGCOUNT/FRAME_SIZE records |
| 321 | for each `.nv.constant0.K` (increasing index): a SECTION symbol refers to it | PARAM_CBANK (601) refers to that symbol |

**Roles.** A name is a role if it equals one of the exact names `.shstrtab .strtab .symtab .debug_frame
.rel.debug_frame .nv.info .nv.callgraph .nv.rel.action .nv.constant3 .note.nv.tkinfo .note.nv.cuinfo`, or if it is
`P` + `K` for a prefix `P ∈ {.text., .nv.info., .nv.constant0., .nv.constant2., .nv.shared.}` (tested in this order,
the first prefix that is a prefix of the name decides) and a kernel name `K` of at least one byte, every byte in
0x21 … 0x7e. No prefix is a prefix of another prefix. For a prefix role, `T(K)` denotes the index of the section named
`.text.K` (it may not exist; then the rows that mention it fail).

**Table 5.1 — role attributes** (`sh_entsize` is already fixed by 205; `idx(n)` is the index of the section named n)

| role | sh_type | sh_flags | sh_addralign | sh_link | sh_info |
|---|---|---|---|---|---|
| `.shstrtab`, `.strtab` | 3 | 0 | 1 | 0 | 0 |
| `.symtab` | 2 | 0 | 8 | idx(.strtab) | (311) |
| `.debug_frame` | 1 | 0 | 1 | 0 | 0 |
| `.rel.debug_frame` | 9 | 0x40 | 8 | idx(.symtab) | idx(.debug_frame) |
| `.nv.info` | 0x70000000 | 0 | 4 | idx(.symtab) | 0 |
| `.nv.callgraph` | 0x70000001 | 0 | 4 | idx(.symtab) | 0 |
| `.nv.rel.action` | 0x7000000b | 0 | 8 | 0 | 0 |
| `.nv.constant3` | 1 | 0x2 | 1 or 8 | 0 | 0 |
| `.note.nv.tkinfo` | 7 | 0x2000000 | 4 | 0 | 0 |
| `.note.nv.cuinfo` | 7 | 0x1000000 | 4 | idx(.note.nv.tkinfo) | 0 |
| `.text.K` | 1 | abi 7: `6 + 2^20·nbar` with `nbar <= 16` (i.e. `sh_flags mod 2^20 = 6` and `floor(sh_flags / 2^20) <= 16`); abi 8: exactly 6 | 128 | idx(.symtab) | `floor(sh_info / 2^24) >= 1` (the register count) |
| `.nv.info.K` | 0x70000000 | 0x40 | 4 | idx(.symtab) | T(K) |
| `.nv.constant0.K`, `.nv.constant2.K` | 1 | 0x42 | 4 | 0 | T(K) |
| `.nv.shared.K` | 8 | 0x43 | 4 or 16 | 0 | T(K) |

Why: SHF_ALLOC (2) marks what the driver uploads (constant banks, code); SHF_EXECINSTR (4) marks code; SHF_WRITE (1)
on shared memory; SHF_INFO_LINK (0x40) says sh_info is a section index. In ABI 7 the barrier count lives in bits
20+ of the `.text` flags (nvdisasm prints `SHF_BARRIERS=n`); ABI 8 moved it to EIATTR_NUM_BARRIERS (512, 710).
The register count is `floor(sh_info / 2^24)` (nvdisasm prints `SHI_REGISTERS=n`; it equals ptxas
"Used N registers" in all 60 recorded ptxas lines, GROUND_TRUTH.md section 3).

**Table 5.2 — symbol k** (24 bytes at `off(.symtab) + 24k`: `st_name = u32(+0)`, `st_info = u8(+4)`,
`st_other = u8(+5)`, `st_shndx = u16(+6)`, `st_value = u64(+8)`, `st_size = u64(+16)`; `bind = floor(st_info/16)`,
`type = st_info mod 16`)

| id | definition (fails when false) | why |
|---|---|---|
| 313 | `st_name < size(.strtab)`; the name is the string at `off(.strtab) + st_name` | terminated names |
| 314 | `bind ∈ {0, 1, 2}`, `type ∈ {1, 2, 3}`, `st_other ∈ {0, 0x10}`, and `st_other = 0x10` only if `type = 2` | LOCAL/GLOBAL/WEAK; OBJECT/FUNC/SECTION; 0x10 = STO_CUDA_ENTRY |
| 315 | `1 <= st_shndx < e_shnum` | no undefined/absolute symbols in a linked cubin |
| 316 | `k >= sh_info(.symtab)` exactly when `bind = 1` (GLOBAL) | ptxas places LOCAL **and WEAK** symbols below sh_info (WEAK internal functions in 12 ptxas-reference files, LOCAL ones in 6 direct-SASS files), GLOBAL symbols at and above it |
| 317 | type 3 (SECTION): `st_info = 0x03`, `st_other = 0`, `st_value = 0`, `st_size = 0`, the name equals the name of section `st_shndx`, and no earlier SECTION symbol has the same `st_shndx` | section symbols are referenced by index from `.nv.info.K` |
| 318 | type 2 (FUNC): section `st_shndx` has role `.text.`; if `st_other = 0x10` (entry): `st_info = 0x12`, `st_value = 0`, `st_size = size(.text.K)`, name = K; otherwise (internal function): `st_info ∈ {0x02, 0x22}`, `st_value mod 16 = 0`, `st_value < size(.text.K)`, `st_size >= 16`, `st_size mod 16 = 0`, `st_size <= size(.text.K) − st_value`, name non-empty | the kernel covers its section; internal subroutines (`$__internal_*`) are word-aligned ranges inside it |
| 319 | type 1 (OBJECT): `st_info = 0x01`, `st_other = 0`, section `st_shndx` has role `.nv.constant3`, `st_size >= 1`, `st_value <= size(sec)` and `st_size <= size(sec) − st_value` | constant-bank-3 tables (ptxas-reference files only) |

## 6 Group 4xx — relocations, `.debug_frame`, fixed tables

Relocation j (j = 0 … nrel−1, `nrel = size(.rel.debug_frame) / 16`) is `r_offset = u64(+0)`, `r_info = u64(+8)`,
`r_type = r_info mod 2^32`, `r_sym = floor(r_info / 2^32)`. `DS = size(.debug_frame)`, `D0 = off(.debug_frame)`.

| id | definition (fails when false) | why |
|---|---|---|
| 401 | for j in order: `r_type = 2` (R_CUDA_64; writes 8 bytes `S + A`) | the only relocation type in the corpus |
| 402 | (same loop, after 401) `1 <= r_sym < nsym` and symbol `r_sym` is a FUNC with `st_other = 0x10` | every relocation in the corpus is against a kernel entry symbol |
| 403 | (same loop, after 402) `r_offset <= DS` and `8 <= DS − r_offset` | the 8-byte target lies inside `.debug_frame` |
| 404 | for all j < j′ (lexicographic): `r_offset_j + 8 <= r_offset_j′` or `r_offset_j′ + 8 <= r_offset_j` | targets do not overlap (ptxas emits them unsorted) |
| 405 | for j in order: the implicit addend `A_j = u64(D0 + r_offset_j)` satisfies `A_j mod 16 = 0` and `A_j < size(section of r_sym)` | REL relocations keep the addend in place; here it is a code offset inside the kernel's `.text` |
| 406 | `.debug_frame` structure, below | the frame table ties every function's address range to the symbol table |
| 407 | `.nv.rel.action` is exactly the 16 bytes `73 00 00 00 00 00 00 00 00 00 00 11 25 00 05 36` | identical in all 66 files that have it; semantics not public, so only this value is accepted |
| 408 | `.nv.callgraph` is exactly the 32 bytes of the four entries `(0, 0xffffffff) (0, 0xfffffffe) (0, 0xfffffffd) (0, 0xfffffffc)` (u32 pairs) | identical in all 66 files that have it, including files with internal calls |

**406 in detail.** Records are DWARF64 CIE/FDE records. Start with `p = 0`, an empty CIE list, `count[k] = 0` for
every symbol, `used[j] = false`. While `p < DS`:
(a) `DS − p >= 12` and `u32(D0+p) = 0xffffffff`; (b) `len = u64(D0+p+4)` with `8 <= len <= DS − p − 12`;
(c) `id = u64(D0+p+12)`. If `id = 2^64 − 1` the record is a CIE: append `(p, p+20, p+12+len)`. Otherwise it is an
FDE and must satisfy: `p > 0`; `id` equals the offset of a CIE appended earlier; `len >= 24`; some relocation j has
`r_offset_j = p + 20` (set `used[j] = true`). Let `E = r_sym_j`, `t = st_shndx(E)`, `A = A_j`, and
`I = {internal FUNC symbols m (st_other = 0) with st_shndx(m) = t}`. If `A = 0`, the described function is `F = E` and
`R = min({st_value(m) : m ∈ I} ∪ {st_size(E)})`; otherwise exactly one `m ∈ I` has `st_value(m) = A`, `F = m` and
`R = st_size(m)`. Require `u64(D0+p+28) = R` and increment `count[F]`. (d) If `p = 0` the record must be a CIE.
Then `p = p + 12 + len`. After the loop: `DS > 0`; for every FUNC symbol k in index order `count[k] = 1`; for every
relocation j with `used[j] = false`, in index order, `A_j = 0` and the target `[r_offset_j, r_offset_j + 8)` lies inside
the body `[p_c + 20, end_c)` of some CIE (ptxas puts one relocated address in each internal function's CIE).

## 7 Group 5xx — `.nv.info` records

A record at position p of an `.nv.info*` section (offset O, size N) is: format `f = u8(O+p)`, attribute
`a = u8(O+p+1)`; for `f = 4` (SVAL) a payload size `n = u16(O+p+2)` and payload bytes `[O+p+4, O+p+4+n)`, total
`4 + n` bytes; for `f = 3` (HVAL) the value `u16(O+p+2)`, total 4 bytes; for `f = 2` (BVAL) the value `u8(O+p+2)`
and pad byte `u8(O+p+3)`, total 4 bytes. Parsing starts at p = 0 and continues while `p < N`.

Step A parses the global `.nv.info`, then step B parses, for each `.text.K` in increasing section index, its `.nv.info.K`;
per record, in record order:

| id | definition (fails when false) | why |
|---|---|---|
| 501 | `N − p >= 4` | complete record header |
| 502 | `f ∈ {2, 3, 4}` | EIFMT_BVAL/HVAL/SVAL; EIFMT_NVAL (1) never occurs |
| 503 | `f = 4`: `n mod 4 = 0` and `n <= N − p − 4` | payload inside the section, 4-byte records |
| 504 | the attribute is allowed for the section with that format and payload size (table 7.1); for `f = 2` the pad byte is 0 | only attributes whose layout was established |

**Table 7.1 — allowed attributes** (names as printed by nvdisasm 12.8.90; `—` = nvdisasm prints `<unknown>`)

| section | attr | name | f | payload | layout |
|---|---|---|---|---|---|
| `.nv.info` | 0x2f | EIATTR_REGCOUNT | 4 | 8 | u32 symbol index, u32 registers |
| `.nv.info` | 0x11 | EIATTR_FRAME_SIZE | 4 | 8 | u32 symbol index, u32 bytes |
| `.nv.info` | 0x12 | EIATTR_MIN_STACK_SIZE | 4 | 8 | u32 symbol index, u32 bytes |
| `.nv.info.K` | 0x0a | EIATTR_PARAM_CBANK | 4 | 8 | u32 symbol index of the `.nv.constant0.K` section symbol, u16 offset, u16 size |
| `.nv.info.K` | 0x10 | EIATTR_REQNTID | 4 | 12 | u32 x, y, z |
| `.nv.info.K` | 0x17 | EIATTR_KPARAM_INFO | 4 | 12 | u32 index, u16 ordinal, u16 offset, u32 flags (bits 0–7 log alignment, 8–11 space, 12–16 cbank, 17 is-cbank, 18–31 size in bytes) |
| `.nv.info.K` | 0x19 | EIATTR_CBANK_PARAM_SIZE | 3 | — | u16 parameter bytes |
| `.nv.info.K` | 0x1b | EIATTR_MAXREG_COUNT | 3 | — | u16 |
| `.nv.info.K` | 0x1c | EIATTR_EXIT_INSTR_OFFSETS | 4 | 4·n, n ≥ 1 | u32 byte offsets in `.text.K` |
| `.nv.info.K` | 0x1e | EIATTR_CRS_STACK_SIZE | 4 | 4 | u32 |
| `.nv.info.K` | 0x28 | EIATTR_COOP_GROUP_INSTR_OFFSETS | 4 | 4·n, n ≥ 1 | u32 byte offsets |
| `.nv.info.K` | 0x29 | EIATTR_COOP_GROUP_MASK_REGIDS | 4 | 4·n, n ≥ 1 | u32 per coop instruction |
| `.nv.info.K` | 0x31 | EIATTR_INT_WARP_WIDE_INSTR_OFFSETS | 4 | 4·n, n ≥ 1 | u32 byte offsets |
| `.nv.info.K` | 0x36 | EIATTR_SW_WAR | 4 | 4 | u32 |
| `.nv.info.K` | 0x37 | EIATTR_CUDA_API_VERSION | 4 | 4 | u32 |
| `.nv.info.K` (abi 8 only) | 0x4c | EIATTR_NUM_BARRIERS | 2 | — | u8 |
| `.nv.info.K` (abi 8 only) | 0x5f | — | 3 | — | u16 |
| `.nv.info.K` (abi 8 only) | 0x66 | — | 4 | 4 | u32 |

Step C, global records in order, then step D, then step E for each kernel (`.text.K` in increasing index):

| id | definition (fails when false) | why |
|---|---|---|
| 505 | (C) payload u32 0 is a symbol index `1 <= s < nsym`; for REGCOUNT it is an entry FUNC symbol, for FRAME_SIZE and MIN_STACK_SIZE any FUNC symbol | records describe functions |
| 506 | (C) a record with the same (attribute, symbol) as an earlier record has the same value | ptxas repeats MIN_STACK_SIZE (81 duplicate pairs in the corpus), always with equal values |
| 507 | (C) FRAME_SIZE and MIN_STACK_SIZE values are 0 | every corpus function has a 0-byte frame; with 703 this means no local memory and no ABI stack anywhere |
| 508 | (D) for every FUNC symbol k in index order: an entry symbol has REGCOUNT, FRAME_SIZE and MIN_STACK_SIZE records; an internal function has a FRAME_SIZE record | the driver sizes registers and stack per function |
| 509 | (E) the REGCOUNT value of the kernel's entry symbol equals `floor(sh_info(.text.K) / 2^24)` | the two copies of the register count agree (they do in all files) |
| 510 | (E) no attribute other than 0x17 occurs twice in `.nv.info.K` (records in order) | singletons |
| 511 | (E) present: 0x0a, 0x19, 0x1b, 0x1c, 0x36, 0x37 (in this order); for abi 8 also 0x5f, 0x66 | always present in the corpus |
| 512 | (E) SW_WAR = 1; CUDA_API_VERSION ∈ {0x7c, 0x80, 0x81, 0x84}; MAXREG_COUNT = 0xff; if present: CRS_STACK_SIZE = 0, 1 <= NUM_BARRIERS <= 16, attr 0x5f = 0, attr 0x66 = 3 | the only observed values; the two unknown attributes are accepted only with their observed values |
| 513 | (E) if REQNTID is present: x, y, z >= 1 and `x·y·z <= 1024` | a required block shape the launcher must use (reported as facts 16–18) |
| 514 | (E) 0x28 and 0x29 are both present or both absent; equal payload sizes; every 0x29 word is 0xffffffff or has `floor(w/2^24) = 5` and `w mod 2^24 < 255`; the 0x28 offsets are strictly increasing, multiples of 16 and `< size(.text.K)` | the coop-instruction list and its per-instruction mask-register list are parallel arrays (0xffffffff = immediate full mask; 0x05xxxxxx = mask in register xx, seen only in ptxas files) |
| 515 | (E) EXIT_INSTR_OFFSETS: strictly increasing, multiples of 16, `< size(.text.K)` | the driver patches/uses these instruction offsets |
| 516 | (E) if 0x31 is present: strictly increasing, multiples of 16, `< size(.text.K)` | same, ptxas files only |

## 8 Group 6xx — parameters and constant bank 0

For each `.text.K` in increasing index (`psize` = CBANK_PARAM_SIZE value; KPARAM_INFO records in record order):

| id | definition (fails when false) | why |
|---|---|---|
| 601 | PARAM_CBANK: symbol index = the SECTION symbol of `.nv.constant0.K`, offset = 0x160, size = psize | parameters start at byte 0x160 of constant bank 0 on sm_75 (bytes 0..0x15f are driver-reserved: c[0x0][0x0] = ntid.x, c[0x0][0x28] = local-memory window, …) |
| 602 | `size(.nv.constant0.K) = 0x160 + psize` | equals ptxas "cmem[0]" in all 54 recorded lines |
| 603 | every byte of `.nv.constant0.K` is 0 | the driver fills the bank; file contents are placeholders |
| 604 | each KPARAM_INFO: index = 0, `flags mod 2^18 = 0x1f000` (cbank 0x1f, space 0, log-align 0), size = `floor(flags/2^18) ∈ {4, 8}` | observed in all 916 records |
| 605 | each KPARAM_INFO ordinal is `< n` (n = number of KPARAM_INFO records) and not seen before | ordinals 0 … n−1 |
| 606 | for ordinal q = 0 … n−1 (offset o_q, size s_q): `o_q mod s_q = 0`, `o_q >= o_{q−1} + s_{q−1}` (with `o_{−1} + s_{−1} = 0`), `o_q + s_q <= psize` | naturally aligned, ordered, non-overlapping, inside the parameter block |
| 607 | `psize = o_{n−1} + s_{n−1}` (0 when n = 0) | no trailing slack |
| 608 | `psize <= 4096` | sm_75 parameter limit (4 KiB) |
| 609 | if `.nv.constant2.K` exists: size ≥ 1 | ptxas-reference only |
| 610 | if `.nv.shared.K` exists: `1 <= size <= 49152` | static shared memory limit (48 KiB); equals ptxas "smem" |
| 611 | (after all kernels) if `.nv.constant3` exists: size ≥ 1 | ptxas-reference only |

## 9 Group 8xx — program headers and notes

Program header q (q < e_phnum) is 56 bytes at `e_phoff + 56q`: `(p_type u32, p_flags u32, p_offset, p_vaddr,
p_paddr, p_filesz, p_memsz, p_align)` (the last six are u64). Let `A` = the non-NOBITS sections with SHF_ALLOC set,
`lo = min sh_offset over A`, `hi = max (sh_offset + sh_size) over A`, and `NB` = the NOBITS sections.

| id | definition (fails when false) | why |
|---|---|---|
| 801 | `e_phnum = 3 + (1 if NB ≠ ∅ else 0)` | ptxas layout |
| 802 | header 0 = `(6, 5, e_phoff, 0, 0, 56·e_phnum, 56·e_phnum, 8)` | PT_PHDR R+X |
| 803 | `A ≠ ∅`; header 1 = `(1, 5, lo, 0, 0, hi − lo, hi − lo, 8)`; and for every non-NOBITS section with size > 0 (index order): it lies inside `[lo, hi)` exactly when it has SHF_ALLOC | the one PT_LOAD R+X segment covers exactly the constant banks and code |
| 804 | if NB ≠ ∅: header 2 = `(1, 6, sh_offset of the lowest-index NOBITS section, 0, 0, 0, Σ sizes of NB, 8)` | PT_LOAD R+W, zero file bytes, memory = all shared sections |
| 805 | header `e_phnum − 1` = `(1, 5, e_phoff, 0, 0, 56·e_phnum, 56·e_phnum, 8)` | final PT_LOAD of the header table |
| 806 | abi 8: `.note.nv.tkinfo` (offset o, size n): `n >= 48`, namesz `u32(o) = 12`, name bytes `B[o+12..o+24) = "NVIDIA Corp\0"`, type `u32(o+8) = 2000`; `ds = u32(o+4)` with `25 <= ds <= n − 24`, `n − 24 − ds < 4` and the bytes `[o+24+ds, o+n)` all 0; descriptor at `d = o + 24`: `u32(d) = 2`, `u32(d+4) = 0`; string pool `[d+24, d+ds)` of length `ds − 24 >= 1` whose last byte is 0; the four string offsets `u32(d+8)`, `u32(d+12)`, `u32(d+16)`, `u32(d+20)` are `< ds − 24` | toolkit note (tool name, version, branch, options); contents of the strings are not checked |
| 807 | abi 8: `.note.nv.cuinfo`: size 32, namesz 12, descsz `u32(o+4) = 8`, type 1000, name "NVIDIA Corp\0", `u16(o+24) = 2`, `u16(o+26) = 0x4b` (SM 75), and `u32(o+28)` equals the CUDA_API_VERSION of every kernel | ties the note to the per-kernel attributes |

## 10 Group 7xx — `.text` against metadata

### 10.1 Instruction fields and decoding

`op12 = bits(0, 12)`; `base = bits(0, 9)`. A *layout* (table 10.2) lists, for each op12 that occurs in the
direct-SASS corpus, its fields `(name, kind, first bit p, width n)`; the field value is `bits(p, n)`. Kinds:
guard (`G`: bits 12–14 predicate, bit 15 negate; 7 = PT), GPR, pred3 (3-bit predicate, 7 = PT), pred3+neg (index in
the low 3 bits, negation in bit 3 of the field), cbank word offset (`Coff`; byte offset = 4·Coff), cbank number
(`Cbank`), imm32, branch offset (`T`, 48-bit two's complement, byte offset = 4·value), convergence barrier register,
special register, 24-bit memory offset and other immediates.

`FREE(op12)` (table 10.2, last column) is the set of fields that may vary. The **free mask** is the union of the bit
ranges of the FREE fields. The **signature** of a word is `(op12, lo AND NOT freemask_lo, (hi mod 2^40) AND NOT
freemask_hi)`: every instruction bit in [0, 104) that is not in a FREE field is part of the signature, and the bits
[104, 128) are excluded (scheduling/control region: stall, yield, read/write barriers, wait mask, reuse, and bit 104,
which some hand-written emitters set and nvdisasm does not display). A word **decodes** when its op12 has a layout and
its signature equals one row of the whitelist (table 10.3); the row number is the form id.

How FREE was determined (rule, applied by `spec/tools/build_forms.py` to the 6,296 direct-SASS words): a field is FREE
if it takes at least 2 distinct values among the direct-SASS words with that op12; kinds `special reg` and
`cbank number` are never FREE. Consequently every whitelisted word differs from some direct-SASS word only in fields
whose bit positions were confirmed against NVIDIA listings with several values (GROUND_TRUTH.md section 2).

### 10.2 Layouts and FREE fields

<<TABLE_LAYOUTS>>

### 10.3 Form whitelist

The whitelist is exactly the set of signatures of the 6,296 instruction words in the 58 direct-SASS corpus files
(118 forms; the 12 Rattle-synthesized files have `.text` byte-identical to the 12 softmax-v2 files and add no form). Fixed bits are shown with the FREE fields zeroed. `conf. A`: at least one instance of the form is in a
disassembly listing found on geth (made by other agents with NVIDIA tools before this work); `conf. B`: instances are
confirmed only by nvdisasm 12.8.90 listings generated in this work (the tool binary was verified against NVIDIA's signed
CUDA repository, GROUND_TRUTH.md section 1). No form is unconfirmed.

<<TABLE_FORMS>>

### 10.4 Register widths

Every GPR field counts 1 register except: LDG `[381]` Rd = 1/2/4 for size code `bits(73,3)` = 4/5/6 and Ra = 2 when
`bits(72,1) = 1` (`.E`, 64-bit address); STG `[386]` Rb = 1/2/4 by size code and Ra = 2 when `.E`; STS `[388]` Rb and
LDS `[984]` Rd = 1/2/4 by size code (only size 4 is whitelisted); IMAD.WIDE.U32 `[625]` Rd = 2; IMAD.WIDE.U32 `[825]`
Rd = 2 and Rc = 2; CS2R `[805]` Rd = 2 (lower confidence, see 13); RET.REL.NODEC `[950]` Ra = 2 (conservative,
see 13). The access width of a cbank operand is 8 bytes for `[625]` (64-bit addend) and 4 bytes otherwise. The widths
per form are listed in table 10.3.

### 10.5 Instruction classes

EXIT = op12 0x94d; BAR = op12 0xb1d (barrier id = field `Bar`); branch-like = op12 0x944 (CALL.REL.NOINC), 0x945
(BSSY), 0x947 (BRA), 0x950 (RET.REL.NODEC); SHFL = op12 0x389, 0xf89; CALL = 0x944; shared-memory = base ∈ {0x184
(LDS), 0x188 (STS)}; local-memory = base ∈ {0x183 (LDL), 0x187 (STL)} (no instance on geth; lower confidence).
The target of a branch-like word at offset `off` with field value `T` is `t = off + 16 + 4·T` if `T < 2^47`, and
`t = off + 16 − 4·(2^48 − T)` otherwise (undefined, hence failing, if that is negative). An internal function of
`.text.K` is an internal FUNC symbol (318) of that section; it covers `[st_value, st_value + st_size)`.

### 10.6 Checks (per kernel, `n = size(.text.K) / 16` words)

| id | definition (fails when false) | why |
|---|---|---|
| 701 | `size(.text.K) >= 16` and `size(.text.K) mod 16 = 0` (alignment 128 is 204/307) | 128-bit instructions |
| 702 | every word: `bits(126, 2) = 0` | unused bits are zero in all 25,520 corpus words |
| 703 | no word has base ∈ {0x183, 0x187} | 507 makes every frame 0 bytes; local memory would need a frame |
| 704 | if `.nv.shared.K` does not exist: no word has base ∈ {0x184, 0x188} | shared-memory instructions need a shared allocation |
| 705 | every word decodes to a whitelisted form (10.1) | **unknown instruction form**: only forms whose field layout was established are analysed; ptxas-reference kernels stop here |
| 706 | every word: guard `G ≠ 15` (`@!PT`) | a never-executing guard does not occur in direct-SASS code |
| 707 | every word, every GPR field in layout order with value `r ≠ 255` and width `w`: `r + w <= 255` and `r mod w = 0` | register pairs/quads are aligned and must not run into RZ |
| 708 | `E + 2 <= regcount`, where `E = max(r + w)` over all GPR operands of all words (0 if none) and `regcount = floor(sh_info / 2^24)`; equivalently `max_reg_used + 3 <= regcount` | the hardware allocates `regcount` registers per thread. In all 76 fully decodable corpus kernels (58 direct-SASS, 18 ptxas), regcount = max_reg_used + 3 exactly (ptxas reserves two registers above the highest one used); kernels with less slack have never been qualified |
| 709 | the ascending list of offsets of EXIT words equals the EXIT_INSTR_OFFSETS list | the driver relies on the exit list |
| 710 | `declared = (max Bar over BAR words) + 1` if a BAR word exists, else `declared = 0`, where `declared = floor(sh_flags(.text.K) / 2^20)` for abi 7 and the NUM_BARRIERS value (0 if absent) for abi 8 | the driver allocates named barriers from this count (matches ptxas "used B barriers" in all 54 lines) |
| 711 | every word with a cbank operand (Coff, Cbank), byte offset `o = 4·Coff`, access width `aw`: `Cbank = 0`, `o mod aw = 0`, `o + aw <= size(.nv.constant0.K)`, and if `o >= 0x160` some parameter q satisfies `0x160 + o_q <= o` and `o + aw <= 0x160 + o_q + s_q` | constant reads stay inside bank 0 and inside one declared parameter |
| 712 | every STS `[388]`/LDS `[984]` word with `Ra = 255` (absolute address `Moff`) and data width w: `Moff + 4w <= size(.nv.shared.K)` | absolute shared addresses inside the allocation |
| 713 | every branch-like word: t is defined, `t mod 16 = 0` and `t < size(.text.K)`; for RET.REL.NODEC also `t = 0` | in-text, word-aligned targets; RET's relative base is the kernel start |
| 714 | (same loop, after 713) every CALL word: t equals `st_value` of an internal function of `.text.K` | calls go to declared subroutines |
| 715 | every offset in COOP_GROUP_INSTR_OFFSETS (in list order) holds a SHFL or CALL word; then every SHFL word (in order) that is not inside an internal function is listed | the driver's list of warp-synchronous instructions matches the code (ptxas lists the calls to internal shfl routines, not the SHFL inside them) |

## 11 Facts

`fact(B, L, which)` with `which = 65536·k + i` (kernel k = 0, 1, … in increasing `.text` section index, i < 65536).
`fact(B, L, 65535) = check(B, L)`. If `check(B, L) ≠ 0`, every other fact is 0. For `k >=` number of kernels, or an
index not listed, the fact is 0. Lists: the count is at the scalar index and element e (e = 0 … count−1) at
`base + e`.

| i | fact | definition |
|---|---|---|
| 0 | n_kernels | number of `.text.` sections (same for every k) |
| 1 | section_index | index of `.text.K` |
| 2 | name_len | length of K; bytes at 24576 + e |
| 3 | regcount | `floor(sh_info / 2^24)` |
| 4 | max_reg_used | `E − 1` from 708 (255 if E = 0) |
| 5 | n_instructions | `size / 16` |
| 6 | n_exit | length of EXIT_INSTR_OFFSETS; offsets at 4096 + e |
| 7 | n_bar_ids_used | number of distinct BAR ids; ascending ids at 8192 + e |
| 8 | barrier_count | `declared` of 710 |
| 9 | param_size | CBANK_PARAM_SIZE |
| 10 | shared_size | size of `.nv.shared.K` (0 if absent) |
| 11 | frame_size | FRAME_SIZE of the entry symbol |
| 12 | n_cbank_reads | number of distinct (byte offset, access width) pairs read from bank 0, ordered by offset then width; offsets at 12288 + e, widths at 16384 + e |
| 13 | n_forms | number of whitelisted forms (118); instruction count per form id at 20480 + f |
| 14 | n_params | number of KPARAM_INFO records; offset of ordinal e at 28672 + e, size at 32768 + e |
| 15 | min_stack_size | MIN_STACK_SIZE of the entry symbol |
| 16, 17, 18 | reqntid x, y, z | REQNTID (0 if absent) |
| 19 | abi | 7 or 8 |
| 20 | cuda_api_version | CUDA_API_VERSION |
| 21 | n_internal_functions | internal FUNC symbols in `.text.K` |
| 22 | text_size | `size(.text.K)` |

The oracle prints these as named JSON fields per kernel and as `fact_index` (`"which": value`, every defined index).

## 12 Coverage by the corpus

Evaluations of each check over the 78 corpus files (instrumented oracle run; a check that is never evaluated is not
exercised by the corpus).

<<TABLE_COVERAGE>>

## 13 Limitations and lower-confidence items

* **Scheduling is not checked.** Bits [104, 128) (stall counts, yield, dependency barriers, wait masks, reuse flags) are
  outside every check. The original LastKV mode-4 cubin (`da777ff982bf`, rejected on the GPU because its FADD-to-store
  stall field was 4 instead of 15) is accepted with code 0; only device execution or a scheduling model can catch that
  class of defect.
* **Rattle-synthesized scaffolds are rejected.** The 12 cubins of `agy-rattle-gpu-tcb-elimination-20261227`
  (whole ELF built by `rattle_elf64_build_sm75_cubin`, `.text` identical to softmax v2) fail 305. Besides the four
  missing sections they differ from every NVIDIA-produced file in: barrier count stored in `.text` flags (ABI-7 rule)
  inside an ABI-8 file without EIATTR_NUM_BARRIERS (4 kernels; rules 307 and 710); EIATTR_CRS_STACK_SIZE with an
  8-byte payload (0x10, 0x40) instead of one u32 0 (rule 504); `.nv.shared` flags 0x3 without SHF_INFO_LINK (rule 307,
  4 kernels); no COOP_GROUP_INSTR_OFFSETS/MASK_REGIDS although SHFL instructions are present (rule 715); CALL targets
  with no internal FUNC symbol (rule 714, 4 kernels). The oracle reports only the first failing check (305). No check was relaxed to accept them; accepting this format needs a deliberate spec extension.
* **Semantics are not checked.** Any change to a FREE field (register numbers, immediates, predicates, branch targets
  within bounds) that keeps the metadata consistent is accepted; the checker proves consistency of the ELF scaffold and
  its metadata with the instructions, not correctness of the computation.
* Unreferenced bytes of `.shstrtab`/`.strtab` (ptxas keeps names of removed sections such as `.nv.prototype`), the CFA
  instruction bytes of `.debug_frame` records and the strings inside `.note.nv.tkinfo` are not constrained.
* CS2R Rd width 2 and RET.REL.NODEC Ra width 2 are not corroborated by the data (no corpus kernel has either upper
  register as its maximum register). Both choices count more registers and can only reject more.
* Local-memory opcodes (base 0x183, 0x187) are named from the regular structure of the memory opcodes; no instance
  exists on geth.
* Attributes 0x5f and 0x66 (abi 8) are unknown to nvdisasm 12.8.90; only their observed values are accepted.
  `.nv.rel.action` and `.nv.callgraph` are accepted only as their observed constant contents.
* The provenance of the two dot_cubins (`173a24ffa7c0`, `408e3117afe9`) as Rattle output rests on the README of
  agy-rattle-gpu-fp32-softmax-20261226 only.

## 14 Regenerating

`python3 -I spec/tools/build_forms.py` (FREE + whitelist into oracle.py and spec/forms.json), then
`python3 -I spec/tools/gt_validate.py`, `spec/tools/coverage.py`, `spec/tools/gen_spec_tables.py`. Any new form needs
new NVIDIA listings and a fresh ground-truth run; this file must change together with the oracle.
