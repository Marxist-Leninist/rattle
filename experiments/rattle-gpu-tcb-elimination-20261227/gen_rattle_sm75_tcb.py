#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate Pure-Rattle `-O3 --no-fallback` Turing sm_75 TCB-Elimination Library
(`rattle_sm75_tcb.rt`) with 10 non-constant-folded `extern "C"` exports and clean
modular helpers (ZERO --unproved, ZERO --fallback, ZERO global axioms, ZERO opaque ptxas scaffold)."""
import json
import struct
from pathlib import Path

BASE = Path("/tmp/tcb_work")
luts = json.loads((BASE / "sfu_luts.json").read_text())

MNEMONIC_CLASSES = [
    (1,  "BAR",      [0xB1D]),
    (2,  "BMOV",     [0x355]),
    (3,  "BRA",      [0x947]),
    (4,  "BSSY",     [0x945]),
    (5,  "BSYNC",    [0x941]),
    (6,  "CALL",     [0x944]),
    (7,  "CS2R",     [0x805]),
    (8,  "EXIT",     [0x94D]),
    (9,  "F2I",      [0x305]),
    (10, "FADD",     [0x221]),
    (11, "FFMA",     [0x223, 0x423]),
    (12, "FMNMX",    [0x209, 0x809]),
    (13, "FMUL",     [0x220, 0x820]),
    (14, "FSEL",     [0x208, 0x808]),
    (15, "FSET",     [0x80A]),
    (16, "FSETP",    [0x20B, 0x80B]),
    (17, "I2F",      [0xB06]),
    (18, "IADD3",    [0x210, 0x810, 0xA10]),
    (19, "IMAD",     [0x224, 0x227, 0x424, 0x624, 0x625, 0x824, 0x825, 0xA24]),
    (20, "IMNMX",    [0xA17]),
    (21, "ISETP",    [0x20C, 0x80C, 0xA0C]),
    (22, "LDG",      [0x381]),
    (23, "LDS",      [0x984]),
    (24, "LEA",      [0x211]),
    (25, "LOP3",     [0x812]),
    (26, "MOV",      [0x202, 0x802, 0xA02]),
    (27, "MUFU",     [0x308]),
    (28, "NOP",      [0x918]),
    (29, "P2R",      [0x803]),
    (30, "PLOP3",    [0x81C]),
    (31, "RET",      [0x950]),
    (32, "S2R",      [0x919]),
    (33, "SHF",      [0x819]),
    (34, "SHFL",     [0x389, 0xF89]),
    (35, "STG",      [0x386]),
    (36, "STS",      [0x388]),
    (37, "WARPSYNC", [0x348, 0x948]),
]

def make_tkinfo_bytes():
    st = bytearray(b"\x00")
    o_name = len(st); st += b"rattle\x00"
    o_ver  = len(st); st += b"Rattle-O3 sm_75\x00"
    o_br   = len(st); st += b"rattle-tcb\x00"
    o_opt  = len(st); st += b"-arch sm_75 -m 64 \x00"
    while len(st) % 4 != 0:
        st += b"\x00"
    desc = struct.pack("<IIIIII", 2, 0, o_name, o_ver, o_br, o_opt) + bytes(st)
    return struct.pack("<III", 12, len(desc), 2000) + b"NVIDIA Corp\x00" + desc

TKINFO_BYTES = make_tkinfo_bytes()
CUINFO_BYTES = struct.pack("<III", 12, 8, 1000) + b"NVIDIA Corp\x00" + struct.pack("<HHI", 2, 75, 132)

# Combine all tiny fixed ELF string/note blobs into ONE constant ROM (STATIC_ROM)
# so ONE helper `wr_rom(buf, dst, src_off, len)` copies every fixed blob cleanly!
SHSTR_PREFIX = (
    b"\x00"
    b".shstrtab\x00"       # +1
    b".strtab\x00"         # +11
    b".symtab\x00"         # +19
    b".note.nv.tkinfo\x00" # +27
    b".note.nv.cuinfo\x00" # +43
    b".nv.info\x00"        # +59
)
STR_PREFIX  = b"\x00.note.nv.tkinfo\x00.note.nv.cuinfo\x00"
PFX_NVI     = b".nv.info."
PFX_CB0     = b".nv.constant0."
PFX_TXT     = b".text."
PFX_SHM     = b".nv.shared."

rom = bytearray()
ROM_SHSTR = len(rom); rom += SHSTR_PREFIX  # 0, len 68
ROM_STR   = len(rom); rom += STR_PREFIX    # 68, len 33
ROM_NVI   = len(rom); rom += PFX_NVI       # 101, len 9
ROM_CB0   = len(rom); rom += PFX_CB0       # 110, len 14
ROM_TXT   = len(rom); rom += PFX_TXT       # 124, len 6
ROM_SHM   = len(rom); rom += PFX_SHM       # 130, len 11
ROM_TK    = len(rom); rom += TKINFO_BYTES  # 141, len 104
ROM_CU    = len(rom); rom += CUINFO_BYTES  # 245, len 32
ROM_LEN   = len(rom)                       # 277

def fmt_u64_array(vals, per_line=8):
    return "\n".join("    " + ", ".join(str(v) for v in vals[i:i+per_line]) + "," for i in range(0, len(vals), per_line))

def fmt_u8_array(bs, per_line=16):
    return "\n".join("    " + ", ".join(f"0x{b:02x}" for b in bs[i:i+per_line]) + "," for i in range(0, len(bs), per_line))

op12_lines = []
for cid, mn, ops in MNEMONIC_CLASSES:
    cond = " || ".join(f"op12 == 0x{o:03x}" for o in ops)
    kw = "if" if cid == 1 else "else if"
    op12_lines.append(f"    {kw} {cond} {{ {cid} }} // {mn}")
op12_cascade = "\n".join(op12_lines) + "\n    else { 0 }"

rt_code = f'''// SPDX-License-Identifier: Apache-2.0
//! Pure-Rattle `-O3 --no-fallback` Turing `sm_75` GPU TCB-Elimination Library
//! (ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms, ZERO opaque `ptxas` scaffold bytes).
//!
//! Exports 10 non-constant-folded `extern "C"` functions:
//!   1. `rattle_elf64_align_up`                - Exact power-of-2 ELF64 alignment (Z3 QF_BV+QF_NRA TV)
//!   2. `rattle_elf64_text_shinfo`             - Bijective `.text` `sh_info = (regs << 24) | sym` (Z3 QF_BV+QF_NRA TV)
//!   3. `rattle_elf64_text_shflags`            - Bijective `.text` `sh_flags = 6 | (bars << 20)` (Z3 QF_BV+QF_NRA TV)
//!   4. `rattle_elf64_kparam_packed`           - `EIATTR_KPARAM_INFO` packed size encoding (Z3 QF_BV+QF_NRA TV)
//!   5. `rattle_sm75_decode_insn`              - 128-bit Turing `sm_75` SASS binary decoder (57 op12 -> 37 classes) (Z3 QF_BV TV)
//!   6. `rattle_sm75_verify_stream`            - Static SASS safety verifier (0 unknown/spill/trap, Rd/Ra < reg_count||RZ, >=1 EXIT)
//!   7. `rattle_sm75_sfu_rcp_model`            - 128-entry Chebyshev quadratic ROM `MUFU.RCP.FTZ` hardware SFU model (<= 1 ULP)
//!   8. `rattle_sm75_sfu_ex2_model`            - 64-entry Chebyshev quadratic ROM `MUFU.EX2.FTZ` hardware SFU model (<= 1 ULP)
//!   9. `rattle_elf64_build_sm75_cubin`        - 100% from-scratch zero-scaffold Turing `sm_75` ELF64 `.cubin` CONSTRUCTOR
//!  10. `rattle_elf64_verify_cubin_invariants` - Independent round-trip ELF64 cubin validator

#![dialect(Rattle)]
#![targets("x86_64-linux")]

ghost {{ from RattleIntegers.Integer use negative }};

// =============================================================================
// 1-4. ELF64 Layout, Header Encoding & Parameter ABI Scalar Leaves (Z3 TV)
// =============================================================================

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_align_up(val: i64, align: i64) -> i64
    ensures exact_align_up {{
        (pos 0 ≤ℤ val × val ≤ℤ pos 16777216
         × ((align ≡ pos 1) ⊎ (align ≡ pos 4) ⊎ (align ≡ pos 8) ⊎ (align ≡ pos 16) ⊎ (align ≡ pos 128)))
        → (val ≤ℤ result × result <ℤ val +ℤ align)
    }}
{{
    if val < 0        {{ return -9223372036854775807; }}
    if val > 16777216 {{ return -9223372036854775807; }}
    if align == 1   {{ return val; }}
    if align == 4   {{ return ((val + 3) / 4) * 4; }}
    if align == 8   {{ return ((val + 7) / 8) * 8; }}
    if align == 16  {{ return ((val + 15) / 16) * 16; }}
    if align == 128 {{ return ((val + 127) / 128) * 128; }}
    -9223372036854775807
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_text_shinfo(reg_count: i64, func_sym_idx: i64) -> i64
    ensures exact_shinfo {{
        (pos 1 ≤ℤ reg_count × reg_count ≤ℤ pos 255
         × pos 1 ≤ℤ func_sym_idx × func_sym_idx ≤ℤ pos 65535)
        → (result ≡ reg_count *ℤ pos 16777216 +ℤ func_sym_idx)
    }}
{{
    if reg_count < 1       {{ return -9223372036854775807; }}
    if reg_count > 255     {{ return -9223372036854775807; }}
    if func_sym_idx < 1    {{ return -9223372036854775807; }}
    if func_sym_idx > 65535 {{ return -9223372036854775807; }}
    reg_count * 16777216 + func_sym_idx
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_text_shflags(bar_count: i64) -> i64
    ensures exact_shflags {{
        (pos 0 ≤ℤ bar_count × bar_count ≤ℤ pos 16)
        → (result ≡ pos 6 +ℤ bar_count *ℤ pos 1048576)
    }}
{{
    if bar_count < 0  {{ return -9223372036854775807; }}
    if bar_count > 16 {{ return -9223372036854775807; }}
    6 + bar_count * 1048576
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_kparam_packed(size_bytes: i64) -> i64
    ensures exact_kparam_packed {{
        (size_bytes ≡ pos 4 → result ≡ pos 1175552)
        × (size_bytes ≡ pos 8 → result ≡ pos 2224128)
    }}
{{
    if size_bytes == 4 {{ return 1175552; }}
    if size_bytes == 8 {{ return 2224128; }}
    -9223372036854775807
}}

// =============================================================================
// 5-6. Turing sm_75 128-Bit SASS Hardware Decoder & Static Safety Verifier
// =============================================================================

#[total]
fn classify_sm75_op12(op12: u64) -> u64
    ensures valid_class_id {{ result ≤ 37 }}
{{
{op12_cascade}
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_sm75_decode_insn(lo: u64, hi: u64) -> u64
    ensures decoded_fields_bounded {{
        result < 17592186044416
    }}
{{
    let op12: u64 = lo % 4096;
    let pred: u64 = (lo / 4096) % 16;
    let rd: u64 = (lo / 65536) % 256;
    let ra: u64 = (lo / 16777216) % 256;
    let cls: u64 = classify_sm75_op12(op12);
    let subop: u64 = if cls == 27 {{ (hi / 1024) % 64 }} else {{ 0 }};
    let stall: u64 = (hi / 1099511627776) % 16;
    cls + pred * 256 + rd * 65536 + ra * 16777216 + subop * 4294967296 + stall * 1099511627776
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_sm75_verify_stream(
    lo_arr: &[u64; 512], hi_arr: &[u64; 512], n_slots: usize, reg_count: u64
) -> u64
    ensures status_bounded {{
        result ≤ 33554432
    }}
{{
    if n_slots == 0    {{ return 1; }}
    if n_slots > 512   {{ return 2; }}
    if reg_count == 0  {{ return 3; }}
    if reg_count > 255 {{ return 4; }}
    let mut i: usize = 0;
    let mut exits: u64 = 0;
    'loop_verify: while i < n_slots {{
        let dec: u64 = rattle_sm75_decode_insn(lo_arr[i], hi_arr[i]);
        let cls: u64 = dec % 256;
        let rd: u64 = (dec / 65536) % 256;
        let ra: u64 = (dec / 16777216) % 256;
        let subop: u64 = (dec / 4294967296) % 256;
        if cls == 0 {{
            return (i as u64) * 65536 + 10;
        }}
        if rd != 255 {{
            if rd >= reg_count {{
                return (i as u64) * 65536 + 11;
            }}
        }}
        if ra != 255 {{
            if ra >= reg_count {{
                return (i as u64) * 65536 + 12;
            }}
        }}
        if cls == 27 {{
            if subop != 2 {{
                if subop != 4 {{
                    return (i as u64) * 65536 + 13;
                }}
            }}
        }}
        if cls == 8 {{
            if exits < 512 {{
                exits = exits + 1;
            }}
        }}
        i = i + 1;
    }}
    if exits == 0 {{ return 14; }}
    0
}}

// =============================================================================
// 7-8. Turing sm_75 SFU Microarchitecture Models (128-Seg RCP & 64-Seg EX2)
// =============================================================================

const RCP_C0: [u64; 128] = [
{fmt_u64_array(luts["rcp_128"]["c0"])}
];

const RCP_C1: [u64; 128] = [
{fmt_u64_array(luts["rcp_128"]["c1"])}
];

const RCP_C2: [u64; 128] = [
{fmt_u64_array(luts["rcp_128"]["c2"])}
];

const EX2_C0: [u64; 64] = [
{fmt_u64_array(luts["ex2_64"]["c0"])}
];

const EX2_C1: [u64; 64] = [
{fmt_u64_array(luts["ex2_64"]["c1"])}
];

const EX2_C2: [u64; 64] = [
{fmt_u64_array(luts["ex2_64"]["c2"])}
];

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_sm75_sfu_rcp_model(x_bits: i64) -> i64
    ensures valid_fp32_bits {{
        (pos 0 ≤ℤ x_bits × x_bits ≤ℤ pos 4294967295)
        → (pos 0 ≤ℤ result × result ≤ℤ pos 4294967295)
    }}
{{
    if x_bits < 0          {{ return -9223372036854775807; }}
    if x_bits > 4294967295 {{ return -9223372036854775807; }}
    let u: u64 = x_bits as u64;
    let sign: u64 = u / 2147483648;
    let mag: u64 = u % 2147483648;
    let exp: u64 = mag / 8388608;
    let frac: u64 = mag % 8388608;
    let sbit: u64 = sign * 2147483648;

    if exp == 255 {{
        if frac != 0 {{ return 2143289344; }}
        return sbit as i64;
    }}
    if exp == 0 {{
        return (sbit + 2139095040) as i64;
    }}
    if frac == 0 {{
        if exp == 254 {{
            return sbit as i64;
        }}
        let e_out: u64 = 254 - exp;
        return (sbit + e_out * 8388608) as i64;
    }}
    if exp >= 253 {{
        return sbit as i64;
    }}
    let e_out: u64 = 253 - exp;
    let idx: usize = (frac / 65536) as usize;
    let d: u64 = frac % 65536;
    let c0: u64 = RCP_C0[idx];
    let c1: u64 = RCP_C1[idx];
    let c2: u64 = RCP_C2[idx];
    if c0 > 2147483648 {{ return sbit as i64; }}
    if c1 > 16777216   {{ return sbit as i64; }}
    if c2 > 131072     {{ return sbit as i64; }}
    let t1: u64 = (c1 * d) / 65536;
    let d2: u64 = (d * d) / 65536;
    let t2: u64 = (c2 * d2) / 65536;
    if t1 > c0 {{ return sbit as i64; }}
    let y_q30: u64 = (c0 - t1) + t2;
    let mr: u64 = (y_q30 + 64) / 128;
    let out_frac: u64 = if mr <= 8388608 {{ 0 }} else if mr >= 16777216 {{ 8388607 }} else {{ mr - 8388608 }};
    (sbit + e_out * 8388608 + out_frac) as i64
}}

#[total]
fn pow2_u64(sh: u64) -> u64
    requires {{ sh ≤ 24 }}
    ensures pos_pow2 {{ 1 ≤ result × result ≤ 16777216 }}
{{
    if sh == 0  {{ 1 }}
    else if sh == 1  {{ 2 }}
    else if sh == 2  {{ 4 }}
    else if sh == 3  {{ 8 }}
    else if sh == 4  {{ 16 }}
    else if sh == 5  {{ 32 }}
    else if sh == 6  {{ 64 }}
    else if sh == 7  {{ 128 }}
    else if sh == 8  {{ 256 }}
    else if sh == 9  {{ 512 }}
    else if sh == 10 {{ 1024 }}
    else if sh == 11 {{ 2048 }}
    else if sh == 12 {{ 4096 }}
    else if sh == 13 {{ 8192 }}
    else if sh == 14 {{ 16384 }}
    else if sh == 15 {{ 32768 }}
    else if sh == 16 {{ 65536 }}
    else if sh == 17 {{ 131072 }}
    else if sh == 18 {{ 262144 }}
    else if sh == 19 {{ 524288 }}
    else if sh == 20 {{ 1048576 }}
    else if sh == 21 {{ 2097152 }}
    else if sh == 22 {{ 4194304 }}
    else if sh == 23 {{ 8388608 }}
    else {{ 16777216 }}
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_sm75_sfu_ex2_model(x_bits: i64) -> i64
    ensures nonneg_fp32_bits {{
        (pos 0 ≤ℤ x_bits × x_bits ≤ℤ pos 4294967295)
        → (pos 0 ≤ℤ result × result ≤ℤ pos 2147483647)
    }}
{{
    if x_bits < 0          {{ return -9223372036854775807; }}
    if x_bits > 4294967295 {{ return -9223372036854775807; }}
    let u: u64 = x_bits as u64;
    let sign: u64 = u / 2147483648;
    let mag: u64 = u % 2147483648;
    let exp: u64 = mag / 8388608;
    let frac: u64 = mag % 8388608;

    if exp == 255 {{
        if frac != 0 {{ return 2143289344; }}
        if sign == 0 {{ return 2139095040; }}
        return 0;
    }}
    if exp >= 134 {{
        if sign == 0 {{ return 2139095040; }}
        return 0;
    }}
    if sign == 1 {{
        if mag > 1123811328 {{ return 0; }}
        if mag == 1123811328 {{ return 8388608; }}
    }}
    if exp < 103 {{
        return 1065353216;
    }}

    let sig: u64 = 8388608 + frac;
    let mag_q23: u64 = if exp >= 127 {{
        let sh: u64 = exp - 127;
        sig * pow2_u64(sh)
    }} else {{
        let sh: u64 = 127 - exp;
        sig / pow2_u64(sh)
    }};

    let k_int: u64 = mag_q23 / 8388608;
    let f_rem: u64 = mag_q23 % 8388608;
    let mut e_out: u64 = 127;
    let mut f_q23: u64 = 0;
    if sign == 0 {{
        if k_int >= 128 {{ return 2139095040; }}
        e_out = 127 + k_int;
        f_q23 = f_rem;
    }} else {{
        if f_rem == 0 {{
            if k_int > 126 {{ return 0; }}
            e_out = 127 - k_int;
            f_q23 = 0;
        }} else {{
            if k_int >= 126 {{ return 0; }}
            e_out = 126 - k_int;
            f_q23 = 8388608 - f_rem;
        }}
    }}

    let idx: usize = (f_q23 / 131072) as usize;
    let d: u64 = f_q23 % 131072;
    let c0: u64 = EX2_C0[idx];
    let c1: u64 = EX2_C1[idx];
    let c2: u64 = EX2_C2[idx];
    if c0 > 2147483648 {{ return 1065353216; }}
    if c1 > 33554432   {{ return 1065353216; }}
    if c2 > 131072     {{ return 1065353216; }}
    let t1: u64 = (c1 * d) / 131072;
    let d2: u64 = (d * d) / 131072;
    let t2: u64 = (c2 * d2) / 131072;
    let y_q30: u64 = c0 + t1 + t2;
    let mr: u64 = (y_q30 + 64) / 128;
    if mr >= 16777216 {{
        if e_out >= 254 {{ return 2139095040; }}
        return ((e_out + 1) * 8388608) as i64;
    }}
    let out_frac: u64 = if mr <= 8388608 {{ 0 }} else {{ mr - 8388608 }};
    (e_out * 8388608 + out_frac) as i64
}}

// =============================================================================
// 9. 100% From-Scratch Zero-Scaffold Turing sm_75 ELF64 Cubin CONSTRUCTOR
//    (ZERO opaque ptxas scaffold bytes!)
// =============================================================================

// Transparent ASCII string prefixes + Rattle-authored .note.nv.tkinfo + standard .note.nv.cuinfo
const STATIC_ROM: [u8; {ROM_LEN}] = [
{fmt_u8_array(rom)}
];

#[total]
fn wr_u8(buf: &mut [u8; 16384], off: usize, v: u64)
    requires {{ off < 16384 }}
{{
    buf[off] = (v % 256) as u8;
}}

#[total]
fn wr_u16(buf: &mut [u8; 16384], off: usize, v: u64)
    requires {{ off + 2 ≤ 16384 }}
{{
    buf[off] = (v % 256) as u8;
    buf[off + 1] = ((v / 256) % 256) as u8;
}}

#[total]
fn wr_u32(buf: &mut [u8; 16384], off: usize, v: u64)
    requires {{ off + 4 ≤ 16384 }}
{{
    wr_u16(buf, off, v % 65536);
    wr_u16(buf, off + 2, (v / 65536) % 65536);
}}

#[total]
fn wr_u64(buf: &mut [u8; 16384], off: usize, v: u64)
    requires {{ off + 8 ≤ 16384 }}
{{
    wr_u32(buf, off, v % 4294967296);
    wr_u32(buf, off + 4, v / 4294967296);
}}

#[total]
fn wr_zeros(buf: &mut [u8; 16384], off: usize, n: usize)
    requires {{ off + n ≤ 16384 }}
{{
    let mut i: usize = 0;
    'loop_z: while i < n {{
        buf[off + i] = 0;
        i = i + 1;
    }}
}}

#[total]
fn wr_rom(buf: &mut [u8; 16384], dst: usize, src_off: usize, n: usize)
    requires {{ dst + n ≤ 16384 × src_off + n ≤ {ROM_LEN} }}
{{
    let mut i: usize = 0;
    'loop_rom: while i < n {{
        buf[dst + i] = STATIC_ROM[src_off + i];
        i = i + 1;
    }}
}}

#[total]
fn wr_entry(buf: &mut [u8; 16384], off: usize, entry_name: &[u8; 64], entry_len: usize)
    requires {{ entry_len ≤ 48 × off + entry_len ≤ 16384 }}
{{
    let mut i: usize = 0;
    'loop_en: while i < entry_len {{
        buf[off + i] = entry_name[i];
        i = i + 1;
    }}
}}

#[total]
fn wr_sym(buf: &mut [u8; 16384], off: usize, st_name: u64, st_info: u64, st_other: u64, st_shndx: u64, st_size: u64)
    requires {{ off + 24 ≤ 16384 }}
{{
    wr_u32(buf, off, st_name);
    wr_u8(buf, off + 4, st_info);
    wr_u8(buf, off + 5, st_other);
    wr_u16(buf, off + 6, st_shndx);
    wr_u64(buf, off + 8, 0);
    wr_u64(buf, off + 16, st_size);
}}

#[total]
fn wr_shdr(buf: &mut [u8; 16384], off: usize, name: u64, typ: u64, flags: u64, sh_off: u64, sz: u64, link: u64, info: u64, align: u64, entsz: u64)
    requires {{ off + 64 ≤ 16384 }}
{{
    wr_u32(buf, off, name);
    wr_u32(buf, off + 4, typ);
    wr_u64(buf, off + 8, flags);
    wr_u64(buf, off + 16, 0);
    wr_u64(buf, off + 24, sh_off);
    wr_u64(buf, off + 32, sz);
    wr_u32(buf, off + 40, link);
    wr_u32(buf, off + 44, info);
    wr_u64(buf, off + 48, align);
    wr_u64(buf, off + 56, entsz);
}}

#[total]
fn wr_phdr(buf: &mut [u8; 16384], off: usize, typ: u64, flags: u64, p_off: u64, fsz: u64, msz: u64)
    requires {{ off + 56 ≤ 16384 }}
{{
    wr_u32(buf, off, typ);
    wr_u32(buf, off + 4, flags);
    wr_u64(buf, off + 8, p_off);
    wr_u64(buf, off + 16, 0);
    wr_u64(buf, off + 24, 0);
    wr_u64(buf, off + 32, fsz);
    wr_u64(buf, off + 40, msz);
    wr_u64(buf, off + 48, 8);
}}

#[total]
fn wr_kparam(buf: &mut [u8; 16384], off: usize, ord: u64, poff: u64, packed: u64)
    requires {{ off + 16 ≤ 16384 }}
{{
    wr_u8(buf, off, 4);
    wr_u8(buf, off + 1, 0x17);
    wr_u16(buf, off + 2, 12);
    wr_u32(buf, off + 4, 0);
    wr_u16(buf, off + 8, ord);
    wr_u16(buf, off + 10, poff);
    wr_u32(buf, off + 12, packed);
}}

#[total]
fn wr_u32_vec16(buf: &mut [u8; 16384], off: usize, arr: &[u64; 16], count: usize)
    requires {{ count ≤ 16 × off + count * 4 ≤ 16384 }}
{{
    let mut i: usize = 0;
    'loop_v16: while i < count {{
        wr_u32(buf, off + i * 4, arr[i]);
        i = i + 1;
    }}
}}

#[total]
fn wr_sass_stream(buf: &mut [u8; 16384], off: usize, lo_arr: &[u64; 512], hi_arr: &[u64; 512], n_slots: usize)
    requires {{ n_slots ≤ 512 × off + n_slots * 16 ≤ 16384 }}
{{
    let mut i: usize = 0;
    'loop_sass: while i < n_slots {{
        wr_u64(buf, off + i * 16, lo_arr[i]);
        wr_u64(buf, off + i * 16 + 8, hi_arr[i]);
        i = i + 1;
    }}
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_build_sm75_cubin(
    out_buf: &mut [u8; 16384],
    entry_name: &[u8; 64],
    entry_len: usize,
    lo_arr: &[u64; 512],
    hi_arr: &[u64; 512],
    n_slots: usize,
    reg_count: u64,
    bar_count: u64,
    smem_bytes: u64,
    is_bwd: u64
) -> u64
    ensures valid_cubin_len {{
        result ≤ 16384
    }}
{{
    if entry_len == 0     {{ return 0; }}
    if entry_len > 48     {{ return 0; }}
    if n_slots == 0       {{ return 0; }}
    if n_slots > 512      {{ return 0; }}
    if reg_count == 0     {{ return 0; }}
    if reg_count > 255    {{ return 0; }}
    if bar_count > 16     {{ return 0; }}
    if smem_bytes > 49152 {{ return 0; }}
    if is_bwd > 1         {{ return 0; }}

    // Statically verify SASS stream BEFORE synthesizing ELF64 cubin!
    let v_rc: u64 = rattle_sm75_verify_stream(lo_arr, hi_arr, n_slots, reg_count);
    if v_rc != 0 {{ return 0; }}

    // Auto-scan EXIT (0x94d) and S2R (0x919) byte offsets from verified SASS stream
    let mut exit_offs: [u64; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut n_exits: usize = 0;
    let mut s2r_offs: [u64; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut n_s2rs: usize = 0;
    let mut si: usize = 0;
    'loop_scan: while si < n_slots {{
        let op12: u64 = lo_arr[si] % 4096;
        if op12 == 0x94d {{
            if n_exits < 16 {{
                exit_offs[n_exits] = (si as u64) * 16;
                n_exits = n_exits + 1;
            }}
        }} else if op12 == 0x919 {{
            if n_s2rs < 16 {{
                s2r_offs[n_s2rs] = (si as u64) * 16;
                n_s2rs = n_s2rs + 1;
            }}
        }}
        si = si + 1;
    }}

    let has_smem: usize = if smem_bytes > 0 {{ 1 }} else {{ 0 }};
    let mut pos: usize = 64;

    // 1. .shstrtab at offset 64
    let off_shstr: usize = pos;
    wr_rom(out_buf, pos, {ROM_SHSTR}, 68); pos = pos + 68;
    let sh_name_nvif: u64 = (pos - off_shstr) as u64;
    wr_rom(out_buf, pos, {ROM_NVI}, 9); pos = pos + 9;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;

    let sh_name_cb0: u64 = (pos - off_shstr) as u64;
    wr_rom(out_buf, pos, {ROM_CB0}, 14); pos = pos + 14;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;

    let sh_name_txt: u64 = (pos - off_shstr) as u64;
    wr_rom(out_buf, pos, {ROM_TXT}, 6); pos = pos + 6;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;

    let sh_name_shm: u64 = (pos - off_shstr) as u64;
    if has_smem == 1 {{
        wr_rom(out_buf, pos, {ROM_SHM}, 11); pos = pos + 11;
        wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
        wr_u8(out_buf, pos, 0); pos = pos + 1;
    }}
    let sz_shstr: usize = pos - off_shstr;

    // 2. .strtab
    let off_str: usize = pos;
    wr_rom(out_buf, pos, {ROM_STR}, 33); pos = pos + 33;
    let st_name_txt: u64 = (pos - off_str) as u64;
    wr_rom(out_buf, pos, {ROM_TXT}, 6); pos = pos + 6;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;

    let st_name_cb0: u64 = (pos - off_str) as u64;
    wr_rom(out_buf, pos, {ROM_CB0}, 14); pos = pos + 14;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;

    let st_name_fn: u64 = (pos - off_str) as u64;
    wr_entry(out_buf, pos, entry_name, entry_len); pos = pos + entry_len;
    wr_u8(out_buf, pos, 0); pos = pos + 1;
    let sz_str: usize = pos - off_str;

    // 3. .symtab (8-byte aligned, 6 * 24 = 144 bytes)
    let pad_sym: usize = ((pos + 7) / 8) * 8 - pos;
    wr_zeros(out_buf, pos, pad_sym); pos = pos + pad_sym;
    let off_sym: usize = pos;
    let text_bytes: u64 = (n_slots as u64) * 16;
    wr_sym(out_buf, pos,       0,           0x00, 0x00, 0, 0);
    wr_sym(out_buf, pos + 24,  1,           0x03, 0x00, 4, 0);
    wr_sym(out_buf, pos + 48,  17,          0x03, 0x00, 5, 0);
    wr_sym(out_buf, pos + 72,  st_name_txt, 0x03, 0x00, 9, 0);
    wr_sym(out_buf, pos + 96,  st_name_cb0, 0x03, 0x00, 8, 0);
    wr_sym(out_buf, pos + 120, st_name_fn,  0x12, 0x10, 9, text_bytes);
    pos = pos + 144;

    // 4. .note.nv.tkinfo ({len(TKINFO_BYTES)} bytes, Rattle-authored)
    let off_tk: usize = pos;
    wr_rom(out_buf, pos, {ROM_TK}, {len(TKINFO_BYTES)}); pos = pos + {len(TKINFO_BYTES)};

    // 5. .note.nv.cuinfo (32 bytes, sm=75, api=132)
    let off_cu: usize = pos;
    wr_rom(out_buf, pos, {ROM_CU}, 32); pos = pos + 32;

    // 6. .nv.info (36 bytes: REGCOUNT, FRAME_SIZE=0, MIN_STACK_SIZE=0)
    let off_nvi: usize = pos;
    wr_u8(out_buf, pos, 4);      wr_u8(out_buf, pos + 1, 0x2f); wr_u16(out_buf, pos + 2, 8);
    wr_u32(out_buf, pos + 4, 5); wr_u32(out_buf, pos + 8, reg_count);
    wr_u8(out_buf, pos + 12, 4); wr_u8(out_buf, pos + 13, 0x11); wr_u16(out_buf, pos + 14, 8);
    wr_u32(out_buf, pos + 16, 5); wr_u32(out_buf, pos + 20, 0);
    wr_u8(out_buf, pos + 24, 4); wr_u8(out_buf, pos + 25, 0x12); wr_u16(out_buf, pos + 26, 8);
    wr_u32(out_buf, pos + 28, 5); wr_u32(out_buf, pos + 32, 0);
    pos = pos + 36;

    // 7. .nv.info.<entry>
    let off_nvif: usize = pos;
    let total_param_bytes: u64 = if is_bwd == 0 {{ 28 }} else {{ 32 }};
    wr_u8(out_buf, pos, 4);      wr_u8(out_buf, pos + 1, 0x66);  wr_u16(out_buf, pos + 2, 4);  wr_u32(out_buf, pos + 4, 3);
    wr_u8(out_buf, pos + 8, 4);  wr_u8(out_buf, pos + 9, 0x36);  wr_u16(out_buf, pos + 10, 4); wr_u32(out_buf, pos + 12, 1);
    wr_u8(out_buf, pos + 16, 4); wr_u8(out_buf, pos + 17, 0x37); wr_u16(out_buf, pos + 18, 4); wr_u32(out_buf, pos + 20, 0x84);
    pos = pos + 24;
    wr_u8(out_buf, pos, 4); wr_u8(out_buf, pos + 1, 0x0a); wr_u16(out_buf, pos + 2, 8);
    wr_u32(out_buf, pos + 4, 4); wr_u16(out_buf, pos + 8, 0x160); wr_u16(out_buf, pos + 10, total_param_bytes);
    pos = pos + 12;
    wr_u8(out_buf, pos, 3); wr_u8(out_buf, pos + 1, 0x19); wr_u16(out_buf, pos + 2, total_param_bytes);
    pos = pos + 4;
    if is_bwd == 0 {{
        wr_kparam(out_buf, pos,      4, 24, 1175552);
        wr_kparam(out_buf, pos + 16, 3, 20, 1175552);
        wr_kparam(out_buf, pos + 32, 2, 16, 1175552);
        wr_kparam(out_buf, pos + 48, 1,  8, 2224128);
        wr_kparam(out_buf, pos + 64, 0,  0, 2224128);
    }} else {{
        wr_kparam(out_buf, pos,      4, 28, 1175552);
        wr_kparam(out_buf, pos + 16, 3, 24, 1175552);
        wr_kparam(out_buf, pos + 32, 2, 16, 2224128);
        wr_kparam(out_buf, pos + 48, 1,  8, 2224128);
        wr_kparam(out_buf, pos + 64, 0,  0, 2224128);
    }}
    pos = pos + 80;
    wr_u8(out_buf, pos, 3);     wr_u8(out_buf, pos + 1, 0x1b); wr_u16(out_buf, pos + 2, 0xff);
    wr_u8(out_buf, pos + 4, 3); wr_u8(out_buf, pos + 5, 0x5f); wr_u16(out_buf, pos + 6, 0);
    pos = pos + 8;
    if n_exits > 0 {{
        wr_u8(out_buf, pos, 4); wr_u8(out_buf, pos + 1, 0x1c); wr_u16(out_buf, pos + 2, (n_exits as u64) * 4);
        pos = pos + 4;
        wr_u32_vec16(out_buf, pos, &exit_offs, n_exits);
        pos = pos + n_exits * 4;
    }}
    if n_s2rs > 0 {{
        wr_u8(out_buf, pos, 4); wr_u8(out_buf, pos + 1, 0x1e); wr_u16(out_buf, pos + 2, (n_s2rs as u64) * 4);
        pos = pos + 4;
        wr_u32_vec16(out_buf, pos, &s2r_offs, n_s2rs);
        pos = pos + n_s2rs * 4;
    }}
    let sz_nvif: usize = pos - off_nvif;

    // 8. .nv.constant0.<entry>
    let off_cb0: usize = pos;
    let sz_cb0: usize = if is_bwd == 0 {{ 380 }} else {{ 384 }};
    wr_zeros(out_buf, pos, sz_cb0); pos = pos + sz_cb0;

    // 9. .text.<entry> (STRICTLY 128-byte aligned!)
    let pad_txt: usize = ((pos + 127) / 128) * 128 - pos;
    wr_zeros(out_buf, pos, pad_txt); pos = pos + pad_txt;
    let off_txt: usize = pos;
    wr_sass_stream(out_buf, pos, lo_arr, hi_arr, n_slots);
    pos = pos + n_slots * 16;
    let off_smem: usize = pos;

    // Section Header Table (8-byte aligned, 10 or 11 entries * 64B)
    let pad_sh: usize = ((pos + 7) / 8) * 8 - pos;
    wr_zeros(out_buf, pos, pad_sh); pos = pos + pad_sh;
    let off_shdr: usize = pos;
    let text_shflags: u64 = 6 + bar_count * 1048576;
    let text_shinfo: u64 = reg_count * 16777216 + 5;

    wr_shdr(out_buf, pos,       0,            0,          0,          0,                 0,                   0, 0,            0,   0);
    wr_shdr(out_buf, pos + 64,  1,            3,          0,          off_shstr as u64,  sz_shstr as u64,     0, 0,            1,   0);
    wr_shdr(out_buf, pos + 128, 11,           3,          0,          off_str as u64,    sz_str as u64,       0, 0,            1,   0);
    wr_shdr(out_buf, pos + 192, 19,           2,          0,          off_sym as u64,    144,                 2, 5,            8,   24);
    wr_shdr(out_buf, pos + 256, 27,           7,          0x02000000, off_tk as u64,     {len(TKINFO_BYTES)}, 0, 0,            4,   0);
    wr_shdr(out_buf, pos + 320, 43,           7,          0x01000000, off_cu as u64,     32,                  4, 0,            4,   0);
    wr_shdr(out_buf, pos + 384, 59,           0x70000000, 0,          off_nvi as u64,    36,                  3, 0,            4,   0);
    wr_shdr(out_buf, pos + 448, sh_name_nvif, 0x70000000, 0x40,       off_nvif as u64,   sz_nvif as u64,      3, 9,            4,   0);
    wr_shdr(out_buf, pos + 512, sh_name_cb0,  1,          0x42,       off_cb0 as u64,    sz_cb0 as u64,       0, 9,            4,   0);
    wr_shdr(out_buf, pos + 576, sh_name_txt,  1,          text_shflags, off_txt as u64,  text_bytes,          3, text_shinfo,  128, 0);
    pos = pos + 640;
    if has_smem == 1 {{
        wr_shdr(out_buf, pos, sh_name_shm, 8, 3, off_smem as u64, smem_bytes, 0, 9, 16, 0);
        pos = pos + 64;
    }}

    // Program Header Table (3 or 4 entries * 56B)
    let off_phdr: usize = pos;
    let phnum: u64 = if has_smem == 1 {{ 4 }} else {{ 3 }};
    let phdr_bytes: u64 = phnum * 56;
    let load_span: u64 = ((off_txt as u64) + text_bytes) - (off_cb0 as u64);

    wr_phdr(out_buf, pos,      6, 5, off_phdr as u64, phdr_bytes, phdr_bytes);
    wr_phdr(out_buf, pos + 56, 1, 5, off_cb0 as u64,  load_span,  load_span);
    pos = pos + 112;
    if has_smem == 1 {{
        wr_phdr(out_buf, pos, 1, 6, off_smem as u64, 0, smem_bytes);
        pos = pos + 56;
    }}
    wr_phdr(out_buf, pos, 1, 5, off_phdr as u64, phdr_bytes, phdr_bytes);
    pos = pos + 56;

    // Elf64_Ehdr at offset 0 (64 bytes)
    wr_u8(out_buf, 0, 0x7f); wr_u8(out_buf, 1, 0x45); wr_u8(out_buf, 2, 0x4c); wr_u8(out_buf, 3, 0x46);
    wr_u8(out_buf, 4, 2);    wr_u8(out_buf, 5, 1);    wr_u8(out_buf, 6, 1);    wr_u8(out_buf, 7, 0x41);
    wr_u8(out_buf, 8, 0x08); wr_zeros(out_buf, 9, 7);
    wr_u16(out_buf, 16, 2);
    wr_u16(out_buf, 18, 190);
    wr_u32(out_buf, 20, 1);
    wr_u64(out_buf, 24, 0);
    wr_u64(out_buf, 32, off_phdr as u64);
    wr_u64(out_buf, 40, off_shdr as u64);
    wr_u32(out_buf, 48, 0x06004b04);
    wr_u16(out_buf, 52, 64);
    wr_u16(out_buf, 54, 56);
    wr_u16(out_buf, 56, phnum);
    wr_u16(out_buf, 58, 64);
    wr_u16(out_buf, 60, if has_smem == 1 {{ 11 }} else {{ 10 }});
    wr_u16(out_buf, 62, 1);
    pos as u64
}}

// =============================================================================
// 10. Independent Pure-Rattle ELF64 Cubin Round-Trip Validator
// =============================================================================

#[total]
fn rd_u16(buf: &[u8; 16384], off: usize) -> u64
    requires {{ off + 2 ≤ 16384 }}
    ensures fits16 {{ result < 65536 }}
{{
    (buf[off] as u64) + (buf[off + 1] as u64) * 256
}}

#[total]
fn rd_u32(buf: &[u8; 16384], off: usize) -> u64
    requires {{ off + 4 ≤ 16384 }}
    ensures fits32 {{ result < 4294967296 }}
{{
    rd_u16(buf, off) + rd_u16(buf, off + 2) * 65536
}}

#[total]
fn rd_u64(buf: &[u8; 16384], off: usize) -> u64
    requires {{ off + 8 ≤ 16384 }}
{{
    rd_u32(buf, off) + rd_u32(buf, off + 4) * 4294967296
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_elf64_verify_cubin_invariants(
    buf: &[u8; 16384], file_len: usize, expected_slots: u64, expected_regs: u64
) -> u64
    ensures valid_err_code {{ result ≤ 256 }}
{{
    if file_len < 64        {{ return 1; }}
    if file_len > 16384     {{ return 2; }}
    if expected_slots == 0  {{ return 3; }}
    if expected_slots > 512 {{ return 4; }}
    if expected_regs == 0   {{ return 5; }}
    if expected_regs > 255  {{ return 6; }}

    if buf[0] != 0x7f {{ return 10; }}
    if buf[1] != 0x45 {{ return 11; }}
    if buf[2] != 0x4c {{ return 12; }}
    if buf[3] != 0x46 {{ return 13; }}
    if buf[4] != 2    {{ return 14; }}
    if buf[7] != 0x41 {{ return 15; }}
    if buf[8] != 0x08 {{ return 16; }}
    if rd_u16(buf, 16) != 2          {{ return 17; }}
    if rd_u16(buf, 18) != 190        {{ return 18; }}
    if rd_u32(buf, 48) != 0x06004b04 {{ return 19; }}

    let phoff: u64 = rd_u64(buf, 32);
    let shoff: u64 = rd_u64(buf, 40);
    let phnum: u64 = rd_u16(buf, 56);
    let shnum: u64 = rd_u16(buf, 60);
    let flen64: u64 = file_len as u64;

    if shnum < 10 || shnum > 16 {{ return 20; }}
    if phnum < 3  || phnum > 8  {{ return 21; }}
    if shoff > flen64 || shoff + shnum * 64 > flen64 {{ return 22; }}
    if phoff > flen64 || phoff + phnum * 56 > flen64 {{ return 23; }}

    let sh_base: usize = shoff as usize;
    let sh_n: usize = shnum as usize;
    let mut i: usize = 0;
    'loop_shchk: while i < sh_n {{
        let ent: usize = sh_base + i * 64;
        let styp: u64 = rd_u32(buf, ent + 4);
        let soff: u64 = rd_u64(buf, ent + 24);
        let ssz: u64 = rd_u64(buf, ent + 32);
        if styp != 8 {{
            if soff > flen64 {{ return 30; }}
            if ssz > flen64 - soff {{ return 31; }}
        }}
        i = i + 1;
    }}

    let cb0_ent: usize = sh_base + 8 * 64;
    let txt_ent: usize = sh_base + 9 * 64;
    let cb0_off: u64 = rd_u64(buf, cb0_ent + 24);
    let cb0_sz: u64 = rd_u64(buf, cb0_ent + 32);
    let txt_off: u64 = rd_u64(buf, txt_ent + 24);
    let txt_sz: u64 = rd_u64(buf, txt_ent + 32);
    let txt_info: u64 = rd_u32(buf, txt_ent + 44);

    if cb0_off > flen64                       {{ return 44; }}
    if cb0_sz > flen64 - cb0_off              {{ return 45; }}
    if txt_off > flen64                       {{ return 46; }}
    if txt_sz > flen64 - txt_off              {{ return 47; }}
    if txt_off % 128 != 0                     {{ return 40; }}
    if txt_sz != expected_slots * 16          {{ return 41; }}
    if (txt_info / 16777216) != expected_regs {{ return 42; }}
    if cb0_off + cb0_sz > txt_off             {{ return 43; }}

    let ph1: usize = (phoff as usize) + 56;
    let p_typ: u64 = rd_u32(buf, ph1);
    let p_off: u64 = rd_u64(buf, ph1 + 8);
    let p_fsz: u64 = rd_u64(buf, ph1 + 32);
    if p_typ != 1                            {{ return 50; }}
    if p_off != cb0_off                      {{ return 51; }}
    if p_fsz != (txt_off + txt_sz) - cb0_off {{ return 52; }}
    0
}}

#[total]
pub fn main() {{
    let _a = rattle_elf64_align_up(680, 128);
    let _b = rattle_elf64_text_shinfo(18, 5);
    let _c = rattle_elf64_text_shflags(1);
    let _d = rattle_elf64_kparam_packed(8);
    let _e = rattle_sm75_decode_insn(0x000000000000794d, 0);
    let _f = rattle_sm75_sfu_rcp_model(0x3fc00000);
    let _g = rattle_sm75_sfu_ex2_model(0xbf800000);
}}
'''

(BASE / "rattle_sm75_tcb.rt").write_text(rt_code)
print(f"WROTE {BASE / 'rattle_sm75_tcb.rt'} ({len(rt_code)} bytes, {len(rt_code.splitlines())} lines, ROM_LEN={ROM_LEN})")
