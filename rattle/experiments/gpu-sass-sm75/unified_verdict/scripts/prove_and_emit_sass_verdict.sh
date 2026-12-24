#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-source unified code+proof direct sm_75 SASS + ELF64 CUDA cubin verdict pipeline.
# Proves src/main.rt (theorem -> typing), compiles directly from proof.theorem via `rattle verdict`
# (zero --unproved, zero ptxas, zero Python ELF packer), emits 2,472B .cubin binaries directly,
# optionally validates 301 cubins byte-for-byte against an independent ptxas oracle, and checks 7 mutants.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$HERE/out-verdict"}
mkdir -p "$OUT/cubins" "$OUT/mutants"

: "${RATTLE_BIN:?path to rattle compiler binary}"
: "${RATTLE_LOGIC_ROOT:?path to rattle repo root containing antt/ and rattle/logic/}"
: "${RATTLE_CALL_TABLE:?path to generated RattleCallTable/src directory}"
: "${RATTLE_CHECKED_LOGIC:?path to checked-linux logic directory (including RattleLinuxHost)}"
: "${RATTLE_LOGIC_HASHES:?path to linux.hashes file}"

LOGIC=()
while IFS=$'\t' read -r k v; do
  if [ "$k" = "RattleCallTable" ]; then LOGIC+=(--logic "$k=$RATTLE_CALL_TABLE")
  else LOGIC+=(--logic "$k=$RATTLE_LOGIC_ROOT/$v"); fi
done < "$HERE/scripts/logic.tsv"

LFLAGS=(--threads 1 --library-crates core --logic-hashes "$RATTLE_LOGIC_HASHES" --checked-logic "$RATTLE_CHECKED_LOGIC" "${LOGIC[@]}")

echo "=== 1. Prove minimal core crate ==="
"$RATTLE_BIN" interface --library-crates core --crate-name core --output "$OUT/core.rti" --codegen-output "$OUT/core.rtc" "$HERE/src/core.rt"
"$RATTLE_BIN" contracts "${LFLAGS[@]}" --crate-name core --output "$OUT/core.contracts" "$HERE/src/core.rt"
"$RATTLE_BIN" theorem   "${LFLAGS[@]}" --crate-name core --contracts "$OUT/core.contracts" --output "$OUT/core.theorem" "$HERE/src/core.rt"
"$RATTLE_BIN" typing    "${LFLAGS[@]}" --crate-name core --output "$OUT/core.typing" "$OUT/core.theorem"

echo "=== 2. Link libc getchar+putchar foreign image ==="
"$RATTLE_BIN" object --baseline --library-crates core --crate-name core --output "$OUT/core.rto" "$HERE/src/core.rt"
"$RATTLE_BIN" object --baseline --library-crates core --crate-name unified_sass_cubin --interface "$OUT/core.rti" --codegen-interface "$OUT/core.rtc" --output "$OUT/unified_sass_cubin.rto" "$HERE/src/main.rt"
"$RATTLE_BIN" imports --library-crates core --crate-name unified_sass_cubin --output "$OUT/imports.o" "$OUT/core.rto" "$OUT/unified_sass_cubin.rto"
"${CC:-cc}" "$OUT/imports.o" -o "$OUT/image"

echo "=== 3. Single-source theorem -> typing -> verdict (zero --unproved) ==="
"$RATTLE_BIN" theorem "${LFLAGS[@]}" --crate-name unified_sass_cubin \
  --interface "$OUT/core.rti" --contracts "$OUT/core.contracts" \
  --antt "Lib.antt=$HERE/proofs/Lib.antt" --antt "Invariants.antt=$HERE/proofs/Invariants.antt" \
  --output "$OUT/unified_sass_cubin.theorem" "$HERE/src/main.rt"
"$RATTLE_BIN" typing  "${LFLAGS[@]}" --crate-name unified_sass_cubin \
  --output "$OUT/unified_sass_cubin.typing" "$OUT/unified_sass_cubin.theorem"
"$RATTLE_BIN" verdict "${LFLAGS[@]}" --crate-name unified_sass_cubin \
  --image "$OUT/image" --axiom "unified_sass_cubin::getchar" --axiom "unified_sass_cubin::putchar" \
  --output "$OUT/unified_sass_cubin.elf" "$OUT/core.theorem" "$OUT/unified_sass_cubin.theorem"
chmod +x "$OUT/unified_sass_cubin.elf"

echo "=== 4. Emit direct sm_75 cubins & test launch guard (and optional ptxas oracle) ==="
python3 - "$OUT" "${PTXAS:-}" <<'PY'
import hashlib, random, struct, subprocess, sys, tempfile
from pathlib import Path

out = Path(sys.argv[1])
ptxas = sys.argv[2]
elf = str(out / "unified_sass_cubin.elf")

def emit(mid, imm):
    r = subprocess.run([elf], input=struct.pack("<BI", mid, imm), capture_output=True, timeout=10)
    assert r.returncode == 0 and len(r.stdout) == 2472, (mid, imm, r.returncode, len(r.stdout))
    return r.stdout

for mid, name in enumerate(["store_u32", "add_u32", "xor_u32", "and_u32", "mul_u32"]):
    for imm in (0x12345678, 0xffffffff):
        raw = emit(mid, imm)
        p = out / "cubins" / f"{name}-{imm}.cubin"
        p.write_bytes(raw)
        print(f"EMITTED {p.name}: 2472B sha256={hashlib.sha256(raw).hexdigest()}")

# Verify built-in proved launch guard (mode=99)
assert subprocess.run([elf], input=struct.pack("<BQQQQ", 99, 1, 1, 4, 4), capture_output=True).returncode == 0
for bad in [(2,1,4,4), (1,2,4,4), (1,1,3,4), (1,1,4,5), (1,1,4,2**64-4), (1,1,4,0)]:
    assert subprocess.run([elf], input=struct.pack("<BQQQQ", 99, *bad), capture_output=True).returncode == 2

if ptxas:
    rg = random.Random(0x53415353)
    consts = sorted(set([1,2,7,127,128,255,256,257,65535,65536,0x12345678,0x7fffffff,0x80000000,0xfffffffe,0xffffffff] + [rg.randrange(1, 2**32) for _ in range(48)]))
    specs = [
        (0, "store_u32", False, lambda k: f"mov.u32 %v, {k};", lambda k: True),
        (1, "add_u32",   True,  lambda k: f"ld.param.u32 %x, [src];\n  add.u32 %v, %x, {k};", lambda k: True),
        (2, "xor_u32",   True,  lambda k: f"ld.param.u32 %x, [src];\n  xor.b32 %v, %x, {k};", lambda k: k != 0xffffffff),
        (3, "and_u32",   True,  lambda k: f"ld.param.u32 %x, [src];\n  and.b32 %v, %x, {k};", lambda k: k != 0xffffffff),
        (4, "mul_u32",   True,  lambda k: f"ld.param.u32 %x, [src];\n  mul.lo.u32 %v, %x, {k};", lambda k: (k&(k-1))!=0 and k!=0xffffffff and ((k+1)&k)!=0 and k!=0x80000001),
    ]
    n = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for mid, name, is_b, op_fn, flt in specs:
            for k in consts:
                if not flt(k): continue
                sp = ", .param .u32 src" if is_b else ""
                rd = ".reg .u32 %x, %v;" if is_b else ".reg .u32 %v;"
                (td/"ref.ptx").write_text(f".version 8.4\n.target sm_75\n.address_size 64\n.visible .entry {name}(.param .u64 dest{sp}) {{\n .reg .u64 %p;\n {rd}\n ld.param.u64 %p, [dest];\n {op_fn(k)}\n st.global.u32 [%p], %v;\n ret;\n}}\n")
                subprocess.run([ptxas, "-arch=sm_75", "-O3", str(td/"ref.ptx"), "-o", str(td/"ref.cubin")], check=True, capture_output=True)
                assert emit(mid, k) == (td/"ref.cubin").read_bytes(), (name, k)
                n += 1
    print(f"PTXAS_ORACLE_EXACT_MATCH: {n} full 2,472B cubins ({n*2472} bytes)")
PY

echo "=== 5. Verify 7 fail-closed single-source mutants ==="
python3 - "$HERE" "$OUT" "$RATTLE_BIN" "$RATTLE_LOGIC_ROOT" "$RATTLE_CALL_TABLE" "$RATTLE_CHECKED_LOGIC" "$RATTLE_LOGIC_HASHES" <<'PY'
import subprocess, sys
from pathlib import Path
here, out = Path(sys.argv[1]), Path(sys.argv[2])
rattle, logic_root, call_table, checked, hashes = sys.argv[3:8]
src = (here / "src/main.rt").read_text(encoding="utf-8")
logic_args = []
for ln in (here / "scripts/logic.tsv").read_text().splitlines():
    k, v = ln.split("\t")
    logic_args += ["--logic", f"{k}={call_table if k == 'RattleCallTable' else str(Path(logic_root) / v)}"]
base = [
    rattle, "theorem", "--threads", "1", "--library-crates", "core",
    "--crate-name", "unified_sass_cubin",
    "--interface", str(out / "core.rti"), "--contracts", str(out / "core.contracts"),
    "--logic-hashes", hashes, "--checked-logic", checked,
    "--antt", f"Lib.antt={here / 'proofs/Lib.antt'}",
    "--antt", f"Invariants.antt={here / 'proofs/Invariants.antt'}",
] + logic_args
mutants = [
    ("m1_imm_shift", "imm * 4294967296", "imm * 2147483648"),
    ("m2_const_addr", "(bytes / 4) * 1099511627776", "(bytes / 2) * 1099511627776"),
    ("m3_top_ctrl", "control * 1099511627776 + body", "control * 549755813888 + body"),
    ("m4_lop3_lut", "{ 126746879 + lut * 256 }", "{ 126746879 + lut * 512 }"),
    ("m5_text_align", "{ nv_constant0_off(is_binop) + nv_constant0_size(is_binop) + text_pad(is_binop) }", "{ nv_constant0_off(is_binop) + nv_constant0_size(is_binop) + 4 }"),
    ("m6_total_size", "{ phoff_exact(is_binop) + phdr_count() * phdr_entry_bytes() }", "{ phoff_exact(is_binop) + phdr_count() * phdr_entry_bytes() + 4 }"),
    ("m7_launch_align", "addr % 4 == 0 &&", ""),
]
for name, old, new in mutants:
    assert src.count(old) == 1
    m_rt = out / "mutants" / f"{name}.rt"
    m_thm = out / "mutants" / f"{name}.theorem"
    m_rt.write_text(src.replace(old, new, 1), encoding="utf-8")
    r = subprocess.run(base + ["--output", str(m_thm), str(m_rt)], capture_output=True, text=True)
    assert r.returncode == 1 and (not m_thm.exists() or m_thm.stat().st_size == 0), (name, r.returncode)
    print(f"MUTANT_REJECTED {name} (rc=1, verdict blocked)")
print("UNIFIED_SASS_VERDICT_PIPELINE_ALL_PASSED")
PY
