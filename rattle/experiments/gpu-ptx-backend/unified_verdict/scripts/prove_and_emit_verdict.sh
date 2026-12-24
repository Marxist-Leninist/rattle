#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-source unified code+proof GPU PTX verdict pipeline.
# Proves src/main.rt (theorem -> typing), compiles the proved MIR directly into an executable
# via `rattle verdict` (no --unproved), emits all 4 sm_75 PTX kernels, optionally assembles with
# ptxas, and verifies 7 fail-closed single-source mutants.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$HERE/out-verdict"}
mkdir -p "$OUT/ptx" "$OUT/mutants"

: "${RATTLE_BIN:?path to rattle compiler binary}"
: "${RATTLE_LOGIC_ROOT:?path to rattle repo root containing antt/ and rattle/logic/}"
: "${RATTLE_CALL_TABLE:?path to generated RattleCallTable/src directory}"
: "${RATTLE_CHECKED_LOGIC:?path to checked-linux logic directory (including RattleLinuxHost)}"
: "${RATTLE_LOGIC_HASHES:?path to linux.hashes file}"

LOGIC=()
while IFS=$'\t' read -r k v; do
  if [ "$k" = "RattleCallTable" ]; then
    LOGIC+=(--logic "$k=$RATTLE_CALL_TABLE")
  else
    LOGIC+=(--logic "$k=$RATTLE_LOGIC_ROOT/$v")
  fi
done < "$HERE/scripts/logic.tsv"

LFLAGS=(--threads 1 --library-crates core --logic-hashes "$RATTLE_LOGIC_HASHES" --checked-logic "$RATTLE_CHECKED_LOGIC" "${LOGIC[@]}")

echo "=== 1. Prove minimal core crate ==="
"$RATTLE_BIN" interface --library-crates core --crate-name core --output "$OUT/core.rti" --codegen-output "$OUT/core.rtc" "$HERE/src/core.rt"
"$RATTLE_BIN" contracts "${LFLAGS[@]}" --crate-name core --output "$OUT/core.contracts" "$HERE/src/core.rt"
"$RATTLE_BIN" theorem   "${LFLAGS[@]}" --crate-name core --contracts "$OUT/core.contracts" --output "$OUT/core.theorem" "$HERE/src/core.rt"
"$RATTLE_BIN" typing    "${LFLAGS[@]}" --crate-name core --output "$OUT/core.typing" "$OUT/core.theorem"

echo "=== 2. Link libc putchar foreign image ==="
"$RATTLE_BIN" object --baseline --library-crates core --crate-name core --output "$OUT/core.rto" "$HERE/src/core.rt"
"$RATTLE_BIN" object --baseline --library-crates core --crate-name unified_gpu_ptx --interface "$OUT/core.rti" --codegen-interface "$OUT/core.rtc" --output "$OUT/unified_gpu_ptx.rto" "$HERE/src/main.rt"
"$RATTLE_BIN" imports --library-crates core --crate-name unified_gpu_ptx --output "$OUT/imports.o" "$OUT/core.rto" "$OUT/unified_gpu_ptx.rto"
"${CC:-cc}" "$OUT/imports.o" -o "$OUT/image"

echo "=== 3. Single-source theorem -> typing -> verdict (zero --unproved) ==="
"$RATTLE_BIN" theorem "${LFLAGS[@]}" --crate-name unified_gpu_ptx \
  --interface "$OUT/core.rti" --contracts "$OUT/core.contracts" \
  --antt "Lib.antt=$HERE/proofs/Lib.antt" --antt "Invariants.antt=$HERE/proofs/Invariants.antt" \
  --output "$OUT/unified_gpu_ptx.theorem" "$HERE/src/main.rt"
"$RATTLE_BIN" typing  "${LFLAGS[@]}" --crate-name unified_gpu_ptx \
  --output "$OUT/unified_gpu_ptx.typing" "$OUT/unified_gpu_ptx.theorem"
"$RATTLE_BIN" verdict "${LFLAGS[@]}" --crate-name unified_gpu_ptx \
  --image "$OUT/image" --axiom "unified_gpu_ptx::putchar" \
  --output "$OUT/unified_gpu_ptx.elf" "$OUT/core.theorem" "$OUT/unified_gpu_ptx.theorem"
chmod +x "$OUT/unified_gpu_ptx.elf"

echo "=== 4. Execute verdict ELF and split 4 sm_75 PTX kernels ==="
"$OUT/unified_gpu_ptx.elf" > "$OUT/all_kernels.ptx.bundle"
python3 - "$OUT" "${PTXAS:-}" <<'PY'
import hashlib, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
ptxas = sys.argv[2]
cur, buf, emitted = None, [], {}
for ln in (out / "all_kernels.ptx.bundle").read_text(encoding="utf-8").splitlines(keepends=True):
    if ln.startswith("// === BEGIN_PTX "): cur, buf = ln.split()[3], []
    elif ln.startswith("// === END_PTX ==="): emitted[cur] = "".join(buf).encode("utf-8"); cur = None
    elif cur is not None: buf.append(ln)
assert len(emitted) == 4, list(emitted)
for name, raw in sorted(emitted.items()):
    p = out / "ptx" / name
    p.write_bytes(raw)
    print(f"EMITTED {name}: {len(raw)}B sha256={hashlib.sha256(raw).hexdigest()}")
    if ptxas:
        c = out / "ptx" / name.replace(".ptx", ".cubin")
        r = subprocess.run([ptxas, "-v", "--gpu-name=sm_75", str(p), "-o", str(c)], capture_output=True, text=True, check=True)
        assert "0 bytes spill stores, 0 bytes spill loads" in (r.stdout + r.stderr)
        print(f"ASSEMBLED {c.name}: {c.stat().st_size}B sha256={hashlib.sha256(c.read_bytes()).hexdigest()}")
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
    "--crate-name", "unified_gpu_ptx",
    "--interface", str(out / "core.rti"), "--contracts", str(out / "core.contracts"),
    "--logic-hashes", hashes, "--checked-logic", checked,
    "--antt", f"Lib.antt={here / 'proofs/Lib.antt'}",
    "--antt", f"Invariants.antt={here / 'proofs/Invariants.antt'}",
] + logic_args
mutants = [
    ("m1_delay_stride", "{ d * width_channels() }", "{ (d - 1) * width_channels() }"),
    ("m2_tap_offset", "{ k * width_channels() }", "{ k * (width_channels() + 1) }"),
    ("m3_bwd_guard", "{ seq_len() - d }", "{ seq_len() + 1 - d }"),
    ("m4_adamw_blocks", "{ n / cta_threads() }", "{ n / cta_threads() - 1 }"),
    ("m5_max_n_excl", "{ max_batch() * batch_stride() + 1 }", "{ max_batch() * batch_stride() }"),
    ("m6_tap_delay_table", "else { 128 }", "else { 256 }"),
    ("m7_rope_inv_sign", "3 * yp - 4 * xp", "3 * yp + 4 * xp"),
]
for name, old, new in mutants:
    assert src.count(old) == 1
    m_rt = out / "mutants" / f"{name}.rt"
    m_thm = out / "mutants" / f"{name}.theorem"
    m_rt.write_text(src.replace(old, new, 1), encoding="utf-8")
    r = subprocess.run(base + ["--output", str(m_thm), str(m_rt)], capture_output=True, text=True)
    assert r.returncode == 1 and (not m_thm.exists() or m_thm.stat().st_size == 0), (name, r.returncode)
    print(f"MUTANT_REJECTED {name} (rc=1, theorem blocked)")
print("UNIFIED_VERDICT_PIPELINE_ALL_PASSED")
PY
