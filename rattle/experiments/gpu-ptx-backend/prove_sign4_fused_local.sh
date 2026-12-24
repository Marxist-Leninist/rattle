#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Rattle/AnTT formal proof of 3-stage bottleneck resolution:
#   Stage 1: GDDR6 fusion traffic/VRAM elimination + Roofline classifier/floor
#   Stage 2: Double-bijective smem `b*288 + j*36 + g` zero read/write bank conflicts + 32x L1 reduction
#   Stage 3: Compute ALU crossover (XOR at B=1 vs FFMA at B>=2) + IEEE-754 XOR-sign + bounds
# Includes 4 negative mutants (broken Roofline, broken XOR, broken row offset, broken smem stride 32).
set -euo pipefail
cd "$(dirname "$0")"
RATTLE_BIN="${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
RATTLE_CORE_DIR="${RATTLE_CORE_DIR:-/opt/sg-private/q4-llama-rattle-msi-385b1535/core}"
RATTLE_CHECKED_LOGIC="${RATTLE_CHECKED_LOGIC:-/opt/sg-private/q4-llama-rattle-msi-385b1535/checked}"
RATTLE_LOGIC_HASHES="${RATTLE_LOGIC_HASHES:-/opt/sg-private/q4-llama-rattle-msi-385b1535/logic.hashes}"
RATTLE_LOGIC_ARGS_FILE="${RATTLE_LOGIC_ARGS_FILE:-/mnt/geth-vol1/dot-bink-sign-pair-rattle.lWn3HU/logic.args}"
mapfile -t LOGIC < "$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name sign4_fused_verify --library-crates core \
  --interface "$RATTLE_CORE_DIR/core.rti" \
  --contracts "$RATTLE_CORE_DIR/core.contracts" \
  --checked-logic "$RATTLE_CHECKED_LOGIC" \
  --logic-hashes "$RATTLE_LOGIC_HASHES" \
  "${LOGIC[@]}" --antt Lib.antt=proofs/Sign4Fused.antt)
mkdir -p out-fused-proof

bound() {
  test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 2500000 || return 3
  (ulimit -v 3145728; timeout 45s nice -n 15 ionice -c3 /usr/bin/time -f 'elapsed=%e peak_rss_kib=%M exit=%x' "$@")
}

echo "=== 1. Positive proof: rattle theorem (16 total functions) ==="
bound "$RATTLE_BIN" theorem --output out-fused-proof/sign4_fused.theorem "${common[@]}" src/sign4_fused_verify.rt > out-fused-proof/theorem.log 2>&1
cat out-fused-proof/theorem.log
test -s out-fused-proof/sign4_fused.theorem

echo "=== 2. Positive proof: rattle typing ==="
bound "$RATTLE_BIN" typing --output out-fused-proof/sign4_fused.typing "${common[@]}" out-fused-proof/sign4_fused.theorem > out-fused-proof/typing.log 2>&1
cat out-fused-proof/typing.log
test -s out-fused-proof/sign4_fused.typing

echo "=== 3. Negative mutant 1: broken classify_bottleneck ==="
sed 's/if t_compute >= t_mem && t_compute >= t_io {/if t_compute >= t_io {/' src/sign4_fused_verify.rt > out-fused-proof/mutant_roofline.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-fused-proof/mutant_roofline.theorem "${common[@]}" out-fused-proof/mutant_roofline.rt > out-fused-proof/mutant_roofline.log 2>&1 || rc=$?
echo "mutant_roofline RC=$rc"
test "$rc" -eq 1 && test ! -s out-fused-proof/mutant_roofline.theorem
tail -n 6 out-fused-proof/mutant_roofline.log

echo "=== 4. Negative mutant 2: broken sign_xor_f32_bits ==="
sed 's/x_bits + 2147483648/x_bits + 2147483649/' src/sign4_fused_verify.rt > out-fused-proof/mutant_xor.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-fused-proof/mutant_xor.theorem "${common[@]}" out-fused-proof/mutant_xor.rt > out-fused-proof/mutant_xor.log 2>&1 || rc=$?
echo "mutant_xor RC=$rc"
test "$rc" -eq 1 && test ! -s out-fused-proof/mutant_xor.theorem
tail -n 6 out-fused-proof/mutant_xor.log

echo "=== 5. Negative mutant 3: broken row_group_byte_offset ==="
sed 's/(row \* k_groups + g) \* group_bytes/(row * k_groups + g + 1) * group_bytes/' src/sign4_fused_verify.rt > out-fused-proof/mutant_row.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-fused-proof/mutant_row.theorem "${common[@]}" out-fused-proof/mutant_row.rt > out-fused-proof/mutant_row.log 2>&1 || rc=$?
echo "mutant_row RC=$rc"
test "$rc" -eq 1 && test ! -s out-fused-proof/mutant_row.theorem
tail -n 6 out-fused-proof/mutant_row.log

echo "=== 6. Negative mutant 4: broken smem stride (36 -> 32 causes 8-way write bank conflict) ==="
sed 's/j1 \* 36 + g1/j1 * 32 + g1/; s/j2 \* 36 + g2/j2 * 32 + g2/' src/sign4_fused_verify.rt > out-fused-proof/mutant_bank.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-fused-proof/mutant_bank.theorem "${common[@]}" out-fused-proof/mutant_bank.rt > out-fused-proof/mutant_bank.log 2>&1 || rc=$?
echo "mutant_bank RC=$rc"
test "$rc" -eq 1 && test ! -s out-fused-proof/mutant_bank.theorem
tail -n 6 out-fused-proof/mutant_bank.log

echo "=== FUSED PROOF RECEIPTS ==="
sha256sum src/sign4_fused_verify.rt proofs/Sign4Fused.antt out-fused-proof/sign4_fused.theorem out-fused-proof/sign4_fused.typing
echo "ALL_SIGN4_FUSED_V2_PROOFS_AND_MUTANTS_PASSED"
