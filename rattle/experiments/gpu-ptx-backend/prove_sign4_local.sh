#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Rattle/AnTT formal proof of sign4 GPU arithmetic, indexing, vectorization,
# partition coverage, and host launch-guard contracts (plus 3 negative mutants).
# Does NOT prove PTX lowering, ptxas, or CUDA driver execution.
set -euo pipefail
cd "$(dirname "$0")"
RATTLE_BIN="${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
RATTLE_CORE_DIR="${RATTLE_CORE_DIR:-/opt/sg-private/q4-llama-rattle-msi-385b1535/core}"
RATTLE_CHECKED_LOGIC="${RATTLE_CHECKED_LOGIC:-/opt/sg-private/q4-llama-rattle-msi-385b1535/checked}"
RATTLE_LOGIC_HASHES="${RATTLE_LOGIC_HASHES:-/opt/sg-private/q4-llama-rattle-msi-385b1535/logic.hashes}"
RATTLE_LOGIC_ARGS_FILE="${RATTLE_LOGIC_ARGS_FILE:-/mnt/geth-vol1/dot-bink-sign-pair-rattle.lWn3HU/logic.args}"
mapfile -t LOGIC < "$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name sign4_gpu_verify --library-crates core \
  --interface "$RATTLE_CORE_DIR/core.rti" \
  --contracts "$RATTLE_CORE_DIR/core.contracts" \
  --checked-logic "$RATTLE_CHECKED_LOGIC" \
  --logic-hashes "$RATTLE_LOGIC_HASHES" \
  "${LOGIC[@]}" --antt Lib.antt=proofs/Sign4Gpu.antt)
mkdir -p out-sign4-proof

bound() {
  test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 2500000 || return 3
  (ulimit -v 3145728; timeout 45s nice -n 15 ionice -c3 /usr/bin/time -f 'elapsed=%e peak_rss_kib=%M exit=%x' "$@")
}

echo "=== 1. Positive proof: rattle theorem ==="
bound "$RATTLE_BIN" theorem --output out-sign4-proof/sign4_gpu.theorem "${common[@]}" src/sign4_gpu_verify.rt > out-sign4-proof/theorem.log 2>&1
cat out-sign4-proof/theorem.log
test -s out-sign4-proof/sign4_gpu.theorem

echo "=== 2. Positive proof: rattle typing ==="
bound "$RATTLE_BIN" typing --output out-sign4-proof/sign4_gpu.typing "${common[@]}" out-sign4-proof/sign4_gpu.theorem > out-sign4-proof/typing.log 2>&1
cat out-sign4-proof/typing.log
test -s out-sign4-proof/sign4_gpu.typing

echo "=== 3. Negative mutant 1: inverted sign32 polarity ==="
sed 's/if n>=8 {1065353216} else {3212836864}/if n>=8 {3212836864} else {1065353216}/' src/sign4_gpu_verify.rt > out-sign4-proof/mutant_polarity.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-sign4-proof/mutant_polarity.theorem "${common[@]}" out-sign4-proof/mutant_polarity.rt > out-sign4-proof/mutant_polarity.log 2>&1 || rc=$?
echo "mutant_polarity RC=$rc"
test "$rc" -eq 1 && test ! -s out-sign4-proof/mutant_polarity.theorem
tail -n 6 out-sign4-proof/mutant_polarity.log

echo "=== 4. Negative mutant 2: broken tail_partition_dst offset ==="
sed 's/{ (n \/ width) \* width \* byte_stride }/{ (n \/ width) * width * byte_stride + byte_stride }/' src/sign4_gpu_verify.rt > out-sign4-proof/mutant_tail.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-sign4-proof/mutant_tail.theorem "${common[@]}" out-sign4-proof/mutant_tail.rt > out-sign4-proof/mutant_tail.log 2>&1 || rc=$?
echo "mutant_tail RC=$rc"
test "$rc" -eq 1 && test ! -s out-sign4-proof/mutant_tail.theorem
tail -n 6 out-sign4-proof/mutant_tail.log

echo "=== 5. Negative mutant 3: dropped alignment check in host_launch_guard ==="
sed 's/src % src_align == 0 && dst % dst_align == 0/src % src_align == 0/' src/sign4_gpu_verify.rt > out-sign4-proof/mutant_align.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-sign4-proof/mutant_align.theorem "${common[@]}" out-sign4-proof/mutant_align.rt > out-sign4-proof/mutant_align.log 2>&1 || rc=$?
echo "mutant_align RC=$rc"
test "$rc" -eq 1 && test ! -s out-sign4-proof/mutant_align.theorem
tail -n 6 out-sign4-proof/mutant_align.log

echo "=== PROOF RECEIPTS ==="
sha256sum src/sign4_gpu_verify.rt proofs/Sign4Gpu.antt out-sign4-proof/sign4_gpu.theorem out-sign4-proof/sign4_gpu.typing
echo "ALL_SIGN4_GPU_PROOFS_AND_MUTANTS_PASSED"
