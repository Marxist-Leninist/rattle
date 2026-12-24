#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Rattle/AnTT formal proof of hybrid partitioning, alignment, cost model, and mode
# selector contracts (11 #[total] functions + 3 deliberately broken negative mutants).
set -euo pipefail
cd "$(dirname "$0")"
RATTLE_BIN="${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
RATTLE_CORE_DIR="${RATTLE_CORE_DIR:-/opt/sg-private/q4-llama-rattle-msi-385b1535/core}"
RATTLE_CHECKED_LOGIC="${RATTLE_CHECKED_LOGIC:-/opt/sg-private/q4-llama-rattle-msi-385b1535/checked}"
RATTLE_LOGIC_HASHES="${RATTLE_LOGIC_HASHES:-/opt/sg-private/q4-llama-rattle-msi-385b1535/logic.hashes}"
RATTLE_LOGIC_ARGS_FILE="${RATTLE_LOGIC_ARGS_FILE:-/mnt/geth-vol1/dot-bink-sign-pair-rattle.lWn3HU/logic.args}"
mapfile -t LOGIC < "$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name sign4_hybrid_verify --library-crates core \
  --interface "$RATTLE_CORE_DIR/core.rti" \
  --contracts "$RATTLE_CORE_DIR/core.contracts" \
  --checked-logic "$RATTLE_CHECKED_LOGIC" \
  --logic-hashes "$RATTLE_LOGIC_HASHES" \
  "${LOGIC[@]}" --antt Lib.antt=proofs/Sign4Hybrid.antt)
mkdir -p out-hybrid-proof

bound() {
  test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 2500000 || return 3
  (ulimit -v 3145728; timeout 45s nice -n 15 ionice -c3 /usr/bin/time -f 'elapsed=%e peak_rss_kib=%M exit=%x' "$@")
}

echo "=== 1. Positive proof: rattle theorem ==="
bound "$RATTLE_BIN" theorem --output out-hybrid-proof/sign4_hybrid.theorem "${common[@]}" src/sign4_hybrid_verify.rt > out-hybrid-proof/theorem.log 2>&1
cat out-hybrid-proof/theorem.log
test -s out-hybrid-proof/sign4_hybrid.theorem

echo "=== 2. Positive proof: rattle typing ==="
bound "$RATTLE_BIN" typing --output out-hybrid-proof/sign4_hybrid.typing "${common[@]}" out-hybrid-proof/sign4_hybrid.theorem > out-hybrid-proof/typing.log 2>&1
cat out-hybrid-proof/typing.log
test -s out-hybrid-proof/sign4_hybrid.typing

echo "=== 3. Negative mutant 1: broken select_best_mode (returns hybrid when GPU faster) ==="
sed 's/if t_gpu <= t_cpu && t_gpu <= t_hyb {/if t_gpu < t_cpu \&\& t_gpu < t_hyb {/' src/sign4_hybrid_verify.rt > out-hybrid-proof/mutant_selector.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-hybrid-proof/mutant_selector.theorem "${common[@]}" out-hybrid-proof/mutant_selector.rt > out-hybrid-proof/mutant_selector.log 2>&1 || rc=$?
echo "mutant_selector RC=$rc"
test "$rc" -eq 1 && test ! -s out-hybrid-proof/mutant_selector.theorem
tail -n 6 out-hybrid-proof/mutant_selector.log

echo "=== 4. Negative mutant 2: broken hybrid_snap_split (breaks alignment) ==="
sed 's/{ (k \/ align) \* align }/{ k }/' src/sign4_hybrid_verify.rt > out-hybrid-proof/mutant_align.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-hybrid-proof/mutant_align.theorem "${common[@]}" out-hybrid-proof/mutant_align.rt > out-hybrid-proof/mutant_align.log 2>&1 || rc=$?
echo "mutant_align RC=$rc"
test "$rc" -eq 1 && test ! -s out-hybrid-proof/mutant_align.theorem
tail -n 6 out-hybrid-proof/mutant_align.log

echo "=== 5. Negative mutant 3: broken hybrid_suffix_out_bytes (overlapping boundary) ==="
sed 's/{ (n - k) \* byte_stride }/{ (n - k) * byte_stride + byte_stride }/' src/sign4_hybrid_verify.rt > out-hybrid-proof/mutant_overlap.rt
rc=0
bound "$RATTLE_BIN" theorem --output out-hybrid-proof/mutant_overlap.theorem "${common[@]}" out-hybrid-proof/mutant_overlap.rt > out-hybrid-proof/mutant_overlap.log 2>&1 || rc=$?
echo "mutant_overlap RC=$rc"
test "$rc" -eq 1 && test ! -s out-hybrid-proof/mutant_overlap.theorem
tail -n 6 out-hybrid-proof/mutant_overlap.log

echo "=== HYBRID PROOF RECEIPTS ==="
sha256sum src/sign4_hybrid_verify.rt proofs/Sign4Hybrid.antt out-hybrid-proof/sign4_hybrid.theorem out-hybrid-proof/sign4_hybrid.typing
echo "ALL_SIGN4_HYBRID_PROOFS_AND_MUTANTS_PASSED"
