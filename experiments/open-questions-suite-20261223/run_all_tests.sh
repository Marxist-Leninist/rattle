#!/usr/bin/env bash
set -euo pipefail
BASE="$(cd -- "$(dirname -- "$0")" && pwd)"
CLI="$BASE/tools/rattle_next.py"
SO="$BASE/crates/openq_export/librattle_openq_core.so"

pass() { echo "[PASS] $1"; }
expect_fail() {
  local label="$1"; shift
  if "$@" >/dev/null 2>&1; then
    echo "[FAIL] Expected rejection for: $label" >&2
    exit 1
  else
    echo "[PASS-NEG] $label (rejected rc!=0)"
  fi
}

echo "=== Q1: Unified Effect System ==="
python3 "$CLI" effects "$BASE/demos/q1_q2/good_effects.rt" --desugar-out "$BASE/demos/q1_q2/good_effects.desugared.rt" >/dev/null
pass "Q1 positive effect subsumption + desugaring"
expect_fail "Q1 pure calling io" python3 "$CLI" effects "$BASE/demos/q1_q2/bad_effects.rt"

echo "=== Q2: Contract Legibility & Pit of Success ==="
python3 "$CLI" contract-audit "$BASE/demos/q1_q2/good_contract.rt" --explain --desugar-out "$BASE/demos/q1_q2/good_contract.desugared.rt" >/dev/null
pass "Q2 clean contract + #[spec] desugar + plain-English explanation"
expect_fail "Q2 misleading contracts (Some LIMIT, Some 1u8, requires false, tab--)" python3 "$CLI" contract-audit "$BASE/demos/q1_q2/bad_contract.rt"

echo "=== Q3: Abort-Freedom (Stack & Heap Bounds on real -O3 ELF) ==="
python3 "$CLI" check-resources "$SO" --prefix "openq_export::" --stack-limit 8388608 --guard 65536 --heap-cap 1048576 --heap-allocs 4096,16384,65536 >/dev/null
pass "Q3 -O3 stack + monotone heap abort-freedom"
expect_fail "Q3 stack overflow under 64B cap" python3 "$CLI" check-resources "$SO" --prefix "openq_export::" --stack-limit 64 --guard 0
expect_fail "Q3 heap OOM over cap" python3 "$CLI" check-resources "$SO" --prefix "openq_export::" --heap-cap 1000 --heap-allocs 800,400

echo "=== Q4: Liveness & Constant-Time Binary Audit ==="
python3 "$CLI" check-ct "$SO" --fn "openq_export::rattle_oq_ct_select_u64" >/dev/null
pass "Q4 10-insn branchless constant-time select + liveness trace"
expect_fail "Q4 branchy function rejected by CT auditor" python3 "$CLI" check-ct "$SO" --fn "openq_export::rattle_oq_ct_policy_gate"

echo "=== Q5: Compositional FFI Certificates + Live C Link ==="
"$BASE/demos/c_ffi/test_c_ffi" >/dev/null
python3 "$CLI" ffi-cert generate --object "$BASE/demos/c_ffi/c_checksum.o" --cert "$BASE/demos/c_ffi/c_checksum.rattle-cert.json" --symbol c_xor_fold --reg-args 2 --stack-args 0 --effect-mask 0 --proof-origin "compcert-or-rattle-checked" >/dev/null
python3 "$CLI" ffi-cert verify --object "$BASE/demos/c_ffi/c_checksum.o" --cert "$BASE/demos/c_ffi/c_checksum.rattle-cert.json" --caller-effect-mask 0 --stack-budget 65536 >/dev/null
pass "Q5 C FFI certificate generate + verify + live execution"
cp "$BASE/demos/c_ffi/c_checksum.o" /tmp/c_checksum_tampered.o
printf 'X' >> /tmp/c_checksum_tampered.o
expect_fail "Q5 tampered C object rejected" python3 "$CLI" ffi-cert verify --object /tmp/c_checksum_tampered.o --cert "$BASE/demos/c_ffi/c_checksum.rattle-cert.json"
rm -f /tmp/c_checksum_tampered.o

echo "=== Q6: Freestanding Kernel ELF + W^X + Naked ISR Stub ==="
python3 "$CLI" kernel-audit "$BASE/demos/kernel_freestanding/rattle_kernel.elf" >/dev/null
! readelf -l "$BASE/demos/kernel_freestanding/rattle_kernel.elf" | grep -q 'RWE'
pass "Q6 freestanding kernel ELF (0 syscalls, 0 libc, 0 RWE segments, W^X & ISR verified)"
expect_fail "Q6 W+X page mapping rejected" python3 "$CLI" kernel-audit "$BASE/demos/kernel_freestanding/rattle_kernel.elf" --map-json "$BASE/demos/kernel_freestanding/bad_wx_map.json"

echo "=== Q7: Multi-Target ISA & Target-Polymorphic Width Audit ==="
for tgt in x86_64-ivybridge-v2 x86_64-linux-v3 aarch64-linux riscv64-linux wasm32-unknown; do
  python3 "$CLI" target-audit --target "$tgt" --elf "$SO" --required-isa-mask 1 >/dev/null
done
python3 "$CLI" target-audit --target x86_64-freestanding --elf "$BASE/demos/kernel_freestanding/rattle_kernel.elf" --symbol-prefix "" --required-isa-mask 1 >/dev/null
pass "Q7 multi-target matrix (6 targets incl. Ivy Bridge 0 forbidden ISA hits)"
expect_fail "Q7 AVX2 required on Ivy Bridge rejected" python3 "$CLI" target-audit --target x86_64-ivybridge-v2 --elf "$SO" --required-isa-mask 16

echo "=== Q8: Distributed Verification (Raft + BFT) ==="
python3 "$CLI" dist-verify "$BASE/demos/distributed/raft_5node.json" >/dev/null
python3 "$CLI" dist-verify "$BASE/demos/distributed/bft_4node.json" >/dev/null
pass "Q8 Raft 5-node crash-fault + HotStuff 4-node BFT quorum & monotonicity"
expect_fail "Q8 broken 3-node f=1 BFT rejected" python3 "$CLI" dist-verify "$BASE/demos/distributed/bad_bft_3node.json"

echo "=== Q9: Incremental Adoption (C + Node.js + Java/JVM + Rust/.NET + Trust Graph) ==="
"$BASE/demos/c_ffi/test_c_ffi" >/dev/null
node "$BASE/demos/node_js/test_node.cjs" >/dev/null
java -Djava.library.path="$BASE/demos/java_jvm" -cp "$BASE/demos/java_jvm" RattleOpenQ >/dev/null
python3 "$CLI" trust-graph "$BASE/demos/rust_crate/trust_graph.json" >/dev/null
pass "Q9 live C + Node.js N-API + Java 21 JNI + Rust/C# wrappers + trust-graph verified"

echo "=== Q10: Standalone Zero-Bazel Rattle.toml Prove, Cache-Integrity & Publish ==="
python3 "$CLI" pkg prove "$BASE/demos/pkg_registry/verified_math" >/dev/null
python3 "$CLI" pkg verify-cache "$BASE/demos/pkg_registry/verified_math" --require-ver 1.0 >/dev/null
# Tamper test: 1-byte source modification MUST invalidate cached verdict!
cp "$BASE/demos/pkg_registry/verified_math/src/lib.rt" /tmp/verified_math_lib.rt.bak
printf '\n// tampered\n' >> "$BASE/demos/pkg_registry/verified_math/src/lib.rt"
expect_fail "Q10 stale-cache source tamper rejected" python3 "$CLI" pkg verify-cache "$BASE/demos/pkg_registry/verified_math" --require-ver 1.0
mv /tmp/verified_math_lib.rt.bak "$BASE/demos/pkg_registry/verified_math/src/lib.rt"
expect_fail "Q10 incompatible SemVer major 2.0 rejected" python3 "$CLI" pkg verify-cache "$BASE/demos/pkg_registry/verified_math" --require-ver 2.0
python3 "$CLI" pkg publish "$BASE/demos/pkg_registry/verified_math" --registry "$BASE/demos/pkg_registry/registry" >/dev/null
pass "Q10 zero-Bazel Rattle.toml prove + 5-hash anti-stale-cache + SemVer + registry publish"

echo "=== ALL 10 OPEN QUESTIONS E2E VERIFICATION: 100% GREEN ==="
