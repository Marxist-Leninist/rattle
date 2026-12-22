#!/usr/bin/env bash
# Bit-for-bit cross-language interoperability test between:
#   - Pure-Rust `rcmp` (Cargo release binary)
#   - Native Rattle `rattle-rcmp` (compiled with Rattle -O3 --whole-program)
#   - Optional `--legacy-memory` Rattle binary (for non-AVX2 CPUs like i5-3330)
#
# Verifies for every mode (store, lzrc, bwt, cm, auto) across multiple test payloads:
#   1. Rust compress -> Rattle decompress == exact SHA-256 original
#   2. Rattle compress -> Rust decompress == exact SHA-256 original
#   3. Rattle compress -> Rattle decompress == exact SHA-256 original
#   4. Rust compressed `.rcmp` bytes == Rattle compressed `.rcmp` bytes (BIT-EXACT WIRE PARITY!)
#   5. Corrupted payload & corrupted header CRC rejected by BOTH decoders (non-zero exit)

set -euo pipefail

RUST_BIN="${1:?Usage: verify_interop.sh <rust-rcmp-bin> <rattle-rcmp-bin> [rattle-legacy-bin]}"
RATTLE_BIN="${2:?Usage: verify_interop.sh <rust-rcmp-bin> <rattle-rcmp-bin> [rattle-legacy-bin]}"
LEGACY_BIN="${3:-}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Generate diverse edge-case + multi-domain test payloads
: > "$TMP/empty.bin"
printf 'A' > "$TMP/one_byte.bin"
python3 - <<PY > "$TMP/repetitive.bin"
import sys
sys.stdout.buffer.write(b"Rattle verified compression RCMP v1!\n" * 1500)
PY
python3 - <<PY > "$TMP/structured.bin"
import sys, json
rows = [{"id": i, "model": f"rcmp_mode_{i%4}", "ratio": round(4.5 + (i%17)*0.1, 2), "ok": (i%2==0)} for i in range(400)]
sys.stdout.buffer.write(json.dumps(rows, indent=2).encode())
PY
python3 - <<PY > "$TMP/binary_pseudo.bin"
import sys
# Deterministic mixed binary (repeating x86-like patterns + LCG noise)
x = 0x123456789ABCDEF0
out = bytearray()
for i in range(4096):
    if i % 8 < 5:
        out.extend(b"\x48\x89\xe5\x48\x83\xec\x20\x00")
    else:
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.extend(x.to_bytes(8, "little"))
sys.stdout.buffer.write(out)
PY

check_pair() {
    local rbin="$1"
    local label="$2"
    local cases=("empty.bin" "one_byte.bin" "repetitive.bin" "structured.bin" "binary_pseudo.bin")
    local modes=("store" "lzrc" "bwt" "cm" "auto")

    for fn in "${cases[@]}"; do
        local src="$TMP/$fn"
        local orig_sha
        orig_sha="$(sha256sum "$src" | awk '{print $1}')"
        for mode in "${modes[@]}"; do
            "$RUST_BIN" c "$mode" < "$src" > "$TMP/rust.rcmp"
            "$rbin" c "$mode" < "$src" > "$TMP/rattle.rcmp"

            # 1. Exact bit-for-bit wire parity of compressed archives!
            local rs_sha rt_sha
            rs_sha="$(sha256sum "$TMP/rust.rcmp" | awk '{print $1}')"
            rt_sha="$(sha256sum "$TMP/rattle.rcmp" | awk '{print $1}')"
            if [[ "$rs_sha" != "$rt_sha" ]]; then
                echo "FAIL [$label] wire-parity mismatch on $fn mode=$mode (rust=$rs_sha vs rattle=$rt_sha)" >&2
                exit 1
            fi

            # 2. Rust -> Rattle decode
            "$rbin" d < "$TMP/rust.rcmp" > "$TMP/dec_rt.bin"
            local dec_rt_sha
            dec_rt_sha="$(sha256sum "$TMP/dec_rt.bin" | awk '{print $1}')"
            if [[ "$dec_rt_sha" != "$orig_sha" ]]; then
                echo "FAIL [$label] Rust->Rattle decode mismatch on $fn mode=$mode" >&2
                exit 1
            fi

            # 3. Rattle -> Rust decode
            "$RUST_BIN" d < "$TMP/rattle.rcmp" > "$TMP/dec_rs.bin"
            local dec_rs_sha
            dec_rs_sha="$(sha256sum "$TMP/dec_rs.bin" | awk '{print $1}')"
            if [[ "$dec_rs_sha" != "$orig_sha" ]]; then
                echo "FAIL [$label] Rattle->Rust decode mismatch on $fn mode=$mode" >&2
                exit 1
            fi
        done
    done

    # 4. Corruption detection check (payload flip + header CRC flip) on both decoders
    for mode in store lzrc bwt cm; do
        "$rbin" c "$mode" < "$TMP/structured.bin" > "$TMP/good.rcmp"
        python3 - "$TMP/good.rcmp" "$TMP/bad_crc.rcmp" "$TMP/bad_pay.rcmp" <<'PY'
import pathlib, sys
b = bytearray(pathlib.Path(sys.argv[1]).read_bytes())
b1 = bytearray(b); b1[14] ^= 0x01
pathlib.Path(sys.argv[2]).write_bytes(b1)
b2 = bytearray(b); mid = 18 + (len(b) - 18) // 2; b2[mid] ^= 0x55
pathlib.Path(sys.argv[3]).write_bytes(b2)
PY
        if "$rbin" d < "$TMP/bad_crc.rcmp" > /dev/null 2>&1; then
            echo "FAIL [$label] Rattle accepted corrupted CRC for mode=$mode" >&2
            exit 1
        fi
        if "$RUST_BIN" d < "$TMP/bad_crc.rcmp" > /dev/null 2>&1; then
            echo "FAIL [$label] Rust accepted corrupted CRC for mode=$mode" >&2
            exit 1
        fi
        if "$rbin" d < "$TMP/bad_pay.rcmp" > /dev/null 2>&1; then
            echo "FAIL [$label] Rattle accepted corrupted payload for mode=$mode" >&2
            exit 1
        fi
        if "$RUST_BIN" d < "$TMP/bad_pay.rcmp" > /dev/null 2>&1; then
            echo "FAIL [$label] Rust accepted corrupted payload for mode=$mode" >&2
            exit 1
        fi
    done

    echo "PASS [$label]: 25/25 bit-exact wire-parity + cross-decode + 16/16 corruption checks OK"
}

check_pair "$RATTLE_BIN" "rattle-rcmp (-O3 --whole-program)"
if [[ -n "$LEGACY_BIN" ]]; then
    check_pair "$LEGACY_BIN" "rattle-rcmp-legacy (--experimental-legacy-memory)"
fi
