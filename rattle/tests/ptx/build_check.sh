#!/bin/bash
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

# Compiles the kernels of kernels/ to PTX with `emit_ptx` (the last argument), and checks that it refuses the
# crates of refused/. CI has no GPU, so it doesn't run them: see run.py, which does.
set -euo pipefail

rattle=$(realpath -s "$RATTLE")
here=$(realpath -s "$(dirname "$0")")
library=$here/../../library
emit_ptx=$(realpath -s "${@: -1}")
work=$1
mkdir -p "$work"
cd "$work"

options=(--library-crates core)
"$rattle" interface "${options[@]}" --crate-name core --output core.interface "$library/core/src/lib.rt"
"$rattle" codegen-interface "${options[@]}" --crate-name core --output core.codegen-interface "$library/core/src/lib.rt"
"$rattle" bodies "${options[@]}" --crate-name core --output core.bodies "$library/core/src/lib.rt"
options+=(--interface core.interface --codegen-interface core.codegen-interface)

"$rattle" interface "${options[@]}" --crate-name operations --output operations.interface "$here/operations/lib.rt"
"$rattle" codegen-interface "${options[@]}" --crate-name operations --output operations.codegen-interface \
    "$here/operations/lib.rt"
"$rattle" bodies "${options[@]}" --crate-name operations --output operations.bodies "$here/operations/lib.rt"
"$rattle" bodies "${options[@]}" --interface operations.interface --codegen-interface operations.codegen-interface \
    --crate-name kernels --lossy-casts kernels --output kernels.bodies "$here/kernels/lib.rt"

"$emit_ptx" --crate-name kernels --output kernels.ptx kernels.bodies operations.bodies core.bodies
"$emit_ptx" --crate-name kernels --output again.ptx kernels.bodies operations.bodies core.bodies
cmp kernels.ptx again.ptx

for kernel in vector_add parameters copies lossy_casts of_u8 of_i8 of_u16 of_i16 of_u32 of_i32 of_u64 of_i64 of_f32 \
    of_f64 of_control of_calls of_arrays fields block_sums atomics_u32 atomics_i32 atomics_u64 atomics_i64 \
    atomics_f32 atomics_f64 exchanges_u32 exchanges_i32 exchanges_u64 exchanges_i64 stops; do
    grep -q "^\.visible \.entry $kernel(" kernels.ptx || { echo "no kernel $kernel"; exit 1; }
done
grep -q "add\.rn\.f32" kernels.ptx
grep -q "bar\.sync 0;" kernels.ptx
grep -q "^\.extern \.shared \.align 16 \.b8 rattle_shared\[\];" kernels.ptx

refused() {
    local name=$1 reason=$2
    "$rattle" bodies "${options[@]}" --crate-name "$name" --output "$name.bodies" "$here/refused/$name.rt"
    if "$emit_ptx" --crate-name "$name" --output "$name.ptx" "$name.bodies" core.bodies 2>"$name.err"; then
        echo "$name: emit_ptx accepted it"
        exit 1
    fi
    grep -q "$reason" "$name.err" || { echo "$name:"; cat "$name.err"; exit 1; }
    [[ ! -e $name.ptx ]]
}

refused result "returns a value"
refused recursion "calls itself"
refused foreign "has no body for a GPU"
refused wide "128-bit"
refused nothing "has no kernel"
refused builtin "with types other than its own"
refused win64 "extern \"win64\""
refused twice "two kernels have this name"
refused half "with types other than its own"
refused half_arity "with types other than its own"

# A module with BF16 must opt into Ampere. Refusing it must leave no old PTX behind.
"$rattle" bodies "${options[@]}" --crate-name narrow --output narrow.bodies "$here/kernels/narrow.rt"
narrow=(--crate-name narrow --output narrow.ptx narrow.bodies core.bodies)
cp kernels.ptx narrow.ptx
if "$emit_ptx" "${narrow[@]}" 2>narrow.err; then
    echo "emit_ptx accepted BF16 for sm_70"
    exit 1
fi
grep -q "BF16 requires sm_80" narrow.err
[[ ! -e narrow.ptx ]]
cp kernels.ptx narrow.ptx
if "$emit_ptx" --target sm_60 "${narrow[@]}" 2>target.err; then
    echo "emit_ptx accepted sm_60"
    exit 1
fi
grep -q 'unsupported PTX target' target.err
[[ ! -e narrow.ptx ]]
"$emit_ptx" --target sm_80 "${narrow[@]}"
grep -q '^\.target sm_70$' kernels.ptx
grep -q '^\.target sm_80$' narrow.ptx
grep -Fq "cvt.rn.f16.f32" narrow.ptx
grep -Fq "cvt.f32.f16" narrow.ptx
grep -Fq "cvt.rn.bf16.f32" narrow.ptx

"$emit_ptx" --target sm_90 --crate-name narrow --output hopper.ptx narrow.bodies core.bodies
grep -q '^\.target sm_90$' hopper.ptx
for op in add sub mul fma; do
    grep -Fq "$op.rn.f16 " narrow.ptx
    grep -Fq "$op.rn.bf16 " hopper.ptx
done
# On Ampere, add, sub and mul each use one BF16 fma as well.
[[ $(grep -Fc 'fma.rn.bf16 ' narrow.ptx) == 4 ]]
for module in narrow.ptx hopper.ptx; do
    if sed -n '/^\.visible \.entry native_/,/^}/p' "$module" | grep -F '.f32'; then
        echo "native half arithmetic used f32 in $module"
        exit 1
    fi
done

# NVIDIA Jetson AGX Orin (Ampere sm_87): BF16 expands via fma.rn.bf16 and SM87 builtins emit cleanly.
"$emit_ptx" --target sm_87 --crate-name narrow --output orin.ptx narrow.bodies core.bodies
grep -q '^\.target sm_87$' orin.ptx
[[ $(grep -Fc 'fma.rn.bf16 ' orin.ptx) == 4 ]]
if sed -n '/^\.visible \.entry native_/,/^}/p' orin.ptx | grep -F '.f32'; then
    echo "native half arithmetic used f32 in orin.ptx"
    exit 1
fi

"$rattle" bodies "${options[@]}" --crate-name jetson_sm87 --lossy-casts jetson_sm87 --output jetson_sm87.bodies "$here/kernels/jetson_sm87.rt"
"$emit_ptx" --target sm_87 --crate-name jetson_sm87 --output jetson_sm87.ptx jetson_sm87.bodies core.bodies
grep -q '^\.target sm_87$' jetson_sm87.ptx
for insn in "fma.rn.f32 " "div.rn.f32 " "prmt.b32 " "ld.global.nc.u8 " "ld.global.nc.u16 " "ld.global.nc.u32 " "ld.global.nc.u64 " "ld.global.nc.f32 " "fma.rn.bf16 " "rsqrt.approx.f32 " "ex2.approx.f32 "; do
    grep -Fq "$insn" jetson_sm87.ptx || { echo "missing $insn in jetson_sm87.ptx"; exit 1; }
done

# Orin is an Ampere GPU. Test the actual training kernel, including the packed store.
"$rattle" bodies "${options[@]}" --crate-name jetson --output jetson.bodies \
    "$here/../../examples/jetson/src/lib.rt"
jetson=(--crate-name jetson --output jetson.ptx jetson.bodies core.bodies)
"$emit_ptx" --print target-list | grep -Fxq sm_87
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" "${jetson[@]}"
    grep -Fxq ".target $target" jetson.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson.ptx
done
for target in sm_70 sm_75; do
    cp kernels.ptx jetson.ptx
    if "$emit_ptx" --target "$target" "${jetson[@]}" 2>jetson.err; then
        echo "packed BF16 on $target"
        exit 1
    fi
    grep -Fq 'packed BF16 requires sm_80' jetson.err
    [[ ! -e jetson.ptx ]]
done

"$rattle" bodies "${options[@]}" --crate-name bad_pack --output bad_pack.bodies "$here/refused/bad_pack.rt"
if "$emit_ptx" --target sm_87 --crate-name bad_pack --output bad_pack.ptx bad_pack.bodies core.bodies 2>pack.err; then
    echo 'bad pack signature accepted'
    exit 1
fi
grep -q 'with types other than its own' pack.err
[[ ! -e bad_pack.ptx ]]

"$rattle" bodies "${options[@]}" --crate-name bad_clamp --output bad_clamp.bodies "$here/refused/bad_clamp.rt"
if "$emit_ptx" --target sm_87 --crate-name bad_clamp --output bad_clamp.ptx bad_clamp.bodies core.bodies 2>clamp.err; then
    echo 'bad clamp signature accepted'
    exit 1
fi
grep -q 'with types other than its own' clamp.err
[[ ! -e bad_clamp.ptx ]]

# Recurrent looped-transformer LoopGain kernels (hardware NaN-sanitizing clamp + packed bf16x2 + monotonic hinge).
"$rattle" bodies "${options[@]}" --crate-name jetson_loopgain --output jetson_loopgain.bodies \
    "$here/../../examples/jetson_loopgain/src/lib.rt"
loopgain=(--crate-name jetson_loopgain --output jetson_loopgain.ptx jetson_loopgain.bodies core.bodies)
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" "${loopgain[@]}"
    grep -Fxq ".target $target" jetson_loopgain.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson_loopgain.ptx
    grep -Fq 'max.f32 ' jetson_loopgain.ptx
    grep -Fq 'min.f32 ' jetson_loopgain.ptx
    if [[ "$target" == sm_87 ]]; then
        cmp "$here/../../examples/jetson_loopgain/sm_87.ptx" jetson_loopgain.ptx
    fi
done
for target in sm_70 sm_75; do
    cp kernels.ptx jetson_loopgain.ptx
    if "$emit_ptx" --target "$target" "${loopgain[@]}" 2>loopgain.err; then
        echo "jetson_loopgain packed BF16 on $target"
        exit 1
    fi
    grep -Fq 'BF16 requires sm_80' loopgain.err
    [[ ! -e jetson_loopgain.ptx ]]
done

# Recurrent loop-gate math and anti-loop-collapse builtins (sm_75+ tanh/sigmoid/loop_gate/log-barrier).
"$rattle" bodies "${options[@]}" --crate-name loopgate_sm75 --output loopgate_sm75.bodies "$here/kernels/loopgate_sm75.rt"
for target in sm_75 sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name loopgate_sm75 --output loopgate_probe.ptx loopgate_sm75.bodies core.bodies
    grep -Fxq ".target $target" loopgate_probe.ptx
    grep -Fq 'tanh.approx.f32 ' loopgate_probe.ptx
done
cp kernels.ptx loopgate_probe.ptx
if "$emit_ptx" --target sm_70 --crate-name loopgate_sm75 --output loopgate_probe.ptx loopgate_sm75.bodies core.bodies 2>loopgate_sm70.err; then
    echo 'tanh.approx.f32 accepted on sm_70'
    exit 1
fi
grep -Fq 'tanh.approx.f32 requires sm_75 or newer' loopgate_sm70.err
[[ ! -e loopgate_probe.ptx ]]

for bad in bad_loop_gate bad_tanh; do
    "$rattle" bodies "${options[@]}" --crate-name "$bad" --output "${bad}.bodies" "$here/refused/${bad}.rt"
    if "$emit_ptx" --target sm_87 --crate-name "$bad" --output "${bad}.ptx" "${bad}.bodies" core.bodies 2>"${bad}.err"; then
        echo "$bad signature accepted"
        exit 1
    fi
    grep -q 'with types other than its own' "${bad}.err"
    [[ ! -e "${bad}.ptx" ]]
done

"$rattle" bodies "${options[@]}" --crate-name jetson_loopgate_math --output jetson_loopgate_math.bodies \
    "$here/../../examples/jetson_loopgate_math/src/lib.rt"
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name jetson_loopgate_math --output jetson_loopgate_math.ptx jetson_loopgate_math.bodies core.bodies
    grep -Fxq ".target $target" jetson_loopgate_math.ptx
    grep -Fq 'tanh.approx.f32 ' jetson_loopgate_math.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson_loopgate_math.ptx
    if [[ "$target" == sm_87 ]]; then
        cmp "$here/../../examples/jetson_loopgate_math/sm_87.ptx" jetson_loopgate_math.ptx
    fi
done

"$rattle" bodies "${options[@]}" --crate-name jetson_loopgate_math_sm75 --output jetson_loopgate_math_sm75.bodies \
    "$here/../../examples/jetson_loopgate_math/src/sm75.rt"
"$emit_ptx" --target sm_75 --crate-name jetson_loopgate_math_sm75 --output jetson_loopgate_math_sm75.ptx jetson_loopgate_math_sm75.bodies core.bodies
cmp "$here/../../examples/jetson_loopgate_math/sm_75.ptx" jetson_loopgate_math_sm75.ptx
