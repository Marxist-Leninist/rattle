#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?}";: "${RATTLE_CODEGEN_CORE:?}"
c="$RATTLE_COMPILER"; base="$RATTLE_CODEGEN_CORE"
build(){
 local name="$1" root="$2" out="$3"
 "$c" object --baseline --threads 1 --crate-name "$name" --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output "$name.rto" "$root"
 "$c" imports --crate-name "$name" --output "$name.imports.o" "$base/core.rto" "$name.rto"
 cc -shared -Wl,-z,nodelete "$name.imports.o" -pthread -o "$name.image.so"
 "$c" link --unproved --crate-name "$name" --output "$out" --image "$name.image.so" "$base/core.rto" "$name.rto"
}
build pair_export pair_export.rt librattle_bitloop.so
build emit_sse2_ffi emit_sse2_ffi.rt emitter.so
cc -O2 -march=x86-64 emit_driver.c -ldl -o emit_driver
./emit_driver > emitted_sse2.S
cc -shared -Wl,-z,noexecstack -fPIC -march=x86-64 emitted_sse2.S -o libsign_sse2.so
objdump -d --no-show-raw-insn libsign_sse2.so > sse2-disassembly.txt
objdump -d --no-show-raw-insn librattle_bitloop.so > bitloop-disassembly.txt
