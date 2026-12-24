#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R="${RATTLE:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
S="${RATTLE_STD:-/opt/sg-private/rattle-ffi-total-0300/ledger1/bin}"
deps=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os; do
  name=${spec%%=*}; dep=${spec#*=}
  deps+=("$name=$S/$name.rti${dep:+,$dep}")
done
timeout 45s nice -n 10 "$R" build --unproved --baseline --threads 1 --crate-name emit_lowmem_ptx --library-crates core,os,access,heap,global,alloc,std --output rattle-lowmem-ptx-emit "${deps[@]}" "emit_lowmem_ptx=emit_lowmem_ptx.rt,core,std"
./rattle-lowmem-ptx-emit > lowmem_optimizers_sm75.ptx
sha256sum rattle-lowmem-ptx-emit lowmem_optimizers_sm75.ptx
grep -E '^\.visible \.entry ' lowmem_optimizers_sm75.ptx
wc -l lowmem_optimizers_sm75.ptx
