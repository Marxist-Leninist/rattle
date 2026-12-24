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
timeout 45s nice -n 10 "$R" build --unproved --baseline --threads 1 --crate-name emit_multitarget_ptx --library-crates core,os,access,heap,global,alloc,std --output rattle-multitarget-ptx-emit "${deps[@]}" "emit_multitarget_ptx=emit_multitarget_ptx.rt,core,std"
./rattle-multitarget-ptx-emit > all_modules.raw
python3 - <<'PY'
import pathlib, hashlib, json
raw = pathlib.Path("all_modules.raw").read_text()
parts = raw.split("@@@MODULE:")
manifest = {}
for p in parts[1:]:
    tag, body = p.split("@@@\n", 1)
    out = pathlib.Path(f"{tag}.ptx")
    out.write_text(body)
    manifest[tag] = {"file": out.name, "bytes": len(body.encode()), "sha256": hashlib.sha256(body.encode()).hexdigest()}
pathlib.Path("PTX-VARIANTS-MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY
