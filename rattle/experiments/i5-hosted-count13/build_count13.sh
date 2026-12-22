#!/usr/bin/env bash
# Opt-in unproved hosted shared object. Run only in an isolated build environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ccrt=$(realpath "${RATTLE_CC:?set RATTLE_CC to newly built patched compiler}")
tree=$(realpath "${RATTLE_TREE:?set RATTLE_TREE to patched pinned checkout}")
d=$(mktemp -d)
echo "output=$d"
cd "$d"
cp "$here/count13.rt" "$here/count_guards.rt" .
for kind in interface codegen-interface; do
  "$ccrt" "$kind" --threads 1 --library-crates core,os,access,heap,global,alloc,std --crate-name core --output "$d/core.$kind" "$tree/rattle/library/core/src/lib.rt"
done
"$ccrt" object --threads 1 --library-crates core,os,access,heap,global,alloc,std --crate-name core --output "$d/core.object" --baseline --experimental-legacy-memory "$tree/rattle/library/core/src/lib.rt"
"$ccrt" object --threads 1 --library-crates core --crate-name count13 --output count13.object --baseline --experimental-legacy-memory --interface "$d/core.interface" --codegen-interface "$d/core.codegen-interface" count13.rt
"$ccrt" imports --crate-name count13 --output count13-imports.o "$d/core.object" count13.object
cc -shared -Wl,-z,nodelete count13-imports.o -pthread -o count13-image.so
"$ccrt" link --baseline --experimental-legacy-memory --unproved --threads 1 --crate-name count13 --output libcount13.so --image count13-image.so "$d/core.object" count13.object
python3 -B "$here/gate_shared.py" libcount13.so "$tree/experiments/boros/isa_gate.py" > gate.json
cat gate.json
cp "$here/synthetic.py" "$d/synthetic.py"
timeout 30 python3 -B synthetic.py
sha256sum libcount13.so count13.rt count_guards.rt
