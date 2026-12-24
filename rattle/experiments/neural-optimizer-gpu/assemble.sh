#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PTXAS:?official NVIDIA assembler}"
mkdir -p out
# sm75 is current hardware; other capability variants remain offline until qualified.
for target in sm_75 sm_61 sm_80 sm_86; do
 for w in 128 256; do
  f="out/$target-$w"
  out/rattle-gpu-opt "$target" "$w" >"$f.ptx"
  test "$(grep -c '^.visible .entry' "$f.ptx")" = 6
  if grep -Eq '\bfma\b|\bmad\.rn\.f32\b|\bapprox\b|\.ftz' "$f.ptx";then echo 'unexpected approximate or contracted FP instruction';exit 1;fi
  "$PTXAS" -arch="$target" -O3 --fmad=false -v "$f.ptx" -o "$f.cubin" 2>"$f.ptxas.log"
 done
done
# Qualify exact transfer manifest, no source/driver copied to test host.
python3 - <<'PY'
from pathlib import Path
import hashlib,json
files={}
for p in sorted(Path('out').glob('*.cubin')):
 b=p.read_bytes();assert b[:4]==b'\x7fELF';files[p.name]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
assert len(files)==8
Path('out/GPU-MANIFEST.json').write_text(json.dumps({'schema':'rattle.fp32.optimizer.native-cubin.v1','files':files},indent=2))
PY
