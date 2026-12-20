#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One marker-only diagnostic compiler, given the exact durable previous native image.
set -euo pipefail
PACKAGE=$(cd "$(dirname "$0")" && pwd)
SOURCE=$(realpath "$1")
SEED=$(realpath "$2")
PREVIOUS_ARCHIVE=$(realpath "$3")
PHASE_OUTPUT=$(realpath -m "$4")
export PACKAGE SOURCE SEED PREVIOUS_ARCHIVE PHASE_OUTPUT
test "$(git -C "$SOURCE" rev-parse HEAD)" = 4dc633f9d4988f1ef8232f0f9603259134395325
test -z "$(git -C "$SOURCE" status --porcelain --untracked-files=all)"
test ! -e "$SOURCE/rattle/build"
test ! -e "$PHASE_OUTPUT"
mkdir -p "$PHASE_OUTPUT"
printf '%s  %s\n' 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a "$SEED" | sha256sum -c
printf '%s  %s\n' 5b7c41beb0965e81dc5f8aaf4a23d70dec2e39a506f9ba813bd04cf7065352a0 "$PACKAGE/phase-sources.json" | sha256sum -c
printf '%s  %s\n' ac157b8daf03f3a6e417f6ad140b9132d730d1e30aa9b3182efbff1f591ed93e "$PACKAGE/phase-markers.patch" | sha256sum -c
cp "$PACKAGE/phase-markers.patch" "$PACKAGE/phase-sources.json" "$PHASE_OUTPUT/"
python3 "$PACKAGE/measure.py" init "$PHASE_OUTPUT/limits.json"
python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
s=Path(os.environ['SOURCE']);p=Path(os.environ['PACKAGE'])
m=json.loads((p/'phase-sources.json').read_text())
for name,row in m['files'].items():
    assert hashlib.sha256((s/name).read_bytes()).hexdigest()==row['before_sha256'],name
PY
git -C "$SOURCE" apply --check "$PACKAGE/phase-markers.patch"
git -C "$SOURCE" apply "$PACKAGE/phase-markers.patch"
git -C "$SOURCE" diff --check
python3 - <<'PY'
import hashlib,json,os,subprocess
from pathlib import Path
s=Path(os.environ['SOURCE']);p=Path(os.environ['PACKAGE'])
m=json.loads((p/'phase-sources.json').read_text())
assert subprocess.check_output(['git','-C',str(s),'diff','--name-only'],text=True).splitlines()==sorted(m['files'])
for name,row in m['files'].items():
    assert hashlib.sha256((s/name).read_bytes()).hexdigest()==row['after_sha256'],name
PY
cd "$SOURCE/rattle"
source bootstrap/steps.sh
export ANTT_CACHE_DIR="$PWD/build/phase-generator-cache"
export CARGO_BUILD_JOBS=2
REUSE="$PWD/build/phase-reuse"
export REUSE
python3 "$PACKAGE/reuse.py" prepare "$PREVIOUS_ARCHIVE" "$REUSE"
mkdir -p build/diagnostic

step() {
  python3 "$PACKAGE/measure.py" run --limits "$PHASE_OUTPUT/limits.json" \
    --prefix "$PHASE_OUTPUT/build/diagnostic/$(name "$3").$4" --timeout 1200 -- \
    "$1" "$4" --threads 2 --library-crates core,os,access,heap,global,alloc,std \
    --crate-name "$(name "$3")" --output "$2/$(name "$3").$4" "${@:5}"
}
compile() {
  local crate
  for crate in $(crates "$3"); do
    source_step "$1" "$2" "$crate" "${4:-object}"
    source_step "$1" "$2" "$crate" interface
    source_step "$1" "$2" "$crate" codegen-interface
  done
}
optimize() {
  local crate
  compile "$1" "$2" compiler/cli/rattle bodies
  for crate in $(crates compiler/cli/rattle); do
    optimize_crate "$1" "$2" "$crate" "${@:3}"
  done
}
measure_common() {
  local label=$1
  shift
  python3 "$PACKAGE/measure.py" run --limits "$PHASE_OUTPUT/limits.json" \
    --prefix "$PHASE_OUTPUT/build/common/$label" --timeout 2400 -- "$@"
}
measure_common antt bash -c 'set -euo pipefail; source bootstrap/steps.sh; build_antt --config profile.release.lto=false --config profile.release.codegen-units=16'
GENERATOR_SHA=$(sha256sum build/cargo/release/antt | cut -d ' ' -f 1)
export GENERATOR_SHA
measure_common generated bash -c 'set -euo pipefail; source bootstrap/steps.sh; generate_sources; bootstrap/mounts/generate.sh'
optimize "$SEED" build/diagnostic -O3 --profile compiler/cli/rattle/profile.txt
source_step "$SEED" build/diagnostic compiler/antt shims
step "$SEED" build/diagnostic rattle imports build/diagnostic/*.object
python3 "$PACKAGE/reuse.py" check "$SOURCE" "$REUSE" "$PHASE_OUTPUT/reuse-before-link.json"
link "$SEED" build/diagnostic rattle --image "$REUSE/native-image"
python3 "$PACKAGE/reuse.py" check "$SOURCE" "$REUSE" "$PHASE_OUTPUT/reuse-after-link.json"
cp build/diagnostic/rattle "$PHASE_OUTPUT/compiler-diagnostic"
cp "$REUSE/native-image" "$PHASE_OUTPUT/native-image"
cp build/cargo/release/antt "$PHASE_OUTPUT/generator-antt"
cp "$REUSE/original-build-receipt.json" "$PHASE_OUTPUT/original-build-receipt.json"
for path in compiler/backend/abi/tables/listings compiler/proving/logic-hashes compiler/cli/source-hash; do
  mkdir -p "$PHASE_OUTPUT/generated/$path/src"
  cp "build/$path/src/lib.rt" "$PHASE_OUTPUT/generated/$path/src/lib.rt"
done
"$PHASE_OUTPUT/compiler-diagnostic" --help > "$PHASE_OUTPUT/diagnostic-help.txt"
python3 - <<'PY'
import hashlib,json,os,subprocess
from pathlib import Path
o=Path(os.environ['PHASE_OUTPUT']);s=Path(os.environ['SOURCE']);p=Path(os.environ['PACKAGE'])
def sha(x):
    h=hashlib.sha256()
    with Path(x).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
m=json.loads((p/'phase-sources.json').read_text())
assert subprocess.check_output(['git','-C',str(s),'rev-parse','HEAD'],text=True).strip()==m['source_parent']
assert subprocess.check_output(['git','-C',str(s),'status','--porcelain','--untracked-files=all'],text=True)==''.join(' M '+x+'\n' for x in sorted(m['files']))
for name,row in m['files'].items():assert sha(s/name)==row['after_sha256'],name
assert sha(o/'native-image')=='9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01'
assert sha(o/'generator-antt')==os.environ['GENERATOR_SHA']
assert sha(os.environ['SEED'])=='31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
assert sha(os.environ['PREVIOUS_ARCHIVE'])=='1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3'
assert json.loads((o/'reuse-before-link.json').read_text())==json.loads((o/'reuse-after-link.json').read_text())
j={'status':'built_not_yet_proof_validated','source_parent':m['source_parent'],
   'compiler_build':'one marker-only baseline compiler, same pinned seed/O3/profile, byte-bound reused native image',
   'compiler_native_correctness_proved':False,'logic_checker_source_changed':False,'native_boundary_bytes_equal':True,
   'seed_sha256':sha(os.environ['SEED']),'patch_sha256':sha(p/'phase-markers.patch'),
   'diagnostic_sha256':sha(o/'compiler-diagnostic'),'native_image_sha256':sha(o/'native-image'),
   'generator_antt_sha256':sha(o/'generator-antt'),'profile_sha256':sha(s/'rattle/compiler/cli/rattle/profile.txt'),
   'previous_archive_sha256':sha(os.environ['PREVIOUS_ARCHIVE']),
   'reuse_before_sha256':sha(o/'reuse-before-link.json'),'reuse_after_sha256':sha(o/'reuse-after-link.json'),
   'source_changes':m['files'],'script_hashes':{x.name:sha(x) for x in p.iterdir() if x.is_file()}}
(o/'build-receipt.json').write_text(json.dumps(j,indent=2)+'\n')
print(json.dumps(j,indent=2))
PY
