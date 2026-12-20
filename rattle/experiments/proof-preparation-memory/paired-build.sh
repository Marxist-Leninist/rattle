#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Matched engineering builds, not a bootstrap fixed point or compiler proof.
set -euo pipefail
PACKAGE=$(cd "$(dirname "$0")" && pwd)
SOURCE=$(realpath "$1")
SEED=$(realpath "$2")
AB_OUTPUT=$(realpath -m "$3")
export PACKAGE SOURCE SEED AB_OUTPUT
test "$(git -C "$SOURCE" rev-parse HEAD)" = 4dc633f9d4988f1ef8232f0f9603259134395325
test -z "$(git -C "$SOURCE" status --porcelain --untracked-files=no)"
test ! -e "$SOURCE/rattle/build"
test ! -e "$AB_OUTPUT"
mkdir -p "$AB_OUTPUT"
printf '%s  %s\n' 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a "$SEED" | sha256sum -c
printf '%s  %s\n' e3bf1ec5c94e96b9e1fad17749e76ed6e115864783b16829c6b254dad132ca2a "$SOURCE/rattle/compiler/proving/prover/src/theorem.rt" | sha256sum -c
cp "$PACKAGE/early-release.patch" "$AB_OUTPUT/early-release.patch"
python3 "$PACKAGE/measure.py" init "$AB_OUTPUT/limits.json"
cd "$SOURCE/rattle"
source bootstrap/steps.sh
export ANTT_CACHE_DIR="$PWD/build/memory-ab/generator-cache"
export CARGO_BUILD_JOBS=2
mkdir -p build/stage2 build/memory-ab/candidate

# Serialize crate jobs, with the same explicit internal thread count in both arms.
step() {
  python3 "$PACKAGE/measure.py" run --limits "$AB_OUTPUT/limits.json" \
    --prefix "$AB_OUTPUT/build/$AB_VARIANT/$(name "$3").$4" --timeout 1200 -- \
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
  python3 "$PACKAGE/measure.py" run --limits "$AB_OUTPUT/limits.json" \
    --prefix "$AB_OUTPUT/build/common/$label" --timeout 2400 -- "$@"
}
snapshot_generated() {
  local label=$1 path
  for path in compiler/backend/abi/tables/listings compiler/proving/logic-hashes compiler/cli/source-hash; do
    mkdir -p "$AB_OUTPUT/generated/$label/$path/src"
    cp "build/$path/src/lib.rt" "$AB_OUTPUT/generated/$label/$path/src/lib.rt"
  done
}

measure_common antt bash -c 'set -euo pipefail; source bootstrap/steps.sh; build_antt --config profile.release.lto=false --config profile.release.codegen-units=16'
measure_common generated bash -c 'set -euo pipefail; source bootstrap/steps.sh; generate_sources; bootstrap/mounts/generate.sh'
snapshot_generated baseline
AB_VARIANT=baseline
export AB_VARIANT
optimize "$SEED" build/stage2 -O3 --profile compiler/cli/rattle/profile.txt
source_step "$SEED" build/stage2 compiler/antt shims
step "$SEED" build/stage2 rattle imports build/stage2/*.object
measure_common native-image bash "$PACKAGE/build-image.sh"
link "$SEED" build/stage2 rattle --image "$image"
cp build/stage2/rattle "$AB_OUTPUT/compiler-baseline"
cp "$image" "$AB_OUTPUT/native-image"

git -C "$SOURCE" apply --check "$PACKAGE/early-release.patch"
git -C "$SOURCE" apply "$PACKAGE/early-release.patch"
printf '%s  %s\n' ddd42eb4568e32f0f8cb478331738cfaa6773ef2bbb0cdb82bfc2620a0564489 compiler/proving/prover/src/theorem.rt | sha256sum -c
test "$(git -C "$SOURCE" diff --name-only)" = rattle/compiler/proving/prover/src/theorem.rt
git -C "$SOURCE" diff --check
measure_common candidate-generated bash -c 'set -euo pipefail; source bootstrap/steps.sh; generate_sources'
snapshot_generated candidate
AB_VARIANT=candidate
export AB_VARIANT
optimize "$SEED" build/memory-ab/candidate -O3 --profile compiler/cli/rattle/profile.txt
source_step "$SEED" build/memory-ab/candidate compiler/antt shims
step "$SEED" build/memory-ab/candidate rattle imports build/memory-ab/candidate/*.object

# A changed native boundary must not silently borrow the common native image.
cmp build/stage2/antt.shims build/memory-ab/candidate/antt.shims
cmp build/stage2/rattle.imports build/memory-ab/candidate/rattle.imports
cmp "$AB_OUTPUT/generated/baseline/compiler/backend/abi/tables/listings/src/lib.rt" "$AB_OUTPUT/generated/candidate/compiler/backend/abi/tables/listings/src/lib.rt"
cmp "$AB_OUTPUT/generated/baseline/compiler/proving/logic-hashes/src/lib.rt" "$AB_OUTPUT/generated/candidate/compiler/proving/logic-hashes/src/lib.rt"
cmp "$image" "$AB_OUTPUT/native-image"
link "$SEED" build/memory-ab/candidate rattle --image "$image"
cp build/memory-ab/candidate/rattle "$AB_OUTPUT/compiler-candidate"
"$AB_OUTPUT/compiler-baseline" --help > "$AB_OUTPUT/baseline-help.txt"
"$AB_OUTPUT/compiler-candidate" --help > "$AB_OUTPUT/candidate-help.txt"
python3 - <<'PY'
import hashlib,json,os,subprocess
from pathlib import Path
o=Path(os.environ['AB_OUTPUT']); s=Path(os.environ['SOURCE']); p=Path(os.environ['PACKAGE'])
def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
j={'status':'built_not_yet_proof_validated','source_parent':subprocess.check_output(['git','-C',str(s),'rev-parse','HEAD'],text=True).strip(),
   'compiler_build':'both arms compiled directly by the same seed, O3, same profile; no self-hosted fixed-point comparison',
   'compiler_native_correctness_proved':False,'logic_checker_source_changed':False,'native_boundary_bytes_equal':True,
   'seed_sha256':sha(os.environ['SEED']),'patch_sha256':sha(p/'early-release.patch'),
   'baseline_sha256':sha(o/'compiler-baseline'),'candidate_sha256':sha(o/'compiler-candidate'),
   'native_image_sha256':sha(o/'native-image'),'profile_sha256':sha(s/'rattle/compiler/cli/rattle/profile.txt'),
   'antt_shims_sha256':sha(s/'rattle/build/stage2/antt.shims'),'rattle_imports_sha256':sha(s/'rattle/build/stage2/rattle.imports'),
   'theorem_source_before_sha256':'e3bf1ec5c94e96b9e1fad17749e76ed6e115864783b16829c6b254dad132ca2a',
   'theorem_source_after_sha256':sha(s/'rattle/compiler/proving/prover/src/theorem.rt'),
   'script_hashes':{x.name:sha(x) for x in p.iterdir() if x.is_file()}}
(o/'build-receipt.json').write_text(json.dumps(j,indent=2)+'\n')
print(json.dumps(j,indent=2))
PY
