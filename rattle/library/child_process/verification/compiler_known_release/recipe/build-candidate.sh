#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One new candidate; historical failed reference is preserved, never rerun.
set -euo pipefail
PACKAGE=$(cd "$(dirname "$0")" && pwd)
SOURCE_CANDIDATE=$(realpath "$1")
SEED=$(realpath "$2")
PRODUCER_ARCHIVE=$(realpath "$3")
KEPT_OUTPUT=$(realpath -m "$4")
export PACKAGE SOURCE_CANDIDATE SEED PRODUCER_ARCHIVE KEPT_OUTPUT
test ! -e "$KEPT_OUTPUT"
python3 -B "$PACKAGE/reuse.py" source "$SOURCE_CANDIDATE" pristine
test ! -e "$SOURCE_CANDIDATE/rattle/build"
mkdir -p "$KEPT_OUTPUT"
python3 -B "$PACKAGE/measure.py" init "$KEPT_OUTPUT/limits.json"
REUSE="$SOURCE_CANDIDATE/rattle/build/retained-tools"
export REUSE
python3 -B "$PACKAGE/reuse.py" prepare "$PRODUCER_ARCHIVE" "$REUSE"
python3 -B "$PACKAGE/build_receipt.py" start
cp "$PACKAGE/phase-markers.patch" "$PACKAGE/release-kept.patch" "$PACKAGE/known-release.patch" "$PACKAGE/source-manifest.json" "$KEPT_OUTPUT/"

build_arm() (
  local variant=$1 source_root=$2
  python3 -B "$PACKAGE/reuse.py" source "$source_root" pristine
  git -C "$source_root" apply --check "$PACKAGE/phase-markers.patch"
  git -C "$source_root" apply "$PACKAGE/phase-markers.patch"
  test "$variant" = candidate
  git -C "$source_root" apply --check "$PACKAGE/release-kept.patch"
  git -C "$source_root" apply "$PACKAGE/release-kept.patch"
  git -C "$source_root" apply --check "$PACKAGE/known-release.patch"
  git -C "$source_root" apply "$PACKAGE/known-release.patch"
  git -C "$source_root" diff --check
  python3 -B "$PACKAGE/reuse.py" source "$source_root" "$variant"
  cd "$source_root/rattle"
  mkdir -p "build/$variant" build/cargo/release
  install -m755 "$REUSE/generator-antt" build/cargo/release/antt
  source bootstrap/steps.sh
  export ANTT_CACHE_DIR="$PWD/build/generator-cache"
  test "$(type -t antt)" = file
  test "$(realpath "$(command -v antt)")" = "$PWD/build/cargo/release/antt"
  printf '%s  %s\n' 8a3fe5801f0f1fe789be372f0234772fa890cf5e77ebdde23ccecd685c38c465 "$PWD/build/cargo/release/antt" | sha256sum -c
  step() {
    python3 -B "$PACKAGE/measure.py" run --limits "$KEPT_OUTPUT/limits.json" \
      --prefix "$KEPT_OUTPUT/build/$variant/$(name "$3").$4" --timeout 1200 -- \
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
  python3 -B "$PACKAGE/measure.py" run --limits "$KEPT_OUTPUT/limits.json" \
    --prefix "$KEPT_OUTPUT/build/$variant/generated" --timeout 2400 -- \
    bash -c 'set -euo pipefail; source bootstrap/steps.sh; test "$(type -t antt)" = file; test "$(realpath "$(command -v antt)")" = "$PWD/build/cargo/release/antt"; generate_sources; bootstrap/mounts/generate.sh'
  printf '%s  %s\n' 8a3fe5801f0f1fe789be372f0234772fa890cf5e77ebdde23ccecd685c38c465 "$PWD/build/cargo/release/antt" | sha256sum -c
  optimize "$SEED" "build/$variant" -O3 --profile compiler/cli/rattle/profile.txt
  source_step "$SEED" "build/$variant" compiler/antt shims
  step "$SEED" "build/$variant" rattle imports "build/$variant/"*.object
  python3 -B "$PACKAGE/reuse.py" check "$source_root" "$variant" "$REUSE" "$KEPT_OUTPUT/$variant-reuse-before-link.json"
  link "$SEED" "build/$variant" rattle --image "$REUSE/native-image"
  python3 -B "$PACKAGE/reuse.py" check "$source_root" "$variant" "$REUSE" "$KEPT_OUTPUT/$variant-reuse-after-link.json"
  cp "build/$variant/rattle" "$KEPT_OUTPUT/compiler-$variant"
  for path in compiler/backend/abi/tables/listings compiler/proving/logic-hashes compiler/cli/source-hash; do
    mkdir -p "$KEPT_OUTPUT/generated/$variant/$path/src"
    cp "build/$path/src/lib.rt" "$KEPT_OUTPUT/generated/$variant/$path/src/lib.rt"
  done
  "$KEPT_OUTPUT/compiler-$variant" --help > "$KEPT_OUTPUT/$variant-help.txt"
)
build_arm candidate "$SOURCE_CANDIDATE"
cp "$REUSE/native-image" "$REUSE/generator-antt" "$REUSE/producer-build-receipt.json" "$REUSE/original-build-receipt.json" "$REUSE/extraction.json" "$REUSE/reference-workload-receipt.json" "$REUSE/reference-source-manifest.json" "$REUSE/reference-source-stamp.rt" "$KEPT_OUTPUT/"
python3 -B "$PACKAGE/build_receipt.py" finish
