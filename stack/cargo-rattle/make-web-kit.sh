#!/bin/bash
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

# make-web-kit.sh COMPILER OUT [SOURCES]: makes the compiler package that `cargo rattle extension` needs, in the folder
# OUT: the compiler, the standard library compiled for browsers, and the program that writes WebAssembly modules.
#
# COMPILER has to be of exactly the sources in the checkout SOURCES, which is this one if it isn't named. For the
# compiler of a release that is its tag: `git worktree add ../at-release TAG`. It needs Cargo for AnTT, which takes most
# of the 15 minutes, but no Bazel.
set -euo pipefail

compiler=$(realpath "$1") out=$(realpath -m "$2") sources=$(realpath "${3:-$(dirname "$0")/../..}")
mkdir -p "$(dirname "$out")"
work=$(mktemp -d "$out.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/writer" "$work/library" "$work/kit" "$work/kit/std"
cd "$sources/rattle"
source bootstrap/steps.sh
browser=wasm32-unknown-unknown

echo "The sources that are generated"
[ -x build/cargo/release/antt ] ||
  build_antt antt --config profile.release.lto=false --config profile.release.codegen-units=16
generate_sources

echo "The program that writes modules"
compile "$compiler" "$work/writer" compiler/backend/wasm/dev:wasm_dev
link "$compiler" "$work/writer" wasm_dev

echo "The library for browsers"
TARGET=$browser compile "$compiler" "$work/library" library/std bodies

cp "$compiler" "$work/kit/rattle"
cp "$work/writer/wasm_dev" "$work/kit/"
for crate in $(TARGET=$browser crates library/std); do
  name=$(name "$crate")
  cp "$work/library/$name.interface" "$work/kit/std/$name.rti"
  cp "$work/library/$name.codegen-interface" "$work/kit/std/$name.rtc"
  cp "$work/library/$name.bodies" "$work/kit/std/$name.rtb"
done

# The two programs read each other's files only if they are of the same sources.
echo 'pub fn every() -> u8 { 0 }' > "$work/check.rt"
"$compiler" bodies --target $browser --library-crates core --crate-name check --output "$work/check.rtb" \
  --interface "$work/kit/std/core.rti" --codegen-interface "$work/kit/std/core.rtc" "$work/check.rt"
"$work/kit/wasm_dev" "$work/check.wasm" check::every -- "$work/kit/std/core.rtb" "$work/check.rtb" || {
  echo "error: $compiler is not the compiler of the sources in $sources: name a checkout of its release" >&2
  exit 1
}
chmod -R u+rwX,go+rX "$work/kit"
rm -rf "$out"
mv "$work/kit" "$out"
echo "The web kit is in $out"
