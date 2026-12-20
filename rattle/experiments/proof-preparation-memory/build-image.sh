#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pinned bootstrap image recipe with Cargo's two-job cap inside env -i.
set -euo pipefail
source bootstrap/steps.sh
lay_out_image
require_plain_files build/stage2/{antt.shims,rattle.imports}
cp build/stage2/{antt.shims,rattle.imports} "$workspace"
env -i -C ../antt PATH="$PATH" HOME="$HOME" CARGO_BUILD_JOBS=2 \
  ${CARGO_HOME:+"CARGO_HOME=$CARGO_HOME"} ${RUSTUP_HOME:+"RUSTUP_HOME=$RUSTUP_HOME"} \
  RUSTFLAGS="$RUSTFLAGS" RUSTC_WRAPPER="$RUSTC_WRAPPER" \
  cargo rustc --release --offline --target "$musl" --target-dir "$CARGO_TARGET_DIR" \
  --manifest-path "$PWD/$workspace/Cargo.toml" --bin image -- -Lnative=. -Clink-arg=--build-id=sha1
require_same_crates "$workspace/Cargo.lock"
