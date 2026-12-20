#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
D=$PWD
SEED=$(realpath "${1:?verified seed required}")
REPO=$(realpath "${2:?repository root required}")
printf '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a  %s\n' "$SEED" | sha256sum -c -
cd "$REPO/rattle"
source bootstrap/steps.sh
export PATH="$D/antt-target/debug:$PATH"
export ANTT_CACHE_DIR="$D/antt-cache"
export HOME="$D/home"
export RUSTUP_HOME="${RUSTUP_HOME:-/home/runner/.rustup}"
export CARGO_HOME="${CARGO_HOME:-/home/runner/.cargo}"
export TMPDIR="$D/tmp"
mkdir -p "$HOME" "$TMPDIR" build/legacy-route-pilot
test -x "$D/antt-target/debug/antt"
# Pilot-only entry affordance: permit the standalone Link subcommand to carry
# the flag through the same steps::link_inputs called by a clean Build.
# This overlay is not part of the proposed 3-file production patch.
python3 - <<'PILOT_PY'
from pathlib import Path
p=Path("compiler/cli/src/arguments.rt")
s=p.read_text()
a="!matches!(arguments.step, Step::Build)"
b="!matches!(arguments.step, Step::Build | Step::Link)"
if b not in s:
    old="arguments.legacy_memory && ("+a
    assert s.count(old)==1
    s=s.replace(old,"arguments.legacy_memory && ("+b)
flag="&& !matches!(self.step, Step::Build | Step::Object | Step::Verdict)"
extra=flag+'\n            && !(matches!(self.step, Step::Link) && matches!(self.level, Some(Level::Baseline)) && self.fuel.is_none())'
if extra not in s:
    assert s.count(flag)==1
    s=s.replace(flag,extra)
p.write_text(s)
p=Path("library/core/src/lib.rt")
s=p.read_text()
if "pub use intrinsics::compare_bytes;" not in s:
    p.write_text(s+"\npub use intrinsics::compare_bytes;\n")
PILOT_PY
generate_sources
bootstrap/mounts/generate.sh
out=build/legacy-route-pilot
# One crate at a time. Stage-1, baseline CPU target only, no full rebuild or proof claim.
for crate in $(crates compiler/cli/bootstrap); do
  echo "object and interfaces: $crate"
  source_step "$SEED" "$out" "$crate" interface 
  source_step "$SEED" "$out" "$crate" codegen-interface
  source_step "$SEED" "$out" "$crate" object
done
link "$SEED" "$out" bootstrap
sha256sum "$out/bootstrap"
RT=$(realpath "$out/bootstrap")
# Objects encode the exact compiler version. Build this entire runtime/fixture
# closure with the same binary that will link both benchmark candidates.
out=build/legacy-route-stage2-fixture
mkdir -p "$out"
for crate in $(crates library/std); do
  echo "candidate-version runtime interfaces and object: $crate"
  source_step "$RT" "$out" "$crate" interface
  source_step "$RT" "$out" "$crate" codegen-interface
  source_step "$RT" "$out" "$crate" object
done
step "$RT" "$out" fixture object --baseline \
  --interface "$out/core.interface" --codegen-interface "$out/core.codegen-interface" \
  --interface "$out/std.interface" --codegen-interface "$out/std.codegen-interface" \
  "$D/fixture.rt"
objs=()
for n in core os access global heap alloc std fixture; do
  objs+=("$PWD/$out/$n.object")
done
cd "$D"
for mode in stock legacy; do
  args=()
  [[ $mode == stock ]] || args+=(--experimental-legacy-memory)
  "$RT" link --baseline --unproved --threads 1 --crate-name fixture --output "$mode" "${args[@]}" "${objs[@]}"
done
python3 test.py --require-routed
