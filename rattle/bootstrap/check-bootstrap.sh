#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

# Checks what ../bootstrap.sh does with its argument, with $JOBS and with the compilers that an earlier run left.
# Its steps are stand-ins here, so this compiles nothing.

set -euo pipefail
cd "$(dirname "$0")/.."
unset JOBS FAIL UNEQUAL FULL

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tree="$work/a tree"
mkdir -p "$tree"/{bazel,bootstrap/mounts} "$work/folder"
touch "$work/text"
cp bootstrap.sh "$tree"
cp bazel/rust.bzl "$tree/bazel"
echo '#!/bin/bash' > "$tree/bootstrap/mounts/generate.sh"
chmod +x "$tree/bootstrap/mounts/generate.sh"

# A compiler is a file with one line, which says where it is from. The file `used` gets the line of the first that
# compiles. FAIL names the folder of the stage that fails, UNEQUAL makes the stages differ, and FULL fills the disk.
cat bootstrap/steps.sh - > "$tree/bootstrap/steps.sh" <<'END'
build_antt() { :; }
generate_sources() { :; }
build_image() { :; }
compile_with_antt() {
  [ "${1%/*}" != "${FAIL:-}" ] || return 7
  echo "from antt" > "$1"
  chmod +x "$1"
}
compile() {
  [ -x "$1" ] || { echo "there is no compiler $1" >&2; return 1; }
  [ -e used ] || cat "$1" > used
  [ "$2" != "${FAIL:-}" ] || return 7
}
compile_with_prover() { compile "$@"; }
optimize() { compile "$@"; }
link() { echo "new${UNEQUAL:+ in $2}" > "$2/$3"; chmod +x "$2/$3"; }
install() {
  [ ! "${FULL:-}" ] || { echo part > "$2"; return 1; }
  command install "$@"
}
END

fail() {
  echo "error: $1" >&2
  cat "$work/log" >&2
  exit 1
}

# start: leaves what a run may have left that failed in stage 4, after an earlier one that didn't.
start() {
  rm -rf "$tree"/{build,used}
  mkdir -p "$tree"/build/stage{1..5}
  echo old > "$tree/build/rattle"
  echo "from stage 1" > "$tree/build/stage1/bootstrap"
  echo "from stage 3" > "$tree/build/stage3/rattle"
  chmod +x "$tree"/build/{rattle,stage1/bootstrap,stage3/rattle}
}

# run STATUS ARGUMENT..: runs the script from outside its folder. It has to end with that status.
run() {
  local status=0
  (cd "$work" && bash "a tree/bootstrap.sh" "${@:2}") > "$work/log" 2>&1 || status=$?
  [ "$status" = "$1" ] || fail "the status is $status and not $1, given: ${*:2}"
}

# holds FILE LINE: the tree's file has to be a compiler with that line, or the file `used`.
holds() {
  [ "$(cat "$tree/$1")" = "$2" ] || fail "$1 doesn't hold \"$2\""
  [ "$1" = used ] || [ -x "$tree/$1" ] || fail "$1 can't be run"
}

# keeps STATUS ARGUMENT..: as `run`, and no file may change.
keeps() {
  start
  rm -rf "$work/before"
  cp -R "$tree" "$work/before"
  run "$@"
  diff --recursive "$work/before" "$tree" >&2 || fail "it changed files, given: ${*:2}"
}

# builds LINE ARGUMENT..: the first compiler used has to have that line, and the last has to be installed.
builds() {
  start
  run 0 "${@:2}"
  holds used "$1"
  holds build/rattle new
  [ ! -e "$tree/build/rattle.new" ] || fail "build/rattle.new is left"
}

for option in -h --help; do
  keeps 0 $option
  grep -q '^Usage: ' "$work/log" || fail "$option prints no usage"
done
keeps 2 "a tree/build/rattle" "a tree/build/rattle"
for argument in missing folder text ''; do keeps 2 "$argument"; done
for jobs in 0 two; do
  JOBS=$jobs keeps 2
  JOBS=$jobs keeps 2 "a tree/build/stage3/rattle"
done

builds "from antt"
builds old "a tree/build/rattle"
builds "from stage 1" "a tree/build/stage1/bootstrap"
builds "from stage 3" "a tree/build/stage3/rattle"

# The old compiler outlives a run that fails in any stage, whose last stages differ, or that can't write the new one.
for stage in 1 2 3 4 5; do
  start
  FAIL=build/stage$stage run 7
  holds build/rattle old
  FAIL=build/stage$stage run 7 "a tree/build/rattle"
  holds build/rattle old
done
start
UNEQUAL=yes run 1
holds build/rattle old
start
FULL=yes run 1
holds build/rattle old

# A stage's compiler outlives such runs too.
start
FAIL=build/stage1 run 7 "a tree/build/stage3/rattle"
FAIL=build/stage2 run 7 "a tree/build/given"
holds build/given "from stage 3"

echo "bootstrap.sh refuses what it can't use, and keeps the old compilers until there is a new one."
