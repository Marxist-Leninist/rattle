#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs the candidate Boros programs that i5-native.sh wrote, on the older machine itself.
#
#   bash run-on-i5.sh BUNDLE_DIR
#
# BUNDLE_DIR holds SHA256SUMS, isa_gate.py, i5/ and avx2/ exactly as i5-native.sh left them.
# It needs no compiler and makes no network requests. Each program runs once, at low priority.
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: bash run-on-i5.sh BUNDLE_DIR" >&2; exit 2; }
cd "$1"
[[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] || { echo "x86-64 Linux only." >&2; exit 2; }
model=$(grep -m1 'model name' /proc/cpuinfo | cut -d : -f 2- | xargs)
if grep -qw avx2 /proc/cpuinfo; then
  echo "This host ($model) has AVX2, so a pass here says nothing about an older processor." >&2
  exit 2
fi
grep -qw popcnt /proc/cpuinfo || { echo "This host lacks POPCNT, which the candidate set uses." >&2; exit 2; }
echo "host: $model; flags of interest:" $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -xE 'avx|avx2|fma|bmi1|bmi2|abm|movbe|sse4_2|popcnt' | xargs)

grep -E ' (i5|avx2)/' SHA256SUMS | sha256sum --check --quiet
echo "bytes match the build host's SHA256SUMS"
python3 -B isa_gate.py i5/workflow i5/products i5/compat i5/bits

run() {
  local code=0
  nice -n 19 env -i PATH=/usr/bin:/bin timeout 60 "$1" > "$2" 2> /dev/null || code=$?
  echo "$code"
}
mkdir -p native
for program in workflow products compat bits; do
  code=$(run "i5/$program" "native/$program.stdout")
  [[ $code == 0 ]] || { echo "i5/$program exited $code on $model" >&2; exit 1; }
  cmp "native/$program.stdout" "i5/$program.stdout"
  echo "i5/$program: exit 0, output identical to the build host's"
done
cat native/compat.stdout native/bits.stdout

# Control. The same source from the stock lane holds AVX2, LZCNT and TZCNT. A program that reaches an
# AVX2 instruction dies of an illegal instruction (132 here). One that only reaches LZCNT or TZCNT
# keeps running with wrong counts, which is why bits is compared and not just run: its line must
# differ from the build host's or the program must die. Either shows the candidate's pass is not an
# accident of code that never runs. A program that reaches none of them may still exit 0.
for program in workflow products compat bits; do
  code=$(run "avx2/$program" "native/$program.stock.stdout")
  same="differs from"
  cmp -s "native/$program.stock.stdout" "avx2/$program.stdout" && same="same as"
  echo "control avx2/$program (stock lane): exit $code, output $same the build host's"
done
echo "PASS: candidate set ran natively on $model"
