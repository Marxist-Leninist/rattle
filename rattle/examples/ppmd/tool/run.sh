#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

# Packs files with the program that it is given and unpacks them again.
set -euo pipefail

program=$PWD/$1
cd "$TEST_TMPDIR"
seq 100000 > numbers
: > nothing
head -c 300000 "$program" > code

for file in numbers nothing code; do
  for settings in "" "2 1" "6 16" "64 200"; do
    "$program" pack "$file" "$file.7z" $settings
    "$program" unpack "$file.7z" back
    cmp "$file" back
    rm "$file.7z" back
  done
done

# fails WORD...: these arguments give an error and no file `out`.
fails() {
  if "$program" "$@" 2> message || [ ! -s message ] || [ -e out ]; then
    echo "no error for: $*"
    exit 1
  fi
}

# The name isn't UTF-8.
cp numbers $'\377'
"$program" pack $'\377' odd.7z
"$program" unpack odd.7z $'\376'
cmp numbers $'\376'

"$program" pack numbers numbers.7z
fails pack numbers numbers.7z
fails unpack numbers.7z code
fails
fails pack numbers out 1
fails pack numbers out 6 0
fails pack numbers out 6 5000
fails pack none out
fails pack . out
fails unpack numbers out
size=$(stat -c %s numbers.7z)
for cut in 0 31 32 1000 $((size - 1)); do
  head -c "$cut" numbers.7z > bad.7z
  fails unpack bad.7z out
done
for at in 0 9 40 1000 $((size - 60)) $((size - 5)); do
  cp numbers.7z bad.7z
  printf '\377' | dd of=bad.7z bs=1 seek="$at" conv=notrunc status=none
  cmp -s numbers.7z bad.7z || fails unpack bad.7z out
done
