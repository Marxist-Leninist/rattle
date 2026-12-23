#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

# Packs files with the program that it is given and unpacks them again.
set -euo pipefail

program=$PWD/$1
cd "$TEST_TMPDIR"
seq 100000 > numbers
: > nothing
head -c 300000 "$program" > code

made=0
for file in numbers nothing code; do
  for settings in "" "2 1" "6 16" "64 200"; do
    made=$((made + 1))
    "$program" pack "$file" "$made.7z" $settings
    "$program" unpack "$made.7z" "$made"
    cmp "$file" "$made"
  done
done

# fails WORD...: these arguments give an error, exit code 1 and no file `out`.
fails() {
  local code=0
  "$program" "$@" 2> message || code=$?
  if [ "$code" != 1 ] || [ ! -s message ] || [ -e out ]; then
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
echo "054f9b15573eccf2904e203d58dc7025a73d1f03af6abb3efd4da13d997d764f  numbers.7z" |
  sha256sum --check --quiet
cp code same
fails pack numbers numbers.7z
fails unpack numbers.7z code
cmp code same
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

# With this much memory, the numbers of units take all of their bits.
seq 400000 > many
"$program" pack many many.7z 2 1700
"$program" unpack many.7z back
cmp many back

# There isn't enough memory for the model.
"$program" pack numbers large.7z 8 1000
(ulimit -v 1000000 && fails unpack large.7z out)

# 7-Zip 24.09 made this one with -m0=PPMd:o=6:mem=1m. Its header has a gap without bytes, `19 00`.
base64 --decode > text.7z << 'EOF'
N3q8ryccAATkVLWkGwAAAAAAAABaAAAAAAAAALKzwBwAcvNuV6TMVxuWMr70levFUfedjsMcRljJ
UgABBAYAAQkbAAcLAQABIwMEAQUGAAABAAwlAAgKAbcIvMgAAAUBGQYAAAAAAAAREwB0AGUAeAB0
AC4AdAB4AHQAAAAZABQKAQAAwJ3IhXPAARUGAQAgAAAAAAA=
EOF
"$program" unpack text.7z text.txt
[ "$(cat text.txt)" = "she sells sea shells by the sea shore" ]

# This one holds a folder.
base64 --decode > folder.7z << 'EOF'
N3q8ryccAAQ5wjNGAAAAAAAAAAA6AAAAAAAAABVt3PABBQEOAYAZBQAAAAAAEQ8AZgBvAGwAZABl
AHIAAAAZBAAAAAAUCgEAAMCdyIVzwAEVBgEAEAAAAAAA
EOF
fails unpack folder.7z out

# This one says that a file is to be deleted.
base64 --decode > anti.7z << 'EOF'
N3q8ryccAAQ4WwOuAAAAAAAAAAAhAAAAAAAAABZW/JEBBQEOAYAPAYAQAYAREQBvAGwAZAAuAHQA
eAB0AAAAAAA=
EOF
fails unpack anti.7z out

# Other programs may put bytes before the packed data, give that data a checksum too, write seven
# bytes of settings and keep the text's checksum somewhere else.
base64 --decode > other.7z << 'EOF'
N3q8ryccAASRzVZOHgAAAAAAAABEAAAAAAAAAHIDFNpnYXAAcvNuV6TMVxuWMr70levFUfedjsMc
RljJUgABBAYDAQkbCgEom5y2AAcLAQABIwMEAQcGAAAQAAAADCUKAbcIvMgACAAABQEREwB0AGUA
eAB0AC4AdAB4AHQAAAAAAA==
EOF
"$program" unpack other.7z other.txt
cmp text.txt other.txt

# The same, but with the checksum of another text.
base64 --decode > wrong.7z << 'EOF'
N3q8ryccAAQ2lqEUHgAAAAAAAABEAAAAAAAAAN6PqVZnYXAAcvNuV6TMVxuWMr70levFUfedjsMc
RljJUgABBAYDAQkbCgEom5y2AAcLAQABIwMEAQcGAAAQAAAADCUKAUu1RwAACAAABQEREwB0AGUA
eAB0AC4AdAB4AHQAAAAAAA==
EOF
fails unpack wrong.7z out
