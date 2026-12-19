#!/usr/bin/env bash
set -euo pipefail
: "${RATTLE_BIN:?path to Rattle compiler}"
: "${RATTLE_SRC:?path to the upstream inner rattle directory}"
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
libs=(core os access heap global alloc std)
bases=('' core 'core os' 'core access os' 'core access os' 'core global' 'core access alloc global heap os' 'core std')
names=("${libs[@]}" child_process_demo); objects=(); bodies=()
for i in "${!names[@]}"; do
    crate=${names[i]}
    src="$RATTLE_SRC/library/$crate/src/lib.rt"
    [[ "$crate" != child_process_demo ]] || src="$here/demo.rt"
    cfg=(--crate-name "$crate" --library-crates core,os,access,heap,global,alloc,std --threads 2)
    deps=()
    for d in ${bases[i]}; do deps+=(--interface "$tmp/$d.rti" --codegen-interface "$tmp/$d.rtc"); done
    "$RATTLE_BIN" interface "${cfg[@]}" --output "$tmp/$crate.rti" --codegen-output "$tmp/$crate.rtc" "${deps[@]}" "$src"
    "$RATTLE_BIN" bodies "${cfg[@]}" --output "$tmp/$crate.rtb" --export-output "$tmp/$crate.rtg" "${deps[@]}" "$src"
    "$RATTLE_BIN" object -O3 "${cfg[@]}" --output "$tmp/$crate.rto" "$tmp/$crate.rtb" "${bodies[@]}"
    bodies+=("$tmp/$crate.rtb")
    objects+=("$tmp/$crate.rto")
done
"$RATTLE_BIN" imports --crate-name child_process_demo --output "$tmp/imports.o" "${objects[@]}"
cc -std=c11 -Wall -Wextra -Werror -O2 -c "$here/process_linux.c" -o "$tmp/bridge.o"
cc -std=c11 -Wall -Wextra -Werror -O2 -c "$here/test_probe.c" -o "$tmp/test_probe.o"
cc -Wl,-z,now -Wl,--build-id=none "$tmp/imports.o" "$tmp/bridge.o" "$tmp/test_probe.o" -ldl -o "$tmp/foreign-image"
"$RATTLE_BIN" link --unproved --crate-name child_process_demo --foreign-stack 1048576 --output "$tmp/demo" --image "$tmp/foreign-image" "${objects[@]}"
cc -std=c11 -Wall -Wextra -Werror -O2 "$here/fixture.c" -o "$tmp/fixture"
( umask 077; : > "$tmp/fixture.nonexec"; export SG_PROCESS_TEST_PROBE=must_not_reach_child; exec 9< /dev/null; test -e /proc/self/fd/9; timeout 10 "$tmp/demo" "$tmp/fixture" )
