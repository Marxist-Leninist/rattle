#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
B=$(cd "$1" && pwd); cd "$B"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304
ulimit -c 0
cpu=$(python -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456; timeout 60s nice -n 19 taskset -c "$cpu" ./rattle "$@"; }
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
for item in 'checked-v3 semantics x86arith' 'flags-v1 flags x86flags'; do
 read -r dir src crate <<< "$item"
 P="$D/$dir"; out=$(mktemp -d)
 run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$P/Lib.antt" --output "$out/$src.theorem" "$P/$src.rt"
 run typing --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --output "$out/$src.typing" "$out/$src.theorem"
 run verdict --crate-name "$crate" "${common[@]}" --output "$out/$src.elf" core.theorem "$out/$src.theorem"
 set +e; "$out/$src.elf"; rc=$?; set -e; test "$rc" = 42
 for m in "$P"/*.rt; do
  test "$(basename "$m")" != "$src.rt" || continue
  set +e
  run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$P/Lib.antt" --output "$out/negative.theorem" "$m" >"$out/$(basename "$m").log" 2>&1
  rc=$?; set -e; test "$rc" = 1; grep -q 'goals that its tactic' "$out/$(basename "$m").log"
 done
 echo "$out"
done
