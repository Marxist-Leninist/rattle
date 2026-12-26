#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd); P="$D/proof"; B=$(cd "$1" && pwd); cd "$B"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304; ulimit -c 0
cpu=$(python -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456;timeout 60s nice -n 19 taskset -c "$cpu" ./rattle "$@"; }
common=(--crate-name swiglu_bounds --threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
O=$(mktemp -d)
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$P/Lib.antt" --output "$O/bounds.theorem" "$P/bounds.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$O/bounds.typing" "$O/bounds.theorem"
run verdict "${common[@]}" --output "$O/bounds.elf" core.theorem "$O/bounds.theorem"
set +e; timeout 5 taskset -c "$cpu" "$O/bounds.elf"; rc=$?;set -e;test "$rc" = 42
for p in bad_quarter bad_ug bad_gate; do
 set +e;run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$P/Lib.antt" --output "$O/$p.theorem" "$P/$p.rt" >"$O/$p.log" 2>&1
 rc=$?;set -e;test "$rc" = 1;grep -m1 'goals that its tactic' "$O/$p.log"
done
python "$D/verify_finite_identity.py"; echo "$O"
