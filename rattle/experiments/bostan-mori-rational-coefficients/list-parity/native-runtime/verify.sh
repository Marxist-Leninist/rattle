#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
B=${1:?checked minimal core directory}
B=$(realpath "$B")
cd "$B"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
test "$(sha256sum core.rti|cut -d' ' -f1)" = aa4265f6506a485fc97bf998f04206ee3e29f6804f80ca4dcfe80f069dbd455e
test "$(sha256sum core.contracts|cut -d' ' -f1)" = 5e9ac94159a5df15ab6b6bc8b193436bfe4c806e6214f8245978fa18442dc315
test "$(sha256sum core.theorem|cut -d' ' -f1)" = 1cd3969c88dac04a53a95936b70d7028f16cb62a4c0621f573cd9cced356941f
U=$(mktemp -d);cp "$D/"{runtime.rt,ParityLists.antt,SpecLib.antt,Lib.antt,bad-selector.rt,bad-refusal.rt,external_oracle.py} "$U/"
ulimit -v 4194304;ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --crate-name bostan_list_parity --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456 || return 99;timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$U/SpecLib.antt" --spec ParityLists.antt="$U/ParityLists.antt" --antt Lib.antt="$U/Lib.antt" --output "$U/runtime.theorem" "$U/runtime.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$U/runtime.typing" "$U/runtime.theorem"
run bodies --threads 1 --crate-name core --library-crates core --output "$U/core.rtb" core.rt
run object --threads 1 --crate-name core --library-crates core --output "$U/core.rto" "$U/core.rtb"
run bodies --threads 1 --crate-name bostan_list_parity --library-crates core --interface core.rti --codegen-interface core.rtc --output "$U/runtime.rtb" "$U/runtime.rt"
run object --threads 1 --crate-name bostan_list_parity --library-crates core --output "$U/runtime.rto" "$U/runtime.rtb"
run imports --crate-name bostan_list_parity --output "$U/imports.o" "$U/core.rto" "$U/runtime.rto"
cc "$U/imports.o" -o "$U/image"
run verdict "${common[@]}" --axiom bostan_list_parity::getchar --axiom bostan_list_parity::putchar --image "$U/image" --output "$U/runtime.elf" core.theorem "$U/runtime.theorem"
cat "$U/runtime.elf.axioms"
for k in bad-selector bad-refusal;do
 set +e;run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$U/SpecLib.antt" --spec ParityLists.antt="$U/ParityLists.antt" --antt Lib.antt="$U/Lib.antt" --output "$U/$k.theorem" "$U/$k.rt" >"$U/$k.log" 2>&1;rc=$?;set -e
 test "$rc" = 1 && test ! -e "$U/$k.theorem";grep -q 'goals that its tactic' "$U/$k.log"
done
objdump -d --disassemble='bostan_list_parity::main' "$U/runtime.elf"
echo "Conditional proof qualified; output at $U. Oracle requires matching recorded ELF SHA."
python3 "$U/external_oracle.py" "$U/runtime.elf"
