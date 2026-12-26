#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
B=${1:?checked minimal core directory}
C=${2:?absolute verified compiler}
cd "$B"
test "$(sha256sum "$C"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
test "$(sha256sum core.rti|cut -d' ' -f1)" = aa4265f6506a485fc97bf998f04206ee3e29f6804f80ca4dcfe80f069dbd455e
test "$(sha256sum core.contracts|cut -d' ' -f1)" = 5e9ac94159a5df15ab6b6bc8b193436bfe4c806e6214f8245978fa18442dc315
test "$(sha256sum core.theorem|cut -d' ' -f1)" = 1cd3969c88dac04a53a95936b70d7028f16cb62a4c0621f573cd9cced356941f
U=$(mktemp -d);cp "$D/"{ParityLists.antt,SpecLib.antt,Lib.antt,main.rt} "$U/"
ulimit -v 4194304;ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --crate-name bostan_list_parity --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456 || return 99; timeout 60s nice -n19 taskset -c "$cpu" "$C" "$@"; }
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$U/SpecLib.antt" --spec ParityLists.antt="$U/ParityLists.antt" --antt Lib.antt="$U/Lib.antt" --output "$U/parity.theorem" "$U/main.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$U/parity.typing" "$U/parity.theorem"
run verdict "${common[@]}" --output "$U/parity.elf" core.theorem "$U/parity.theorem"
set +e;timeout 2s "$U/parity.elf";ec=$?;set -e;test "$ec" = 42;test ! -e "$U/parity.elf.axioms"
python3 - "$U" <<'PY'
import pathlib,sys
d=pathlib.Path(sys.argv[1]);s=(d/'ParityLists.antt').read_text()
a='get_elem? (odds xs) n ≡ get_elem? xs (suc (2 * n))';b='get_elem? (odds xs) n ≡ get_elem? xs (2 * n)'
assert s.count(a)==1;(d/'BadParityLists.antt').write_text(s.replace(a,b))
s=(d/'main.rt').read_text();a='xs[half * 2 + parity]';b='xs[half * 2 + 1 - parity]'
assert s.count(a)==1;(d/'bad_selector.rt').write_text(s.replace(a,b))
PY
set +e
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$U/SpecLib.antt" --spec ParityLists.antt="$U/BadParityLists.antt" --antt Lib.antt="$U/Lib.antt" --output "$U/bad_spec.theorem" "$U/main.rt" >"$U/bad_spec.log" 2>&1
r1=$?
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$U/SpecLib.antt" --spec ParityLists.antt="$U/ParityLists.antt" --antt Lib.antt="$U/Lib.antt" --output "$U/bad_selector.theorem" "$U/bad_selector.rt" >"$U/bad_selector.log" 2>&1
r2=$?
set -e
test "$r1" = 1 && test "$r2" = 1 && test ! -e "$U/bad_spec.theorem" && test ! -e "$U/bad_selector.theorem"
grep -q 'odd_projection' "$U/bad_spec.log"
grep -q 'select6.*goals that its tactic' "$U/bad_selector.log"
objdump -d --disassemble='bostan_list_parity::main' "$U/parity.elf"
echo "Generic proof, bounded selector and static native smoke qualified at $U"
