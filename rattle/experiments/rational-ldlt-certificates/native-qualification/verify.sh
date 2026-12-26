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
U=$(mktemp -d);cp "$D/"{schur.rt,Lib.antt} "$U/"
ulimit -v 4194304;ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --crate-name rational_schur --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456 || return 99;timeout 60s nice -n19 taskset -c "$cpu" "$C" "$@"; }
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt="$U/Lib.antt" --output "$U/schur.theorem" "$U/schur.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$U/schur.typing" "$U/schur.theorem"
run verdict "${common[@]}" --output "$U/schur.elf" core.theorem "$U/schur.theorem"
set +e;timeout 2s "$U/schur.elf";ec=$?;set -e;test "$ec" = 42;test ! -e "$U/schur.elf.axioms"
python3 - "$U" <<'PY'
import pathlib,sys
d=pathlib.Path(sys.argv[1]);s=(d/'schur.rt').read_text()
a='a * cp + bp * dn + bn * dp + yn == a * cn + bp * dp + bn * dn + yp'
for k,b in [('bad_omit_mixed','a * cp + bp * dn + yn == a * cn + bp * dp + bn * dn + yp'),('bad_accept_inequality','a * cp + bp * dn + bn * dp + yn <= a * cn + bp * dp + bn * dn + yp')]:
 assert s.count(a)==1;(d/(k+'.rt')).write_text(s.replace(a,b))
PY
for k in bad_omit_mixed bad_accept_inequality;do
 set +e;run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt="$U/Lib.antt" --output "$U/$k.theorem" "$U/$k.rt" >"$U/$k.log" 2>&1;rc=$?;set -e
 test "$rc" = 1 && test ! -e "$U/$k.theorem";grep -q 'schur_num_ok.*goals that its tactic' "$U/$k.log"
done
echo "Scoped Schur native and both proof controls passed at $U"
