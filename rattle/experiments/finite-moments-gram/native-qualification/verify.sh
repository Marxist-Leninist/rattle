#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
BASE=${1:?supply checked minimal core directory}
COMPILER=${2:?supply compatible verified compiler}
cd "$BASE"
test "$(sha256sum "$COMPILER"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
test "$(sha256sum core.rti|cut -d' ' -f1)" = aa4265f6506a485fc97bf998f04206ee3e29f6804f80ca4dcfe80f069dbd455e
test "$(sha256sum core.contracts|cut -d' ' -f1)" = 5e9ac94159a5df15ab6b6bc8b193436bfe4c806e6214f8245978fa18442dc315
test "$(sha256sum core.theorem|cut -d' ' -f1)" = 1cd3969c88dac04a53a95936b70d7028f16cb62a4c0621f573cd9cced356941f
test "$(sha256sum core.typing|cut -d' ' -f1)" = d6afaec8105f119929ec4d72fa8a321235dc17314cfe454a49a630788871c5a1
U=$(mktemp -d)
cp "$D/"{moments.rt,Lib.antt} "$U/"
mapfile -t LOGIC < logic.args
ulimit -v 4194304; ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
common=(--threads 1 --crate-name finite_moments --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456 || return 99; timeout 75s nice -n19 taskset -c "$cpu" "$COMPILER" "$@"; }
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt="$U/Lib.antt" --output "$U/moments.theorem" "$U/moments.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$U/moments.typing" "$U/moments.theorem"
run verdict "${common[@]}" --output "$U/moments.elf" core.theorem "$U/moments.theorem"
set +e
timeout 2s "$U/moments.elf"; rc=$?
set -e
test "$rc" = 42
test ! -e "$U/moments.elf.axioms"
python3 - "$U" <<'PY'
import pathlib,sys
d=pathlib.Path(sys.argv[1]); s=(d/'moments.rt').read_text()
for k,a,b in [('bad_square','{ q + x * x }','{ q + x }'),('bad_scatter','{ n * q - s * s }','{ n * q }'),('bad_gram','if c * c <= dx * dy','if c * c < dx * dy')]:
 assert s.count(a)==1
 (d/(k+'.rt')).write_text(s.replace(a,b))
PY
for k in bad_square bad_scatter bad_gram; do
 set +e
 run theorem "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt="$U/Lib.antt" --output "$U/$k.theorem" "$U/$k.rt" >"$U/$k.log" 2>&1
 rc=$?
 set -e
 test "$rc" = 1
 test ! -e "$U/$k.theorem"
 grep -q 'goals that its tactic' "$U/$k.log"
done
echo "Scoped native self-test and three named negatives passed; artifacts at $U"
