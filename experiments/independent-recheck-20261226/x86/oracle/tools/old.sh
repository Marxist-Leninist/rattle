#!/bin/bash
# usage: old.sh DIR SRC CRATE COREDIR -- the authors' run_checked.sh command shape (no -O3 flags, typing without --antt,
# verdict under a 4 GiB address-space cap) with the compiler whose sha256 is 31a995f7..., every invocation through gated.sh.
R=<work>; X=$R/x86; G=$R/gated.sh; S=$X/tools/stage.sh
r=<authors-toolchain>/compiler
D="$1"; N="$2"; C="$3"; core="$4"; cd "$D" || exit 9
mapfile -t LOGIC < $X/tools/logic.args
common=(--threads 1 --library-crates core "${LOGIC[@]}")
T=$D/stages.tsv
g() { name="$1"; shift; "$G" "$D/log.$name.txt" "$S" "$T" "$name" "$@"; rc=$?
      if [ $rc -eq 75 ]; then echo "$(date -u +%H:%M:%S) $name gate closed (75), one retry" >> "$D/driver.log"; "$G" "$D/log.$name.txt" "$S" "$T" "$name" "$@"; rc=$?; fi
      echo "$(date -u +%H:%M:%S) $name gate_rc=$rc" >> "$D/driver.log"; return $rc; }
echo "$(date -u +%H:%M:%S) start $D $N $C core=$core" >> "$D/driver.log"
g theorem $r theorem --crate-name "$C" "${common[@]}" --interface $core/core.rti --contracts $core/core.contracts --antt "Lib.antt=$D/Lib.antt" --output $D/$N.theorem $D/$N.rt || { echo CHAIN-STOP >> driver.log; exit 1; }
g typing $r typing --crate-name "$C" "${common[@]}" --interface $core/core.rti --contracts $core/core.contracts --output $D/$N.typing $D/$N.theorem || { echo CHAIN-STOP >> driver.log; exit 1; }
g verdict4g bash -c 'ulimit -v 4194304; exec "$@"' _ $r verdict --crate-name "$C" "${common[@]}" --output $D/$N.elf $core/core.theorem $D/$N.theorem || { echo CHAIN-STOP >> driver.log; exit 1; }
nice -n 19 "$S" "$T" execute ./$N.elf > log.execute.txt 2>&1; echo "$(date -u +%H:%M:%S) execute direct_rc=$?" >> driver.log
echo "$(date -u +%H:%M:%S) OLD-CHAIN-DONE" >> driver.log
