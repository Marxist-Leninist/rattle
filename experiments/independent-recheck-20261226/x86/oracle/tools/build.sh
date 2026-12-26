#!/bin/bash
# usage: build.sh DIR SRC CRATE  -- same stages and flags as <lane-recipe>/build.py,
# every rattle-cdylib invocation goes through gated.sh; cc and the produced ELF run directly under nice.
R=<work>; X=$R/x86; G=$R/gated.sh; S=$X/tools/stage.sh
home=<toolchain>; r=$home/rattle-cdylib; core=$home/dblock_proved
D="$1"; N="$2"; C="$3"; cd "$D" || exit 9
mapfile -t LOGIC < $X/tools/logic.args
unit=(--threads 1 --crate-name "$C" --library-crates core)
iface=(--interface $core/core.rti)
theory=("${unit[@]}" "${iface[@]}" --contracts $core/core.contracts "${LOGIC[@]}" --antt Lib.antt=Lib.antt)
verdict=($r verdict -O3 --no-fallback "${unit[@]}" "${LOGIC[@]}")
T=$D/stages.tsv
g() { name="$1"; shift; "$G" "$D/log.$name.txt" "$S" "$T" "$name" "$@"; rc=$?
      if [ $rc -eq 75 ]; then echo "$(date -u +%H:%M:%S) $name gate closed (75), one retry" >> "$D/driver.log"; "$G" "$D/log.$name.txt" "$S" "$T" "$name" "$@"; rc=$?; fi
      echo "$(date -u +%H:%M:%S) $name gate_rc=$rc" >> "$D/driver.log"; return $rc; }
d() { name="$1"; shift; nice -n 19 "$S" "$T" "$name" "$@" > "$D/log.$name.txt" 2>&1; rc=$?; echo "$(date -u +%H:%M:%S) $name direct_rc=$rc" >> "$D/driver.log"; return $rc; }
echo "$(date -u +%H:%M:%S) start $D $N $C" >> "$D/driver.log"
g theorem $r theorem "${theory[@]}" --output $N.theorem $N.rt || { echo CHAIN-STOP >> driver.log; exit 1; }
g typing $r typing "${theory[@]}" --output $N.typing $N.theorem || { echo CHAIN-STOP >> driver.log; exit 1; }
g verdict "${verdict[@]}" --output $N.elf $core/core.theorem $N.theorem || { echo CHAIN-STOP >> driver.log; exit 1; }
d execute ./$N.elf
g bodies $r bodies "${unit[@]}" "${iface[@]}" --codegen-interface $core/core.rtc --output $N.rtb $N.rt || { echo CHAIN-STOP >> driver.log; exit 1; }
g object $r object -O3 --no-fallback "${unit[@]}" --output $N.rto $N.rtb || { echo CHAIN-STOP >> driver.log; exit 1; }
g imports $r imports --library --crate-name "$C" --output $N.o $core/core.rto $N.rto || { echo CHAIN-STOP >> driver.log; exit 1; }
d shared_base cc -shared -Wl,-z,nodelete $N.o -pthread -o base.so || { echo CHAIN-STOP >> driver.log; exit 1; }
g shared_verdict "${verdict[@]}" --image base.so --output $N.so $core/core.theorem $N.theorem || { echo CHAIN-STOP >> driver.log; exit 1; }
echo "$(date -u +%H:%M:%S) BUILD-CHAIN-DONE" >> "$D/driver.log"
