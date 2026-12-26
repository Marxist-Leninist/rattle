#!/bin/bash
# usage: mut.sh DIR CRATE NAME...  -- theorem stage only, on DIR/NAME.rt with DIR/Lib.antt, through the gate
R=<work>; X=$R/x86; G=$R/gated.sh; S=$X/tools/stage.sh
home=<toolchain>; r=$home/rattle-cdylib; core=$home/dblock_proved
D="$1"; C="$2"; shift 2; cd "$D" || exit 9
mapfile -t LOGIC < $X/tools/logic.args
theory=(--threads 1 --crate-name "$C" --library-crates core --interface $core/core.rti --contracts $core/core.contracts "${LOGIC[@]}" --antt Lib.antt=Lib.antt)
for name in "$@"; do
  "$G" "$D/log.$name.txt" "$S" "$D/stages.tsv" "$name" $r theorem "${theory[@]}" --output $name.theorem $name.rt; rc=$?
  if [ $rc -eq 75 ]; then echo "$(date -u +%H:%M:%S) $name gate closed (75), one retry" >> "$D/driver.log"; "$G" "$D/log.$name.txt" "$S" "$D/stages.tsv" "$name" $r theorem "${theory[@]}" --output $name.theorem $name.rt; rc=$?; fi
  echo "$(date -u +%H:%M:%S) $name gate_rc=$rc" >> "$D/driver.log"
done
echo "$(date -u +%H:%M:%S) MUT-DONE $*" >> "$D/driver.log"
