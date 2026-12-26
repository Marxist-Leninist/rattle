#!/bin/bash
# usage: mutold.sh DIR CRATE NAME... -- theorem stage with the authors' compiler (sha 31a995f7...), their command shape, through the gate
R=<work>; X=$R/x86; G=$R/gated.sh; S=$X/tools/stage.sh
r=<authors-toolchain>/compiler; core=<closure>
D="$1"; C="$2"; shift 2; cd "$D" || exit 9
mapfile -t LOGIC < $X/tools/logic.args
for name in "$@"; do
  "$G" "$D/log.$name.txt" "$S" "$D/stages.tsv" "$name" $r theorem --crate-name "$C" --threads 1 --library-crates core "${LOGIC[@]}" --interface $core/core.rti --contracts $core/core.contracts --antt "Lib.antt=$D/Lib.antt" --output $D/$name.theorem $D/$name.rt; rc=$?
  if [ $rc -eq 75 ]; then "$G" "$D/log.$name.txt" "$S" "$D/stages.tsv" "$name" $r theorem --crate-name "$C" --threads 1 --library-crates core "${LOGIC[@]}" --interface $core/core.rti --contracts $core/core.contracts --antt "Lib.antt=$D/Lib.antt" --output $D/$name.theorem $D/$name.rt; rc=$?; fi
  echo "$(date -u +%H:%M:%S) $name gate_rc=$rc" >> "$D/driver.log"
done
echo "$(date -u +%H:%M:%S) MUT-DONE $*" >> "$D/driver.log"
