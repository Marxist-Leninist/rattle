#!/bin/bash
# Sequential gated spec-only theorem checks (stub crate + the 5 published spec modules; SwiGLUSm75.antt per case).
W=<work>/swiglu
T=<retained-toolchain>
G=<work>/gated.sh
export TMPDIR=$W/proof/tmp
LOGIC=$(python3 -I -c "import json;p=json.load(open('$T/logic_profile.json'));print(' '.join('--logic %s=%s'%(n,f) for n,f in p['logic']))")
for c in "$@"; do
  d=$W/proof/$c
  [ -f $d/rc.txt ] && continue
  cd $d || continue
  date -u +%H:%M:%S > $d/started.txt
  $G $d/gate.log $T/rattle-cdylib theorem --threads 1 --crate-name rattle_gpu_full_isa_elf --library-crates core \
     --interface $T/core_fma/core.rti --contracts $T/core_fma/core.contracts \
     --checked-logic $T/checked_logic --logic-hashes $T/verdict.hashes $LOGIC --logic RattleLinuxHost=$T/host_logic \
     --spec Lib.antt=$W/pub/gpu/SpecLib.antt --spec GpuFp32RoundingContracts.antt=$W/pub/gpu/GpuFp32RoundingContracts.antt \
     --spec GpuSfuAndDotContracts.antt=$W/pub/gpu/GpuSfuAndDotContracts.antt --spec SassFullIsaV2.antt=$W/pub/gpu/SassFullIsaV2.antt \
     --spec SwiGLUSm75.antt=$d/SwiGLUSm75.antt --antt Lib.antt=$W/proof/StubLib.antt --output $d/out.theorem $W/proof/stub.rt
  rc=$?
  echo $rc > $d/rc.txt
  if [ -f $d/out.theorem ]; then echo emitted > $d/emitted.txt; else echo none > $d/emitted.txt; fi
  date -u +%H:%M:%S > $d/finished.txt
  echo "$c rc=$rc $(cat $d/emitted.txt) $(cat $d/started.txt)-$(cat $d/finished.txt)" >> $W/proof/driver.log
  if [ $rc -eq 75 ]; then echo "gate closed at $c; stopping" >> $W/proof/driver.log; break; fi
done
echo "DRIVER-DONE $(date -u +%H:%M:%S)" >> $W/proof/driver.log
