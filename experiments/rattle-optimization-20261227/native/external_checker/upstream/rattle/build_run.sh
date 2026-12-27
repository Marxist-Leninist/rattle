#!/bin/bash
# usage: build_run.sh TAG [OUTDIR] [extra build.py args...]
# Regenerates cubincheck.rt and Invariants.antt from SPEC.md and the template, then runs the pilot's
# build.py (nine stages, -O3 --no-fallback, no --unproved/--fallback/--axiom) through the gate.
set -u
R=/mnt/geth-vol1/claude-recheck-20261226
D=$R/tcb/rattle
TAG=$1; shift
OUT=${1:-$D/build}; shift || true
cd $D || exit 2
nice -n 19 python3 -I gen/gen_tables.py $R/tcb/spec/SPEC.md src/cubincheck.rt.in cubincheck.rt > logs/gen.$TAG.txt 2>&1 || exit 2
nice -n 19 python3 -I gen/gen_invariants.py cubincheck.rt Invariants.antt >> logs/gen.$TAG.txt 2>&1 || exit 2
exec $R/gated.sh $D/logs/gate.$TAG.log python3 -B $D/build.py --crate cubincheck --src $D/cubincheck.rt \
  --antt Lib.antt=$D/Lib.antt --antt Invariants.antt=$D/Invariants.antt --spec Lib.antt=$D/specs/Lib.antt \
  --extra $D/src/cubincheck.rt.in --extra $D/gen/gen_tables.py --extra $D/gen/gen_invariants.py \
  --extra $R/tcb/spec/SPEC.md --extra $D/build_run.sh \
  --toolchain $R/tcb/pilot/toolchain.local.json --out $OUT --record $OUT --timeout 3600 --tag $TAG "$@"
