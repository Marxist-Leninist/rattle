#!/bin/bash
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: > results.ndjson
for seed in 15321 15322 15323; do
 case "$seed" in 15321) order="numpy rattle c";; 15322) order="c rattle numpy";; *) order="rattle numpy c";; esac
 for arm in $order; do
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo); [ "$avail" -ge 8388608 ] || { echo "memory gate" >> ab.err; exit 3; }
  nice -n 19 timeout 240 python3 -B replay2.py "$arm" "$seed" .003 768 >> results.ndjson 2>> ab.err
 done
done
echo done > AB-DONE
