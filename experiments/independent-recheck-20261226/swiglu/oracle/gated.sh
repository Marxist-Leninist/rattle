#!/bin/bash
# usage: gated.sh LOGFILE COMMAND [ARGS...]
# Runs one Rattle compiler/prover command politely: one of my rechecks at a time (flock),
# waits while any other rattle-cdylib / pinned compiler process is running, needs 12 GiB MemAvailable,
# nice 19, 12 GiB address-space cap, single thread. Exit 75 = gate did not open (nothing was run).
R=<work>
LOG="$1"; shift
exec 9>"$R/lock"
flock -w 1200 9 || { echo "GATE: lock timeout" >> "$LOG"; exit 75; }
n=0
while :; do
  others=$(( $(pgrep -x rattle-cdylib | wc -l) + $(pgrep -x compiler | wc -l) ))
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  if [ "$others" -eq 0 ] && [ "$avail" -ge 12582912 ]; then break; fi
  n=$((n+1))
  if [ $n -ge 90 ]; then echo "GATE: not open after 15 min (other compilers=$others MemAvailableKiB=$avail)" >> "$LOG"; exit 75; fi
  sleep 10
done
echo "GATE: open $(date -u +%H:%M:%S) :: $*" >> "$LOG"
( ulimit -v 12582912; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; exec nice -n 19 "$@" ) >> "$LOG" 2>&1
rc=$?
echo "GATE: rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
exit $rc
