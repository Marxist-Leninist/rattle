#!/bin/bash
# usage: stage.sh TSV NAME CMD ARGS...  -- runs CMD, appends "NAME<TAB>rc<TAB>seconds" to TSV (timing excludes gate wait)
tsv="$1"; name="$2"; shift 2
t0=$(date +%s.%N); "$@"; rc=$?; t1=$(date +%s.%N)
printf '%s\t%s\t%s\n' "$name" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')" >> "$tsv"
exit $rc
