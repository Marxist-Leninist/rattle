#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${RATTLE_DENSE_SO:?Set absolute path to dense Rattle library}"
export RATTLE_DENSE_SO
python3 -B -c "import base"
test ! -e results.ndjson
for seed in 15321 15322 15323; do
 case "$seed" in 15322) order="pairrows baseline";;*) order="baseline pairrows";;esac
 for arm in $order; do
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo); test "$avail" -ge 8388608
  if [[ "$arm" = baseline ]]; then d="${RATTLE_BASELINE_DIR:?Set RATTLE_BASELINE_DIR}"; sha=b1abab2915015acd3c6e3421bd13dd49026acc034ac913d81bca2b1074340324; else d="${RATTLE_PAIRROWS_DIR:?Set RATTLE_PAIRROWS_DIR}"; sha=917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321; fi
  mkdir -p "$seed-$arm"; cp base.py replay.py corpus.json "$seed-$arm"/
  (cd "$seed-$arm"; ARM="$arm" RATTLE_FACTOR_DIR="$d" RATTLE_FACTOR_SHA="$sha" timeout 180 python3 -B replay.py factor "$seed" .003 768 test) >> results.ndjson
 done
done
python3 - <<'PY'
import json,statistics
r=[json.loads(l) for l in open('results.ndjson')];assert len(r)==6
out={}
for seed in (15321,15322,15323):
 a,b=[next(x for x in r if x['seed']==seed and x['arm']==arm) for arm in ('baseline','pairrows')]
 x,y=[q['snapshots']['equal_tokens'] for q in (a,b)]
 assert x['state_sha']==y['state_sha'] and x['loss']==y['loss'] and x['target_bytes']==y['target_bytes']
 assert a['corpus_sha']==b['corpus_sha']
 out[seed]={'exact_state':x['state_sha'],'loss':x['loss'],'step_speedup':x['seconds']/y['seconds'],'optimizer_speedup':x['optimizer_seconds']/y['optimizer_seconds'],'baseline_seconds':x['seconds'],'pairrows_seconds':y['seconds'],'baseline_optimizer_seconds':x['optimizer_seconds'],'pairrows_optimizer_seconds':y['optimizer_seconds']}
print(json.dumps(out,indent=2))
open('qualification.json','w').write(json.dumps(out,indent=2))
PY
sha256sum results.ndjson qualification.json > RECEIPTS.sha256
