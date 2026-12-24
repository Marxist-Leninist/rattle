#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in dense factor; do for lr in .003 .006 .012; do timeout 160 python3 -B replay.py "$mode" 9720 "$lr" 256 dev >> results.ndjson; done; done
python3 -B - <<'END' >selected.json
import json,statistics
rows=[json.loads(l) for l in open('results.ndjson')];assert len(rows)==6
print(json.dumps({mode:min([r for r in rows if r['mode']==mode],key=lambda r:statistics.mean(r['snapshots']['equal_tokens']['loss'].values()))['lr'] for mode in ('dense','factor')}))
END
for seed in 9721 9722 9723; do
 case "$seed" in 9722) order="factor dense";;*) order="dense factor";;esac
 for mode in $order;do lr=$(python3 -c 'import json,sys;print(json.load(open("selected.json"))[sys.argv[1]])' "$mode");timeout 240 python3 -B replay.py "$mode" "$seed" "$lr" 768 test >> results.ndjson;done
done
