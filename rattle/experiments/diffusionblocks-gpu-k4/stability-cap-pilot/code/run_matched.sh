#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${DB_DATA:?absolute path of reconstructed public dataset}"
: "${PYTHON:=python3}"
export DB_DATA
mkdir -p results
exec 9>run.lock;flock -n 9 || exit 73
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
(cd "$DB_DATA" && sha256sum -c DATA.sha256 >/dev/null)
sha256sum -c PUBLIC_SOURCE.sha256 >/dev/null
[[ "$1" == tokens || "$1" == compute || "$1" == wall ]] || exit 2
[[ "$2" == 6201 || "$2" == 6202 || "$2" == 6203 ]] || exit 2
protocol="$1";seed="$2";steps="${3:-160}"
case "$seed" in 6201) order='standard loop diffusion param';;6202) order='diffusion param standard loop';;*) order='loop standard param diffusion';;esac
for label in diffusion;do
 arm="$label";w=32;h=64;if [ "$label" = param ];then arm=standard;w=12;h=24;fi
 out="results/$protocol-$label-$seed"
 test ! -e "$out.json" && test ! -e "$out.pt" && test ! -e "$out.log" || exit 73
 read -r mem util temp <<<"$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits|tr -d ',')"
 if ((mem>64 || util>10 || temp>65));then echo "GPU_ADMISSION_BLOCK $mem $util $temp";exit 75;fi
 awk '/MemAvailable/{exit !($2>=12582912)}' /proc/meminfo || exit 75
 echo "START $out $(date -u +%FT%TZ)"
 setsid timeout --foreground 240 nice -n10 "$PYTHON" -B -u train.py --arm "$arm" --width "$w" --hidden "$h" --protocol "$protocol" --seed "$seed" --steps "$steps" --out "$out.json" >"$out.log" 2>&1 & pid=$!
 peak_board=0;peak_temp=0;peak_rss=0
 while kill -0 "$pid" 2>/dev/null;do
  read -r mem util temp <<<"$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits|tr -d ',')"
  rss=$(ps -eo pgid=,rss=|awk -v p="$pid" '$1==p{s+=$2}END{print s+0}')
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  ((mem>peak_board))&&peak_board=$mem||true;((temp>peak_temp))&&peak_temp=$temp||true;((rss>peak_rss))&&peak_rss=$rss||true
  if ((mem>3500 || temp>78 || rss>2097152 || avail<8388608));then kill -TERM -- "-$pid" 2>/dev/null||true;wait "$pid"||true;echo "OWN_GUARD_STOP $mem $temp $rss $avail";exit 75;fi
  sleep 1
 done
 set +e;wait "$pid";rc=$?;set -e
 cat "$out.log"
 echo "$out rc=$rc peak_board_mib=$peak_board peak_temp_c=$peak_temp peak_group_rss_kib=$peak_rss"
 test "$rc" -eq 0 || exit "$rc"
 "$PYTHON" -B - "$out" <<'PY'
import pathlib,json,hashlib,sys
p=pathlib.Path(sys.argv[1]);o=json.loads(p.with_suffix('.json').read_bytes());f=p.with_suffix('.pt')
assert hashlib.sha256(f.read_bytes()).hexdigest()==o['checkpoint_sha256'] and f.stat().st_size==o['checkpoint_bytes']
PY
 sha256sum "$out.json" "$out.pt" "$out.log"
done
