#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -Wall -Wextra -Werror physical.c -o physical
cc -O3 -Wall -Wextra -Werror physical_bf16.c -o physical_bf16 -ldl
cc -O3 -Wall -Wextra -Werror physical_sweep.c -o physical_sweep
cc -O3 -Wall -Wextra -Werror physical_bf16_sweep.c -o physical_bf16_sweep -ldl
