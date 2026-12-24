#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -Wall -Wextra -Werror physical_bf16_timed.c -o physical_bf16_timed -ldl
cc -O3 -Wall -Wextra -Werror physical_bf16_pipeline.c -o physical_bf16_pipeline -ldl -pthread
