#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from any directory. The verification harnesses never launch a child.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 argv/check.py
python3 argv/check.py --initialization
python3 control/check.py
python3 spawn/check.py
bash process/verify.sh
python3 kernel/check.py
